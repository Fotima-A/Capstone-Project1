import os
import hashlib
from typing import Optional
import chromadb
from chromadb.utils import embedding_functions
from langchain.text_splitter import RecursiveCharacterTextSplitter
import fitz  # PyMuPDF
import docx



class RAGEngine:
    """
    RAG Engine using ChromaDB for vector storage.
    Supports PDF, DOCX, and TXT documents.
    Tracks document names and page numbers for citations.
    """

    def __init__(self, persist_dir: str = "./chroma_db"):
        self.persist_dir = persist_dir
        os.makedirs(persist_dir, exist_ok=True)

        self.client = chromadb.PersistentClient(path=persist_dir)

        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )

        self.collection = self.client.get_or_create_collection(
            name="support_docs",
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=100,
            separators=["\n\n", "\n", ".", " "],
        )

    # ── Ingestion ──────────────────────────────────────────────────────────────

    def ingest_file(self, content: bytes, filename: str) -> dict:
        """Parse and index a file (PDF / DOCX / TXT)."""
        ext = filename.lower().rsplit(".", 1)[-1]
        if ext == "pdf":
            pages = self._parse_pdf(content, filename)
        elif ext == "docx":
            pages = self._parse_docx(content, filename)
        else:
            pages = [{"text": content.decode("utf-8", errors="ignore"),
                      "filename": filename, "page": 1}]

        chunks_added = 0
        for page in pages:
            text = page["text"].strip()
            if not text:
                continue
            splits = self.text_splitter.split_text(text)
            for i, chunk in enumerate(splits):
                doc_id = hashlib.md5(
                    f"{filename}-p{page['page']}-c{i}".encode()
                ).hexdigest()
                self.collection.upsert(
                    ids=[doc_id],
                    documents=[chunk],
                    metadatas=[{
                        "filename": filename,
                        "page": page["page"],
                        "chunk_index": i,
                    }],
                )
                chunks_added += 1

        return {"filename": filename, "chunks": chunks_added}

    def ingest_from_path(self, filepath: str) -> dict:
        """Ingest a file directly from a local path."""
        filename = os.path.basename(filepath)
        with open(filepath, "rb") as f:
            content = f.read()
        return self.ingest_file(content, filename)

    # ── Retrieval ──────────────────────────────────────────────────────────────

    def search(self, query: str, n_results: int = 5) -> list[dict]:
        """Return the top-k most relevant chunks with source citations."""
        if self.collection.count() == 0:
            return []

        results = self.collection.query(
            query_texts=[query],
            n_results=min(n_results, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        output = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            output.append({
                "text": doc,
                "filename": meta.get("filename", "unknown"),
                "page": meta.get("page", 1),
                "score": round(1 - dist, 4),  # cosine similarity
            })
        return output

    # ── Document listing ───────────────────────────────────────────────────────

    def list_documents(self) -> dict:
        """Return unique document names and their chunk counts."""
        if self.collection.count() == 0:
            return {"documents": [], "total_chunks": 0}

        all_meta = self.collection.get(include=["metadatas"])["metadatas"]
        docs: dict[str, int] = {}
        for m in all_meta:
            name = m.get("filename", "unknown")
            docs[name] = docs.get(name, 0) + 1

        return {
            "documents": [{"filename": k, "chunks": v} for k, v in docs.items()],
            "total_chunks": self.collection.count(),
        }

    # ── Parsers ────────────────────────────────────────────────────────────────

    def _parse_pdf(self, content: bytes, filename: str) -> list[dict]:
        pages = []
        doc = fitz.open(stream=content, filetype="pdf")
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text")
            pages.append({
                "text": text,
                "filename": filename,
                "page": page_num + 1,
            })
        doc.close()
        return pages

    def _parse_docx(self, content: bytes, filename: str) -> list[dict]:
        import io
        doc = docx.Document(io.BytesIO(content))
        full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        # DOCX has no page numbers; split into ~500-word virtual pages
        words = full_text.split()
        virtual_pages = []
        page_size = 500
        for i in range(0, len(words), page_size):
            chunk_words = words[i:i + page_size]
            virtual_pages.append({
                "text": " ".join(chunk_words),
                "filename": filename,
                "page": (i // page_size) + 1,
            })
        return virtual_pages