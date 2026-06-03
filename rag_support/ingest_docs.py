"""
ingest_docs.py — Run this once to index your documents into ChromaDB.

Usage:
    python ingest_docs.py docs/manual.pdf docs/faq.pdf docs/guide.txt
    python ingest_docs.py                  # indexes everything in ./docs/ folder
"""

import sys
import os
import glob
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from dotenv import load_dotenv
load_dotenv()

from backend.rag_engine import RAGEngine


def main():
    engine = RAGEngine()

    # Determine files to ingest
    if len(sys.argv) > 1:
        files = sys.argv[1:]
    else:
        # Default: everything in ./docs/
        docs_dir = Path("./docs")
        if not docs_dir.exists():
            print("❌ No ./docs/ folder found. Create it and add your PDF/DOCX/TXT files.")
            print("   Or pass file paths directly: python ingest_docs.py path/to/file.pdf")
            sys.exit(1)
        files = glob.glob(str(docs_dir / "**" / "*"), recursive=True)
        files = [f for f in files if f.lower().endswith((".pdf", ".docx", ".txt"))]

    if not files:
        print("❌ No supported files found (.pdf, .docx, .txt).")
        sys.exit(1)

    print(f"📂 Indexing {len(files)} file(s) into ChromaDB...\n")

    for filepath in files:
        if not os.path.isfile(filepath):
            print(f"  ⚠️  Skipping (not a file): {filepath}")
            continue
        print(f"  📄 Processing: {filepath}", end="", flush=True)
        try:
            result = engine.ingest_from_path(filepath)
            print(f"  ✅  {result['chunks']} chunks indexed")
        except Exception as e:
            print(f"  ❌  Error: {e}")

    print("\n✅ Done! Knowledge base is ready.")
    info = engine.list_documents()
    print(f"   Total documents : {len(info['documents'])}")
    print(f"   Total chunks    : {info['total_chunks']}")


if __name__ == "__main__":
    main()