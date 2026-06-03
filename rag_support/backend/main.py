from dotenv import load_dotenv
load_dotenv()
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import uvicorn

from .rag_engine import RAGEngine
from .ticket_service import TicketService
from .chat_service import ChatService


app = FastAPI(title="Customer Support RAG API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize services
rag_engine = RAGEngine()
ticket_service = TicketService()
chat_service = ChatService(rag_engine, ticket_service)


class ChatRequest(BaseModel):
    message: str
    conversation_history: list[dict] = []
    session_id: Optional[str] = "default"


class TicketRequest(BaseModel):
    name: str
    email: str
    summary: str
    description: str


class ChatResponse(BaseModel):
    response: str
    sources: list[dict] = []
    ticket_created: Optional[dict] = None
    conversation_history: list[dict] = []


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        result = await chat_service.process_message(
            message=request.message,
            conversation_history=request.conversation_history,
            session_id=request.session_id,
        )
        return result

    except Exception as e:
        import traceback
        traceback.print_exc()   # terminalga full error chiqaradi
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload-document")
async def upload_document(file: UploadFile = File(...)):
    """Upload and index a document into the vector store."""
    try:
        content = await file.read()
        result = rag_engine.ingest_file(content, file.filename)
        return {"message": f"Document '{file.filename}' indexed successfully", "chunks": result["chunks"]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/create-ticket")
async def create_ticket(ticket: TicketRequest):
    """Directly create a support ticket."""
    try:
        result = ticket_service.create_ticket(
            name=ticket.name,
            email=ticket.email,
            summary=ticket.summary,
            description=ticket.description,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/documents")
async def list_documents():
    """List all indexed documents."""
    return rag_engine.list_documents()


@app.get("/health")
async def health():
    return {"status": "ok", "service": "Customer Support RAG"}


if __name__ == "__main__":
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)