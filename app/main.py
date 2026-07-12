"""FinSight — AI financial document analyst.

FastAPI app: document upload/indexing endpoints + streaming chat endpoint,
serving the single-page frontend from /static.
"""

from pathlib import Path

from dotenv import load_dotenv

# load the project's .env regardless of the working directory,
# before app.agent constructs the Anthropic client
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app import rag
from app.agent import run_agent

app = FastAPI(title="FinSight")

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

MAX_UPLOAD_BYTES = 25 * 1024 * 1024


class ChatTurn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatTurn]


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported.")
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large (max 25 MB).")
    try:
        return rag.ingest_pdf(data, file.filename)
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.get("/api/documents")
def documents():
    return rag.list_documents()


@app.delete("/api/documents/{doc_name}")
def delete_document(doc_name: str):
    rag.delete_document(doc_name)
    return {"deleted": doc_name}


@app.post("/api/chat")
def chat(req: ChatRequest):
    if not req.messages or req.messages[-1].role != "user":
        raise HTTPException(400, "Last message must be from the user.")
    history = [{"role": t.role, "content": t.content} for t in req.messages]
    return StreamingResponse(
        run_agent(history),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
