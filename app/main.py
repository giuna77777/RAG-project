"""
FastAPI application entrypoint.

Endpoints:
  POST /upload  - ingest a .pdf or .txt file into the FAISS index
  POST /ask     - ask a question grounded in the ingested documents
  GET  /health  - simple liveness/status check

Run with:  uvicorn app.main:app --reload
Docs UI:   http://localhost:8000/docs
"""

import logging

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from fastapi.responses import RedirectResponse

from app.rag_service import answer_question, ingest_document
from app.schemas import AskQuestion, AskResponse, UploadResponse
from app.vector_store import get_vector_store
from app.metrics import ask_metrics, upload_metrics

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rag_app")

app = FastAPI(
    title="Minimal RAG API",
    description="A transparent, dependency-light Retrieval-Augmented Generation service "
                 "built with FastAPI + FAISS + the OpenAI SDK (or any OpenAI-compatible endpoint).",
    version="1.0.0",
)

@app.get("/", include_in_schema=False)
def redirect_to_docs():
    return RedirectResponse(url="/docs")

ALLOWED_EXTENSIONS = (".pdf", ".txt")


@app.get("/health", tags=["system"])
async def health():
    """Basic health check, also reports how many chunks are currently indexed."""
    store = get_vector_store()
    return {"status": "ok", "indexed_chunks": store.total_chunks}

@app.get("/metrics", tags=["system"])
async def metrics():
    ask_average_ms = ask_metrics.average_ms
    ask_count = ask_metrics.count

    upload_average_ms = upload_metrics.average_ms
    upload_count = upload_metrics.count

    dict = {
        "[ASK] average_ms"  : ask_average_ms,
        "[ASK] count"       : ask_count,
        "[UPLOAD] average"  : upload_average_ms,
        "[UPLOAD] count"    : upload_count
        }

    return dict


@app.post("/upload", response_model=UploadResponse, tags=["rag"])
async def upload_document(file: UploadFile = File(...)):
    """
    Accepts a .pdf or .txt file, extracts its text, chunks it, embeds the
    chunks, and stores them in the FAISS index (persisted to disk).
    """
    if not file.filename or not file.filename.lower().endswith(ALLOWED_EXTENSIONS):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed extensions: {ALLOWED_EXTENSIONS}",
        )

    try:
        file_bytes = await file.read()
        if not file_bytes:
            raise ValueError("Uploaded file is empty.")

        chunks_added, total_chunks = await ingest_document(file.filename, file_bytes)

        return UploadResponse(
            filename=file.filename,
            chunks_added=chunks_added,
            total_chunks_in_index=total_chunks,
        )

    except ValueError as e:
        # Expected, user-facing errors (bad/empty file, unsupported type, etc.)
        logger.warning(f"Upload rejected for '{file.filename}': {e}")
        raise HTTPException(status_code=400, detail=str(e))

    except Exception as e:
        # Unexpected errors (e.g. embeddings API failure) — don't leak internals,
        # but do log the full detail server-side for debugging.
        logger.exception(f"Unexpected error ingesting '{file.filename}'")
        raise HTTPException(status_code=500, detail=f"Failed to process file: {e}")


@app.post("/ask", response_model=AskResponse, tags=["rag"])
async def ask_question(request: AskQuestion):
    """
    Embeds the question, retrieves the most relevant chunks from FAISS,
    builds a grounded prompt, and returns the LLM's answer plus the
    source chunks it was based on.
    """
    try:
        answer, sources = await answer_question(request.question, request.top_k)
        return AskResponse(answer=answer, sources=sources)

    except Exception as e:
        logger.exception("Unexpected error answering question")
        raise HTTPException(status_code=500, detail=f"Failed to answer question: {e}")


@app.exception_handler(Exception)
async def unhandled_exception_handler(request, exc):
    """Catch-all so the API never returns a bare, unformatted 500 traceback."""
    logger.exception("Unhandled exception")
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})
