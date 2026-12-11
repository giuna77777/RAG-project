from typing import List

import logging
from time import perf_counter
import mlflow
from pathlib import Path

from app.config import settings
from app.llm_client import embed_texts, generate_answer
from app.schemas import SourceChunk
from app.text_utils import chunk_text, extract_text
from app.vector_store import get_vector_store
from app.interfaces import ChunkMetadata
from app.metrics import ask_metrics, upload_metrics

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"

def read_txt_file(file_path: str | Path, encoding: str = "utf-8") -> str:
    path = Path(file_path)
    with path.open("r", encoding=encoding) as file:
        return file.read()

def load_system_prompt(version: str) -> str:
    prompt_path = PROMPTS_DIR / f"{version}.txt"
    return read_txt_file(prompt_path)

SYSTEM_PROMPT = load_system_prompt(settings.prompt_version)

logger = logging.getLogger(__name__)

async def ingest_document(filename: str, file_bytes: bytes) -> tuple[int, int]:
    extract_start = perf_counter()
    text = extract_text(filename, file_bytes)
    extract_ms = (perf_counter() - extract_start) * 1000

    if not text.strip():
        raise ValueError(f"No extractable text found in '{filename}'.")

    chunks_start = perf_counter()
    chunks = chunk_text(text)
    chunks_ms = (perf_counter() - chunks_start) * 1000

    if not chunks:
        raise ValueError(f"Text extracted from '{filename}' produced no chunks")

    embed_start = perf_counter()
    vectors = await embed_texts(chunks)
    embed_ms = (perf_counter() - embed_start) * 1000

    metadata: List[ChunkMetadata] = [
        {"source_file": filename, "chunk_index": i, "text": chunk}
        for i, chunk in enumerate(chunks)
    ]

    store = get_vector_store()

    store_start = perf_counter()
    total = store.add(vectors, metadata)
    store_ms = (perf_counter() - store_start) * 1000

    total_ms = extract_ms + chunks_ms + embed_ms + store_ms

    logger.info(
        f"upload_document timings: extract={extract_ms:.1f}ms chunks={chunks_ms:.1f}ms embed={embed_ms:.1f}ms "
        f"store={store_ms:.1f}ms total={total_ms:.1f}ms"
    )

    upload_metrics.record(total_ms)

    return len(chunks), total

def _build_user_prompt(question: str, retrieved: List[tuple[ChunkMetadata, float]]) -> str:
    context_blocks = []
    for i, (meta, score) in enumerate(retrieved, start=1):
        context_blocks.append(
            f"[Excerpt {i} | source: {meta['source_file']} | chunk #{meta['chunk_index']}]\n"
            f"{meta['text']}"
        )
    context_text = "\n\n---\n\n".join(context_blocks)

    return (
        f"Context excerpts:\n\n{context_text}\n\n"
        f"---\n\n"
        f"Question: {question}"
    )

async def answer_question(question: str, top_k: int | None = None) -> tuple[str, List[SourceChunk]]:
    
    store = get_vector_store()
    k = top_k or settings.top_k

    if store.total_chunks == 0:
        return (
            "No documents have been uploaded yet. Please upload a .pdf or .txt "
            "file via /upload before asking questions.",
            [],
        )

    embed_start = perf_counter()
    [query_vector] = await embed_texts([question])
    embed_ms = (perf_counter() - embed_start) * 1000

    search_start = perf_counter()
    retrieved = store.search(query_vector, top_k=k)
    search_ms = (perf_counter() - search_start) * 1000

    if not retrieved:
        return ("No relevant information was found in the uploaded documents.", [])

    user_prompt = _build_user_prompt(question, retrieved)

    generate_start = perf_counter()
    answer = await generate_answer(SYSTEM_PROMPT, user_prompt)
    generate_ms = (perf_counter() - generate_start) * 1000

    total_ms = embed_ms + search_ms + generate_ms


    ask_metrics.record(total_ms)

    sources = [
        SourceChunk(
            source_file=meta["source_file"],
            chunk_index=meta["chunk_index"],
            score=round(score, 4),
            text=meta["text"],
        )
        for meta, score in retrieved
    ]

    with mlflow.start_run():
        mlflow.log_param("question", question)
        mlflow.log_param("model", settings.chat_model)
        mlflow.log_param("retrieved_chunks", [m["text"][:200] for m, s in retrieved])
        mlflow.log_metric("total_ms", total_ms)
        mlflow.log_metric("num_chunks_retrieved", len(retrieved))
        mlflow.log_text(answer, "answer.txt")

    logger.info(
        f"ask_question timings: embed={embed_ms:.1f}ms search={search_ms:.1f}ms "
        f"generate={generate_ms:.1f}ms total={total_ms:.1f}ms"
    )

    return answer, sources
