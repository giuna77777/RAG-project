# Minimal RAG API

A clean, explicit Retrieval-Augmented Generation (RAG) service built with
**FastAPI**, **FAISS**, and the **OpenAI SDK** (works with OpenAI itself or
any OpenAI-compatible endpoint — local or cloud).

No LangChain, no LlamaIndex — every step of the pipeline (text extraction,
chunking, embeddings, vector search, prompt construction) is plain, readable
Python so you can see exactly what's happening under the hood.

## How it works

```
/upload (.pdf or .txt)
   │
   ├─ extract_text()   → raw text from the file
   ├─ chunk_text()      → overlapping ~800-char chunks
   ├─ embed_texts()     → one embedding vector per chunk
   └─ VectorStore.add() → stored in FAISS + persisted to disk (storage/)

/ask { "question": "..." }
   │
   ├─ embed_texts([question])   → query embedding
   ├─ VectorStore.search()      → top-k most similar chunks (cosine similarity)
   ├─ build grounded prompt     → system prompt + retrieved context + question
   └─ generate_answer()         → LLM's answer, returned with source chunks
```

## Project structure

```
app/
  config.py        # Settings loaded from .env (pydantic-settings)
  schemas.py        # Pydantic request/response models
  llm_client.py     # OpenAI SDK wrapper (embeddings + chat) — swap providers here
  text_utils.py     # PDF/TXT extraction + overlapping chunking (pure Python)
  vector_store.py   # FAISS index wrapper + JSON metadata, with persistence
  rag_service.py     # Orchestration: ingestion pipeline + grounded Q&A pipeline
  main.py            # FastAPI app and routes
requirements.txt
.env.example
Dockerfile
.dockerignore
```

## Setup

### 1. Create a virtual environment and install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

On Windows PowerShell, use `Copy-Item .env.example .env` instead.

Edit `.env`:

- **Using OpenAI directly**: set `OPENAI_API_KEY` to your real key. Leave
  `OPENAI_BASE_URL` as `https://api.openai.com/v1`.
- **Using a local/compatible endpoint** (Ollama, LM Studio, vLLM, etc.): set
  `OPENAI_BASE_URL` to that server's `/v1` URL (e.g. `http://localhost:11434/v1`).
  `OPENAI_API_KEY` can be any placeholder string if the server doesn't check it.
  Make sure `CHAT_MODEL`, `EMBEDDING_MODEL`, and `EMBEDDING_DIM` match models
  that server actually serves.

> ⚠️ If you change `EMBEDDING_MODEL` to one with a different output
> dimension, update `EMBEDDING_DIM` to match **and** delete the `storage/`
> folder so a fresh, compatible FAISS index is created. Mixing vectors of
> different dimensions in one index will error.

### 3. Run the API

```bash
uvicorn app.main:app --reload
```

The API is now live at `http://localhost:8000`.
Interactive Swagger docs: `http://localhost:8000/docs`

## Testing it

### Via Swagger UI

Open `http://localhost:8000/docs`, try `POST /upload` (choose a `.pdf` or
`.txt` file), then try `POST /ask` with a question about that file's content.

### Via curl

**Upload a document:**

```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@/path/to/your/document.pdf"
```

Response:
```json
{
  "filename": "document.pdf",
  "chunks_added": 12,
  "total_chunks_in_index": 12
}
```

**Ask a question:**

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is this document about?"}'
```

Response:
```json
{
  "answer": "...",
  "sources": [
    {
      "source_file": "document.pdf",
      "chunk_index": 2,
      "score": 0.83,
      "text": "...the retrieved chunk text..."
    }
  ]
}
```

**Health check:**

```bash
curl http://localhost:8000/health
```

## Running with Docker

```bash
docker build -t minimal-rag .

docker run -p 8000:8000 \
  --env-file .env \
  -v "$(pwd)/storage:/code/storage" \
  minimal-rag
```

The `-v` volume mount persists the FAISS index and metadata across container
restarts. The API is then available at `http://localhost:8000`.

## Notes on design choices

- **Chunking** is character-based with overlap (default: 800 chars, 150
  overlap) — simple, dependency-free, and good enough to avoid cutting
  ideas in half at chunk boundaries. Tune `CHUNK_SIZE` / `CHUNK_OVERLAP` in `.env`.
- **Vector search** uses `faiss.IndexFlatIP` over L2-normalized vectors,
  which is equivalent to cosine similarity. It's an exact (not approximate)
  search — perfect for learning and for small-to-medium document collections.
  For very large corpora, you'd swap in an approximate index (e.g. `IndexIVFFlat`)
  without changing any other part of the pipeline.
- **Grounding against hallucination** happens in the system prompt
  (`app/rag_service.py`), which explicitly instructs the model to answer only
  from the retrieved context and to say so when the answer isn't there.
- **Persistence**: the FAISS index (`storage/index.faiss`) and chunk metadata
  (`storage/metadata.json`) are written to disk after every upload, so the
  index survives restarts.
- **Provider portability**: all LLM/embedding calls go through
  `app/llm_client.py`, which only uses `base_url` + standard OpenAI SDK calls.
  Point it at OpenAI or any OpenAI-compatible server without touching the
  rest of the code.
