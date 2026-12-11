System Architecture

This document explains how our RAG (Retrieval-Augmented Generation) service works, why we designed it this way, and how we would scale it up for heavier production traffic.

1. How Data Flows Through the System

Step A: Document Ingestion

Chunking (text_utils.py): Raw text is split into smaller overlapping pieces by character count so sentences cut off at the end of one chunk still appear at the start of the next.

Embedding & Storage (vector_store.py): Each chunk is converted into an embedding vector and saved using our VectorStore interface (add()). Depending on the environment config, this writes either to local FAISS (IndexFlatIP) or an external vector database (Weaviate/Pinecone).

Step B: Handling a User Question (POST /ask)

Request Entry (main.py): FastAPI receives the user's question, validates the payload, and starts a request timer.

Query Embedding (rag_service.py): The question is converted into a query vector (embed step).

Retrieval (vector_store.py): rag_service.py calls vector_store.search() to pull the most relevant text chunks (retrieve step). Because both backends share the same interface, rag_service.py does not need to know which vector store is active.

Prompt Assembly (prompts/): The service loads the configured version of our system prompt template (e.g., v1) and injects the retrieved chunks alongside the user's question.

Generation (rag_service.py): The LLM generates an answer grounded in the retrieved text (generate step).

Logging & Metrics:

Step-by-step timings (embed, retrieve, generate) and status codes are recorded in structured logs and exposed via /metrics.

The prompt version, retrieved chunks, model name, and final response are logged as an MLflow run for debugging and prompt evaluation.

2. Key Design Tradeoffs

Exact Search (IndexFlatIP) vs. External Vector DB (Weaviate / Pinecone)

What we did: Built a unified VectorStore abstraction supporting both in-memory FAISS (IndexFlatIP) and a production vector database selected via environment variables.

Why: IndexFlatIP performs exact similarity search without needing index training or external infrastructure. It is fast for smaller datasets (under ~100k chunks) and lets our pytest suite run offline with zero network calls. However, because it lives in single-process memory, data disappears on restart and search slows down linearly as data grows. Adding a managed/containerized vector DB behind the same interface gives us disk persistence, multi-worker support, and approximate nearest neighbor (HNSW) scaling in Docker Compose without rewriting rag_service.py.

Character Chunking vs. Token Chunking

What we did: Split documents by character length with a fixed character overlap.

Why: Character splitting is simple, fast, deterministic, and avoids adding heavy tokenizer dependencies to the service and CI pipeline. Adding overlap prevents losing facts that fall right on a chunk boundary. The tradeoff is that character count is only a rough estimate of LLM token count (roughly 4 characters per token in English), so dense text or code can occasionally pack more tokens than expected.

Externalized, Versioned Prompts & Hallucination Control

What we did: Moved prompts out of Python code into versioned template files and separated system rules from retrieved context.

Why: Storing prompts as versioned files lets us A/B test prompt changes or roll back bad edits via configuration instead of redeploying application code. Inside the prompt, we prevent hallucinations using two simple rules:

Strict grounding: Instruct the model to answer only using the provided context blocks.

Explicit fallback: Tell the model to clearly say "I don't know based on the provided documents" when the answer isn't in the context, rather than guessing.

3. What We Would Change at 10x Scale

If traffic and document volume grew 10x, three main bottlenecks would show up first:

Async I/O & Semantic Caching: Right now, waiting on embedding and LLM API calls ties up worker threads. At 10x traffic, we would switch all external calls to async/await, stream responses back to users, and put a Redis semantic cache in front of the LLM so repeated or nearly identical questions return immediately.

Hybrid Search & Reranking: Pure vector search sometimes misses exact product names, IDs, or technical acronyms. At larger scale, we would combine vector search with keyword search (BM25) in our vector DB and add a lightweight cross-encoder reranker to pick the top 3–5 chunks before calling the LLM.

Background Telemetry & Automated Evals: Logging full payloads to MLflow during /ask adds latency if the tracking server slows down. At scale, we would push MLflow logging to a background queue and run automated evaluation checks (measuring faithfulness and retrieval accuracy) in CI before promoting new prompt versions.