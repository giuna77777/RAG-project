import json
import os
import threading
from typing import List, Optional
from app.interfaces import VectorStore, ChunkMetadata
from app.pinecone_ import PineconeVectorStore

import faiss
import numpy as np

from app.config import settings

class FaissVectorStore(VectorStore):
    def __init__(self, dim: int, index_path: str, metadata_path: str):
        self.dim = dim
        self.index_path = index_path
        self.metadata_path = metadata_path
        self._lock = threading.Lock()

        self.index: faiss.index
        self.metadata: List[ChunkMetadata]

        self._load_or_create()

    def _load_or_create(self) -> None:
        if os.path.exists(self.index_path) and os.path.exists(self.metadata_path):
            self.index = faiss.read_index(self.index_path)
            with open(self.metadata_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)
        else:
            self.index = faiss.IndexFlatIP(self.dim)
            self.metadata = []

    def _persist(self) -> None:
        os.makedirs(os.path.dirname(self.index_path) or ".", exist_ok=True)
        faiss.write_index(self.index, self.index_path)
        with open(self.metadata_path, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        faiss.normalize_L2(vectors)
        return vectors

    def add(self, vectors: List[List[float]], chunks: List[ChunkMetadata]) -> int:
        if len(vectors) != len(chunks):
            raise ValueError("vectors and chunks must have the same length")
        if not vectors:
            return len(self.metadata)

        array = np.array(vectors, dtype="float32")
        self._normalize(array)

        with self._lock:
            self.index.add(array)
            self.metadata.extend(chunks)
            self._persist()
            return len(self.metadata)

    def search(self, query_vector: List[float], top_k: int) -> List[tuple[ChunkMetadata, float]]:
        with self._lock:
            total = self.index.ntotal
            if total == 0:
                return []

            query = np.array([query_vector], dtype="float32")
            self._normalize(query)

            k = min(top_k, total)
            scores, indices = self.index.search(query, k)

        results: List[tuple[ChunkMetadata, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append((self.metadata[idx], float(score)))
        return results

    @property
    def total_chunks(self) -> int:
        return len(self.metadata)

vector_store: Optional[VectorStore] = None

def get_vector_store() -> VectorStore:
    """Lazily create the global VectorStore on first use."""
    global vector_store
    if vector_store is None:
        if settings.vector_store_backend == "pinecone":
            vector_store = PineconeVectorStore()
        else:
            vector_store = FaissVectorStore(
                dim=settings.embedding_dim,
                index_path=settings.faiss_index_path,
                metadata_path=settings.metadata_path,
            )
    return vector_store