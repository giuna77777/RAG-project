from typing import List
from pinecone import Pinecone
from app.interfaces import VectorStore, ChunkMetadata
from app.config import settings

class PineconeVectorStore(VectorStore):
    def __init__(self):
        self.pc = Pinecone(api_key=settings.pinecone_api_key)
        self.index = self.pc.Index(settings.pinecone_index_name)

    def add(self, vectors, chunks) -> int:
        records = []
        for vector, chunk in zip(vectors, chunks):
            record_id = f"{chunk['source_file']}::{chunk['chunk_index']}"
            records.append({
                "id": record_id,
                "values": vector,
                "metadata": {
                    "source_file": chunk["source_file"],
                    "chunk_index": chunk["chunk_index"],
                    "text": chunk["text"]
                },
            })
        if records:
            self.index.upsert(vectors=records)
        stats = self.index.describe_index_stats()
        return int(stats.get("total_vector_count", 0))
    
    def search(self, query_vector: List[float], top_k: int) -> List[tuple[ChunkMetadata, float]]:
        response = self.index.query(
            vector=query_vector,
            top_k=top_k,
            include_metadata=True,
        )

        results: List[tuple[ChunkMetadata, float]] = []
        for match in response.matches:
            raw_meta = match.metadata or {}
            chunk_meta: ChunkMetadata = {
                "source_file": str(raw_meta.get("source_file", "")),
                "chunk_index": int(raw_meta.get("chunk_index", 0)),
                "text": str(raw_meta.get("text", "")),
            }
            results.append((chunk_meta, float(match.score)))
        return results

    @property
    def total_chunks(self) -> int:
        stats = self.index.describe_index_stats()
        return int(stats.get("total_vector_count", 0))
