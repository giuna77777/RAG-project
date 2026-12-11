from typing import List, TypedDict
from abc import ABC, abstractmethod

class ChunkMetadata(TypedDict):
    source_file: str
    chunk_index: int
    text: str

class VectorStore(ABC):
    @abstractmethod
    def add(self, vectors: List[List[float]], chunks: List[ChunkMetadata]) -> int:
        ...

    @abstractmethod
    def search(self, query_vector: List[float], top_k: int) -> List[tuple[ChunkMetadata, float]]:
        ...

    @property
    @abstractmethod
    def total_chunks(self) -> int:
        ...