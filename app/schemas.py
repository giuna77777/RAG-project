from typing import List
from pydantic import BaseModel, Field

class UploadResponse(BaseModel):
    filename: str
    chunks_added: int
    total_chunks_in_index: int

class AskQuestion(BaseModel):
    question: str = Field(..., min_length=1, description="The question to ask the AI model from uploaded documents.")
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Optional override for how many chunks to retrieve. Defaults to server config.",
    )

class SourceChunk(BaseModel):
    source_file: str
    chunk_index: int
    score: float
    text: str

class AskResponse(BaseModel):
    answer: str
    sources: List[SourceChunk]