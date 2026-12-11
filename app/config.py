from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    openai_api_key: str = "sk-placeholder"
    openai_base_url: str = "https://api.openai.com/v1"
    chat_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536

    chunk_size: int = 800
    chunk_overlap: int = 150

    top_k: int = 5

    faiss_index_path: str = "storage/index.faiss"
    metadata_path: str = "storage/metadata.json"

    model_config: str = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    prompt_version: str = "v1"

    # pinecone
    pinecone_api_key: str = "pcsk-placeholder"
    pinecone_index_name: str = "rag-project-index"
    vector_store_backend: str = "pinecone"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

settings = Settings()