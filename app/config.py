from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    groq_api_key: str
    groq_model: str = "llama-3.3-70b-versatile"
    openai_api_key: str = "dummy"
    openai_embedding_model: str = "text-embedding-3-small"

    chroma_host: str = "localhost"
    chroma_port: int = 8001
    chroma_collection: str = "rag_documents"

    chunk_size: int = 1000
    chunk_overlap: int = 200
    max_retrieval_docs: int = 5
    retrieval_score_threshold: float = 0.3

    fastapi_host: str = "0.0.0.0"
    fastapi_port: int = 8000

    upload_dir: str = "C:/tmp/uploads"

    class Config:
        env_file = ".env"
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    return Settings()