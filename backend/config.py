import os
from functools import lru_cache

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError


# Load environment variables from a .env file at project root if present.
load_dotenv()


class Settings(BaseModel):
    environment: str = Field(default=os.getenv("ENVIRONMENT", "development"))
    database_url: str = Field(default=os.getenv("DATABASE_URL", "sqlite:///./app.db"))

    gemini_api_key: str | None = Field(default=os.getenv("GEMINI_API_KEY"))
    gemini_model_name: str = Field(default=os.getenv("GEMINI_MODEL_NAME", "gemini-1.5-flash"))
    gemini_embedding_model: str = Field(
        default=os.getenv("GEMINI_EMBEDDING_MODEL", "models/text-embedding-004")
    )

    pinecone_api_key: str | None = Field(default=os.getenv("PINECONE_API_KEY"))
    pinecone_index_host: str | None = Field(default=os.getenv("PINECONE_INDEX_HOST"))
    pinecone_namespace: str = Field(default=os.getenv("PINECONE_NAMESPACE", "enterprise-docs"))

    similarity_threshold: float = Field(
        default_factory=lambda: float(os.getenv("SIMILARITY_THRESHOLD", "0.75"))
    )


@lru_cache
def get_settings() -> Settings:
    """
    Return cached application settings.
    This is intentionally lenient: missing API keys are handled at call sites
    so that the backend can still start without crashing.
    """
    try:
        return Settings()
    except ValidationError as exc:
        # Extremely unlikely with current fields, but keep safe.
        raise RuntimeError(f"Invalid configuration: {exc}") from exc

