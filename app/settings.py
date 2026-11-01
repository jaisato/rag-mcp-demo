from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # `class Config` está obsoleto desde pydantic 2.0 (aviso en cada arranque y
    # se elimina en la 3.0).
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: str = "local"
    log_level: str = "INFO"
    qdrant_url: str = "http://qdrant:6333"
    qdrant_collection: str = "docs"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    enable_reranker: bool = True
    enable_langfuse: bool = False
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "http://langfuse:3000"
    otel_exporter_otlp_endpoint: str = "http://otel-collector:4317"
    otel_service_name: str = "rag-mcp-api"
    llm_provider: str = "extractive"
    hf_model_id: str = "google/flan-t5-base"

settings = Settings()
