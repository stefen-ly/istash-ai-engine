from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    DATABASE_URL: str
    INTERNAL_API_KEY: str | None = None
    INTERNAL_AI_API_KEY: str | None = None
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "qwen2.5:7b"
    AI_REQUEST_TIMEOUT_SECONDS: float = Field(default=60.0, gt=0, le=300)
    CORS_ORIGINS: list[str] = ["*"]
    ENV: str = "development"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()
