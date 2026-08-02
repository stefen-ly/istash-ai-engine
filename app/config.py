from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    DATABASE_URL: str
    INTERNAL_API_KEY: str
    CORS_ORIGINS: list[str] = ["*"]
    ENV: str = "development"   # <-- add this, with a default

    class Config:
        env_file = ".env"
        extra = "ignore"

settings = Settings()