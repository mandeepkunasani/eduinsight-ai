"""Application configuration loaded from environment variables (.env supported)."""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "EduInsight AI"
    environment: str = "development"

    # Database: any PostgreSQL URL (Supabase, Render, Railway, local)
    database_url: str = "postgresql+psycopg2://edu:edu@localhost:5432/eduinsight"

    # Security
    secret_key: str = "change-me-in-production"
    access_token_expire_minutes: int = 60 * 8
    jwt_algorithm: str = "HS256"

    # Initial admin account, created on first start if the users table is empty
    admin_email: str = "admin@eduinsight.ai"
    admin_password: str = "Admin@12345"
    admin_name: str = "System Administrator"

    # Comma-separated list of allowed frontend origins
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    max_upload_mb: int = 25
    log_level: str = "INFO"
    log_dir: str = "logs"

    @property
    def sqlalchemy_url(self) -> str:
        url = self.database_url
        # Supabase / Heroku style URLs start with postgres:// which SQLAlchemy rejects
        if url.startswith("postgres://"):
            url = "postgresql+psycopg2://" + url[len("postgres://"):]
        elif url.startswith("postgresql://"):
            url = "postgresql+psycopg2://" + url[len("postgresql://"):]
        return url

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
