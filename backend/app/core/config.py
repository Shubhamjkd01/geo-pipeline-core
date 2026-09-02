"""SatQuery Global Configuration & Settings."""
import os
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env."""
    model_config = SettingsConfigDict(case_sensitive=True, env_file=".env", extra="ignore")

    PROJECT_NAME: str = "SatQuery"
    VERSION: str = "2.0.0"
    API_V1_STR: str = "/api/v1"
    
    # Paths
    CAPABILITIES_CONFIG_PATH: str = os.getenv("CAPABILITIES_CONFIG_PATH", "config/capabilities.yaml")
    MODELS_CONFIG_PATH: str = os.getenv("MODELS_CONFIG_PATH", "config/models.yaml")
    
    # Server configuration
    HOST: str = os.getenv("SATQUERY_HOST", "0.0.0.0")
    PORT: int = int(os.getenv("SATQUERY_PORT", 8000))
    LOG_LEVEL: str = os.getenv("SATQUERY_LOG_LEVEL", "INFO")
    
    # CORS
    BACKEND_CORS_ORIGINS: list[str] = ["*"]


settings = Settings()
