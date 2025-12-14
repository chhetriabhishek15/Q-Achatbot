"""Configuration management utility."""

import os
import yaml
from pathlib import Path
from typing import Dict, Any
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class Settings(BaseSettings):
    """Application settings from environment variables."""

    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    chroma_persist_dir: str = os.getenv("CHROMA_PERSIST_DIR", "./vector_db")
    model_cache_dir: str = os.getenv("MODEL_CACHE_DIR", "./model_cache")

    class Config:
        """Pydantic config."""

        env_file = ".env"
        case_sensitive = False

    def validate_api_key(self) -> None:
        """Validate that Gemini API key is set."""
        if not self.gemini_api_key or self.gemini_api_key.strip() == "":
            raise ValueError(
                "GEMINI_API_KEY is not set. Please set it in your .env file or environment variables."
            )


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to the YAML configuration file

    Returns:
        Dictionary containing configuration values
    """
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_file, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    return config or {}


def get_settings() -> Settings:
    """
    Get application settings.

    Returns:
        Settings instance with environment variables
    """
    return Settings()

