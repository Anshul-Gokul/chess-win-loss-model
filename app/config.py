"""Application configuration loaded from environment variables."""

from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Global application settings."""

    # Lichess
    lichess_api_token: Optional[str] = None

    # Stockfish
    stockfish_path: Optional[str] = None
    stockfish_depth: int = 12
    stockfish_time_limit: float = 0.5

    # Live monitoring
    live_poll_interval: float = 3.0

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Model
    model_path: str = "app/models/best_model.joblib"

    # Logging
    log_level: str = "INFO"

    # Project root
    project_root: Path = Path(__file__).resolve().parent.parent

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

    def get_model_path(self) -> Path:
        """Resolve model path relative to project root."""
        p = Path(self.model_path)
        if p.is_absolute():
            return p
        return self.project_root / p


settings = Settings()
