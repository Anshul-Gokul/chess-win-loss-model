"""Pydantic schemas for API request/response models."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    """Request body for /predict endpoint."""

    lichess_url: Optional[str] = Field(None, description="Lichess game URL or game ID")
    fen: Optional[str] = Field(None, description="FEN string (alternative to URL)")
    pgn: Optional[str] = Field(None, description="PGN text (alternative to URL)")


class GameMetadata(BaseModel):
    """Metadata about the current game state."""

    game_id: Optional[str] = None
    white_player: Optional[str] = None
    black_player: Optional[str] = None
    white_rating: Optional[int] = None
    black_rating: Optional[int] = None
    time_control: Optional[str] = None
    speed: Optional[str] = None
    variant: Optional[str] = None
    status: Optional[str] = None
    move_number: int = 0
    side_to_move: str = "white"
    fen: str = ""
    last_move: Optional[str] = None
    white_clock: Optional[float] = None
    black_clock: Optional[float] = None


class PredictionResponse(BaseModel):
    """Response body for /predict endpoint."""

    white_win_prob: float
    draw_prob: float
    black_win_prob: float
    predicted_result: str
    confidence: float
    metadata: GameMetadata
    features_summary: Dict[str, Any] = {}
    latency_ms: float = 0.0
    engine_eval: Optional[float] = None
    model_version: str = "v1"


class LivePrediction(BaseModel):
    """Response for live monitoring updates."""

    prediction: PredictionResponse
    history: List[Dict[str, Any]] = []
    is_game_over: bool = False
    final_result: Optional[str] = None


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "ok"
    model_loaded: bool = False
    engine_available: bool = False
    version: str = "1.0.0"
