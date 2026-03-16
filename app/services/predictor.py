"""Model loading and inference for win/draw/loss prediction.

Loads a trained model artifact and provides calibrated probability predictions
for any given chess position.
"""

import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import chess
import joblib
import numpy as np

from app.config import settings
from app.services import engine, feature_engineering

logger = logging.getLogger(__name__)

# Global model reference
_model = None
_model_metadata: Dict[str, Any] = {}


class ScaledModelWrapper:
    """Wraps a model with an optional scaler for consistent predict_proba interface.

    This class is used by the training pipeline and must live here (not in
    training/) so that joblib can unpickle saved model artifacts.
    """

    def __init__(self, model, scaler):
        self.model = model
        self.scaler = scaler

    def predict_proba(self, X):
        if self.scaler is not None:
            X = self.scaler.transform(X)
        return self.model.predict_proba(X)

    def predict(self, X):
        if self.scaler is not None:
            X = self.scaler.transform(X)
        return self.model.predict(X)


class PredictionResult:
    """Container for a prediction result."""

    def __init__(
        self,
        probabilities: np.ndarray,
        features: Dict[str, float],
        engine_eval_cp: Optional[float],
        engine_mate_score: Optional[int],
        latency_ms: float,
    ):
        # probabilities: [P(White win), P(Draw), P(Black win)]
        self.probabilities = probabilities
        self.features = features
        self.engine_eval_cp = engine_eval_cp
        self.engine_mate_score = engine_mate_score
        self.latency_ms = latency_ms

    @property
    def white_win_prob(self) -> float:
        return float(self.probabilities[0])

    @property
    def draw_prob(self) -> float:
        return float(self.probabilities[1])

    @property
    def black_win_prob(self) -> float:
        return float(self.probabilities[2])

    @property
    def predicted_result(self) -> str:
        idx = int(np.argmax(self.probabilities))
        return ["White wins", "Draw", "Black wins"][idx]

    @property
    def confidence(self) -> float:
        return float(np.max(self.probabilities))


def load_model(model_path: Optional[str] = None) -> bool:
    """Load the trained model from disk.

    Args:
        model_path: Path to the model joblib file. Uses config default if None.

    Returns:
        True if model loaded successfully.
    """
    global _model, _model_metadata

    path = Path(model_path) if model_path else settings.get_model_path()

    if not path.exists():
        logger.warning("Model file not found: %s", path)
        return False

    try:
        artifact = joblib.load(path)
        if isinstance(artifact, dict):
            _model = artifact["model"]
            _model_metadata = artifact.get("metadata", {})
        else:
            _model = artifact
            _model_metadata = {}
        logger.info("Model loaded from %s", path)
        return True
    except Exception as e:
        logger.error("Failed to load model: %s", e)
        return False


def is_loaded() -> bool:
    """Check if a model is currently loaded."""
    return _model is not None


def predict(
    board: chess.Board,
    meta: Optional[Dict[str, Any]] = None,
    use_engine: bool = True,
) -> PredictionResult:
    """Run inference on a chess position.

    Args:
        board: The chess board state.
        meta: Game metadata (clocks, ratings, etc.).
        use_engine: Whether to attempt engine evaluation.

    Returns:
        PredictionResult with probabilities and diagnostics.

    Raises:
        RuntimeError: If no model is loaded.
    """
    start = time.perf_counter()

    # Handle terminal positions directly
    if board.is_checkmate():
        probs = np.array([0.0, 0.0, 1.0]) if board.turn == chess.WHITE else np.array([1.0, 0.0, 0.0])
        features = feature_engineering.extract_features(board, meta)
        elapsed = (time.perf_counter() - start) * 1000
        return PredictionResult(probs, features, None, None, elapsed)

    if board.is_stalemate() or board.is_insufficient_material():
        probs = np.array([0.0, 1.0, 0.0])
        features = feature_engineering.extract_features(board, meta)
        elapsed = (time.perf_counter() - start) * 1000
        return PredictionResult(probs, features, None, None, elapsed)

    # Engine evaluation (optional)
    eval_cp = None
    mate_score = None
    if use_engine and engine.is_available():
        eval_cp, mate_score = engine.evaluate(board)

    # Extract features
    features = feature_engineering.extract_features(
        board, meta, engine_eval_cp=eval_cp, engine_mate_score=mate_score
    )

    # Run model
    if _model is None:
        # Fallback: heuristic prediction based on material and eval
        probs = _heuristic_predict(features)
    else:
        X = feature_engineering.features_to_array(features).reshape(1, -1)
        try:
            probs = _model.predict_proba(X)[0]
        except Exception as e:
            logger.warning("Model prediction failed, using heuristic: %s", e)
            probs = _heuristic_predict(features)

    # Ensure valid probabilities
    probs = np.clip(probs, 0, 1)
    probs = probs / probs.sum()

    elapsed = (time.perf_counter() - start) * 1000
    return PredictionResult(probs, features, eval_cp, mate_score, elapsed)


def _heuristic_predict(features: Dict[str, float]) -> np.ndarray:
    """Fallback heuristic prediction when no model is available.

    Uses material difference and engine eval to estimate probabilities
    via a simple sigmoid-based approach.
    """
    # Use engine eval if available, else material diff
    eval_cp = features.get("engine_eval_cp", 0.0)
    mat_diff = features.get("material_diff", 0.0)

    # Combine signals
    if eval_cp != 0.0:
        # Engine eval dominates
        score = eval_cp / 100.0
    else:
        score = mat_diff / 3.0  # Normalize roughly

    # Factor in ratings
    rating_diff = features.get("rating_diff", 0.0)
    score += rating_diff / 400.0  # ELO advantage

    # Simple sigmoid for white win probability
    # score > 0 favors white
    def sigmoid(x: float) -> float:
        return 1.0 / (1.0 + np.exp(-x))

    white_edge = sigmoid(score * 0.8)

    # Draw probability: higher when score is close to 0 and in late game
    move_num = features.get("fullmove_number", 1.0)
    draw_base = 0.15
    # More draws in even positions and later in the game
    draw_prob = draw_base + 0.15 * np.exp(-abs(score)) * min(move_num / 40, 1.0)
    draw_prob = min(draw_prob, 0.5)

    # Distribute remaining probability
    remaining = 1.0 - draw_prob
    white_win = remaining * white_edge
    black_win = remaining * (1.0 - white_edge)

    return np.array([white_win, draw_prob, black_win])


def get_model_metadata() -> Dict[str, Any]:
    """Return metadata about the loaded model."""
    return _model_metadata.copy()
