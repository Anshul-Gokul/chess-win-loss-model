"""Live game monitoring service.

Polls a Lichess game at regular intervals, tracks position history,
and provides deduplicated prediction updates.
"""

import logging
import time
from typing import Any, Dict, List, Optional

import chess

from app.config import settings
from app.schemas import GameMetadata, LivePrediction, PredictionResponse
from app.services import lichess_client, predictor
from app.services.feature_engineering import features_summary

logger = logging.getLogger(__name__)


class LiveGameMonitor:
    """Monitors a live Lichess game and tracks prediction history."""

    def __init__(self, game_id: str):
        self.game_id = game_id
        self.history: List[Dict[str, Any]] = []
        self._last_fen: Optional[str] = None
        self._last_prediction: Optional[PredictionResponse] = None
        self._game_over = False
        self._final_result: Optional[str] = None

    def poll(self) -> LivePrediction:
        """Fetch current game state and run prediction.

        Returns:
            LivePrediction with current prediction and history.

        Raises:
            ValueError: If game is not found.
        """
        # Fetch current game state
        data = lichess_client.fetch_game_export(self.game_id)
        board, meta = lichess_client.game_data_to_board_and_meta(data)

        # Check if game is over
        status = data.get("status", "")
        if status in ("mate", "resign", "stalemate", "draw", "outoftime", "timeout", "aborted"):
            self._game_over = True
            winner = data.get("winner")
            if winner == "white":
                self._final_result = "White wins"
            elif winner == "black":
                self._final_result = "Black wins"
            else:
                self._final_result = "Draw"

        current_fen = board.fen()

        # Deduplication: skip if position hasn't changed
        if current_fen == self._last_fen and self._last_prediction is not None:
            return LivePrediction(
                prediction=self._last_prediction,
                history=self.history,
                is_game_over=self._game_over,
                final_result=self._final_result,
            )

        # Run prediction
        result = predictor.predict(board, meta)

        game_meta = GameMetadata(
            game_id=meta.get("game_id"),
            white_player=meta.get("white_player"),
            black_player=meta.get("black_player"),
            white_rating=meta.get("white_rating"),
            black_rating=meta.get("black_rating"),
            time_control=meta.get("time_control"),
            speed=meta.get("speed"),
            variant=meta.get("variant"),
            status=meta.get("status"),
            move_number=meta.get("move_number", 0),
            side_to_move=meta.get("side_to_move", "white"),
            fen=current_fen,
            last_move=meta.get("last_move"),
            white_clock=meta.get("white_clock"),
            black_clock=meta.get("black_clock"),
        )

        prediction = PredictionResponse(
            white_win_prob=round(result.white_win_prob, 4),
            draw_prob=round(result.draw_prob, 4),
            black_win_prob=round(result.black_win_prob, 4),
            predicted_result=result.predicted_result,
            confidence=round(result.confidence, 4),
            metadata=game_meta,
            features_summary=features_summary(result.features),
            latency_ms=round(result.latency_ms, 2),
            engine_eval=result.engine_eval_cp,
        )

        # Track history
        self.history.append(
            {
                "move_number": meta.get("move_number", 0),
                "fen": current_fen,
                "white_win_prob": prediction.white_win_prob,
                "draw_prob": prediction.draw_prob,
                "black_win_prob": prediction.black_win_prob,
                "timestamp": time.time(),
            }
        )

        self._last_fen = current_fen
        self._last_prediction = prediction

        return LivePrediction(
            prediction=prediction,
            history=self.history,
            is_game_over=self._game_over,
            final_result=self._final_result,
        )

    @property
    def is_game_over(self) -> bool:
        return self._game_over


# Registry of active monitors
_monitors: Dict[str, LiveGameMonitor] = {}


def get_monitor(game_id: str) -> LiveGameMonitor:
    """Get or create a monitor for the given game."""
    if game_id not in _monitors:
        _monitors[game_id] = LiveGameMonitor(game_id)
    return _monitors[game_id]


def remove_monitor(game_id: str) -> None:
    """Remove a monitor from the registry."""
    _monitors.pop(game_id, None)
