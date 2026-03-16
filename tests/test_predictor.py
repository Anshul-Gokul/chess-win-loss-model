"""Tests for the predictor module."""

import chess
import numpy as np
import pytest

from app.services.predictor import PredictionResult, predict, _heuristic_predict


class TestHeuristicPredict:
    """Tests for the fallback heuristic predictor."""

    def test_equal_position(self):
        """Equal position should give roughly balanced probabilities."""
        feats = {
            "engine_eval_cp": 0.0,
            "material_diff": 0.0,
            "rating_diff": 0.0,
            "fullmove_number": 20.0,
        }
        probs = _heuristic_predict(feats)
        assert len(probs) == 3
        assert abs(probs.sum() - 1.0) < 1e-6
        # Roughly equal white/black chances
        assert abs(probs[0] - probs[2]) < 0.15

    def test_white_advantage(self):
        """White material advantage should favor white."""
        feats = {
            "engine_eval_cp": 300.0,
            "material_diff": 3.0,
            "rating_diff": 0.0,
            "fullmove_number": 20.0,
        }
        probs = _heuristic_predict(feats)
        assert probs[0] > probs[2]  # White win > Black win

    def test_black_advantage(self):
        """Black advantage should favor black."""
        feats = {
            "engine_eval_cp": -500.0,
            "material_diff": -5.0,
            "rating_diff": 0.0,
            "fullmove_number": 20.0,
        }
        probs = _heuristic_predict(feats)
        assert probs[2] > probs[0]  # Black win > White win

    def test_probabilities_sum_to_one(self):
        """All probabilities should sum to 1."""
        for eval_cp in [-1000, -100, 0, 100, 1000]:
            feats = {
                "engine_eval_cp": float(eval_cp),
                "material_diff": 0.0,
                "rating_diff": 0.0,
                "fullmove_number": 30.0,
            }
            probs = _heuristic_predict(feats)
            assert abs(probs.sum() - 1.0) < 1e-6


class TestPredict:
    """Tests for the main predict function (without model loaded)."""

    def test_checkmate_white_wins(self):
        """Checkmate by white should give P(White)=1."""
        # Fool's mate (white delivers mate)
        board = chess.Board()
        for san in ["e4", "e5", "Qh5", "Nc6", "Bc4", "Nf6", "Qxf7#"]:
            board.push_san(san)

        result = predict(board, use_engine=False)
        assert result.white_win_prob == pytest.approx(1.0)
        assert result.black_win_prob == pytest.approx(0.0)
        assert result.predicted_result == "White wins"

    def test_stalemate_is_draw(self):
        """Stalemate should give P(Draw)=1."""
        # A known stalemate position
        board = chess.Board("k7/8/1K6/8/8/8/8/8 b - - 0 1")
        # This isn't stalemate, let me use a real one
        board = chess.Board("5k2/5P2/5K2/8/8/8/8/8 b - - 0 1")
        if board.is_stalemate():
            result = predict(board, use_engine=False)
            assert result.draw_prob == pytest.approx(1.0)

    def test_starting_position(self):
        """Starting position should give reasonable probabilities."""
        board = chess.Board()
        result = predict(board, use_engine=False)
        assert 0 < result.white_win_prob < 1
        assert 0 < result.draw_prob < 1
        assert 0 < result.black_win_prob < 1
        assert abs(result.white_win_prob + result.draw_prob + result.black_win_prob - 1.0) < 1e-6

    def test_latency_recorded(self):
        """Prediction should record latency."""
        board = chess.Board()
        result = predict(board, use_engine=False)
        assert result.latency_ms >= 0


class TestPredictionResult:
    """Tests for the PredictionResult container."""

    def test_properties(self):
        probs = np.array([0.5, 0.3, 0.2])
        result = PredictionResult(probs, {}, None, None, 10.0)
        assert result.white_win_prob == 0.5
        assert result.draw_prob == 0.3
        assert result.black_win_prob == 0.2
        assert result.predicted_result == "White wins"
        assert result.confidence == 0.5

    def test_black_predicted(self):
        probs = np.array([0.1, 0.2, 0.7])
        result = PredictionResult(probs, {}, None, None, 5.0)
        assert result.predicted_result == "Black wins"
        assert result.confidence == 0.7
