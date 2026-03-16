"""Tests for feature engineering module."""

import chess
import numpy as np
import pytest

from app.services.feature_engineering import (
    ALL_FEATURE_NAMES,
    extract_features,
    features_to_array,
    features_summary,
)


class TestExtractFeatures:
    """Tests for the extract_features function."""

    def test_starting_position(self):
        """Features from the starting position should have known values."""
        board = chess.Board()
        feats = extract_features(board)

        assert feats["side_to_move"] == 1.0  # White to move
        assert feats["fullmove_number"] == 1.0
        assert feats["white_pawns"] == 8.0
        assert feats["black_pawns"] == 8.0
        assert feats["white_knights"] == 2.0
        assert feats["white_bishops"] == 2.0
        assert feats["white_rooks"] == 2.0
        assert feats["white_queens"] == 1.0
        assert feats["material_diff"] == 0.0
        assert feats["is_check"] == 0.0
        assert feats["is_checkmate"] == 0.0
        assert feats["legal_move_count"] == 20.0
        assert feats["white_has_bishop_pair"] == 1.0
        assert feats["black_has_bishop_pair"] == 1.0
        assert feats["white_can_castle_kingside"] == 1.0
        assert feats["white_can_castle_queenside"] == 1.0

    def test_scholars_mate(self):
        """Checkmate position should be detected."""
        board = chess.Board()
        for san in ["e4", "e5", "Qh5", "Nc6", "Bc4", "Nf6", "Qxf7#"]:
            board.push_san(san)

        feats = extract_features(board)
        assert feats["is_checkmate"] == 1.0
        assert feats["is_check"] == 1.0
        assert feats["side_to_move"] == 0.0  # Black to move (but checkmated)
        assert feats["legal_move_count"] == 0.0

    def test_material_imbalance(self):
        """Position with material imbalance should reflect in features."""
        # White has extra queen
        board = chess.Board("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        feats = extract_features(board)
        assert feats["material_diff"] > 0  # White has more material

    def test_with_metadata(self):
        """Metadata should populate clock and rating features."""
        board = chess.Board()
        meta = {
            "white_rating": 2000,
            "black_rating": 1800,
            "white_clock": 120.0,
            "black_clock": 90.0,
            "speed": "blitz",
            "increment": 2,
        }
        feats = extract_features(board, meta)

        assert feats["white_rating"] == 2000.0
        assert feats["black_rating"] == 1800.0
        assert feats["rating_diff"] == 200.0
        assert feats["white_clock"] == 120.0
        assert feats["black_clock"] == 90.0
        assert feats["is_blitz"] == 1.0
        assert feats["is_bullet"] == 0.0
        assert feats["increment"] == 2.0

    def test_engine_eval_features(self):
        """Engine eval should be included when provided."""
        board = chess.Board()
        feats = extract_features(board, engine_eval_cp=150.0)
        assert feats["engine_eval_cp"] == 150.0

        feats = extract_features(board, engine_eval_cp=-2000.0)
        assert feats["engine_eval_cp"] == -1500.0  # Clipped

    def test_piece_square_encoding(self):
        """Piece-square features should encode pieces correctly."""
        board = chess.Board()
        feats = extract_features(board)

        # Square a1 (index 0) should have a white rook (piece_type=4, color=white -> 4)
        assert feats["sq_0"] == 4.0  # White rook on a1
        # Square e1 (index 4) should have white king (piece_type=6 -> 6)
        assert feats["sq_4"] == 6.0  # White king on e1
        # Square e8 (index 60) should have black king (piece_type=6+6=12)
        assert feats["sq_60"] == 12.0

    def test_empty_squares(self):
        """Empty squares should be encoded as 0."""
        board = chess.Board()
        feats = extract_features(board)
        # e4 (square index 28) should be empty in starting position
        assert feats["sq_28"] == 0.0

    def test_all_features_present(self):
        """All expected feature names should be present."""
        board = chess.Board()
        feats = extract_features(board)
        for name in ALL_FEATURE_NAMES:
            assert name in feats, f"Missing feature: {name}"


class TestFeaturesToArray:
    """Tests for converting features to numpy array."""

    def test_correct_length(self):
        board = chess.Board()
        feats = extract_features(board)
        arr = features_to_array(feats)
        assert len(arr) == len(ALL_FEATURE_NAMES)
        assert arr.dtype == np.float32

    def test_values_match(self):
        board = chess.Board()
        feats = extract_features(board)
        arr = features_to_array(feats)
        for i, name in enumerate(ALL_FEATURE_NAMES):
            assert arr[i] == pytest.approx(feats[name], abs=1e-5), f"Mismatch for {name}"


class TestFeaturesSummary:
    """Tests for the human-readable feature summary."""

    def test_summary_keys(self):
        board = chess.Board()
        feats = extract_features(board)
        summary = features_summary(feats)
        assert "material_white" in summary
        assert "material_black" in summary
        assert "move_number" in summary
        assert "legal_moves" in summary


class TestPawnStructure:
    """Tests for pawn structure analysis."""

    def test_doubled_pawns(self):
        """Position with doubled pawns should be detected."""
        # White has doubled pawns on e-file
        board = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/4P3/PPPP1PPP/RNBQKBNR w KQkq - 0 1")
        feats = extract_features(board)
        assert feats["white_doubled_pawns"] >= 1

    def test_isolated_pawns(self):
        """Position with isolated pawn should be detected."""
        # White d-pawn is isolated (no c or e pawns)
        board = chess.Board("rnbqkbnr/pppppppp/8/8/3P4/8/PP3PPP/RNBQKBNR w KQkq - 0 1")
        feats = extract_features(board)
        assert feats["white_isolated_pawns"] >= 1
