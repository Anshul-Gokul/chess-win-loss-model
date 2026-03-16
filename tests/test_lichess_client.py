"""Tests for the Lichess client module."""

import chess
import pytest

from app.services.lichess_client import (
    fen_to_board,
    game_data_to_board_and_meta,
    parse_game_id,
    pgn_to_board,
)


class TestParseGameId:
    """Tests for game ID parsing from various URL formats."""

    def test_standard_url(self):
        assert parse_game_id("https://lichess.org/abcd1234") == "abcd1234"

    def test_url_with_color(self):
        assert parse_game_id("https://lichess.org/abcd1234/white") == "abcd1234"
        assert parse_game_id("https://lichess.org/abcd1234/black") == "abcd1234"

    def test_url_with_www(self):
        assert parse_game_id("https://www.lichess.org/abcd1234") == "abcd1234"

    def test_bare_game_id(self):
        assert parse_game_id("abcd1234") == "abcd1234"

    def test_long_game_id(self):
        # 12-char IDs should be truncated to 8
        assert parse_game_id("abcd1234efgh") == "abcd1234"

    def test_whitespace(self):
        assert parse_game_id("  abcd1234  ") == "abcd1234"

    def test_invalid_url(self):
        with pytest.raises(ValueError):
            parse_game_id("not-a-valid-url")

    def test_empty_string(self):
        with pytest.raises(ValueError):
            parse_game_id("")

    def test_url_with_query_params(self):
        assert parse_game_id("https://lichess.org/abcd1234?v=1") == "abcd1234"


class TestFenToBoard:
    """Tests for FEN parsing."""

    def test_starting_position(self):
        board, meta = fen_to_board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        assert board.turn == chess.WHITE
        assert meta["side_to_move"] == "white"
        assert meta["move_number"] == 1

    def test_black_to_move(self):
        board, meta = fen_to_board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
        assert board.turn == chess.BLACK
        assert meta["side_to_move"] == "black"

    def test_metadata_defaults(self):
        _, meta = fen_to_board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        assert meta["white_player"] is None
        assert meta["white_rating"] is None
        assert meta["white_clock"] is None


class TestPgnToBoard:
    """Tests for PGN parsing."""

    def test_simple_pgn(self):
        pgn = """[White "Player1"]
[Black "Player2"]
[Result "1-0"]

1. e4 e5 2. Nf3 Nc6 1-0"""

        board, meta = pgn_to_board(pgn)
        assert meta["white_player"] == "Player1"
        assert meta["black_player"] == "Player2"
        assert board.fullmove_number == 3  # After 2...Nc6, next would be move 3
        assert meta["side_to_move"] == "white"

    def test_invalid_pgn(self):
        with pytest.raises(ValueError):
            pgn_to_board("")


class TestGameDataToBoard:
    """Tests for Lichess API JSON parsing."""

    def test_basic_game_data(self):
        data = {
            "id": "test1234",
            "moves": "e4 e5 Nf3 Nc6",
            "players": {
                "white": {"user": {"name": "Alice"}, "rating": 1500},
                "black": {"user": {"name": "Bob"}, "rating": 1600},
            },
            "clock": {"initial": 300, "increment": 3},
            "speed": "blitz",
            "variant": "standard",
            "status": "started",
        }

        board, meta = game_data_to_board_and_meta(data)
        assert meta["game_id"] == "test1234"
        assert meta["white_player"] == "Alice"
        assert meta["black_player"] == "Bob"
        assert meta["white_rating"] == 1500
        assert meta["speed"] == "blitz"
        assert board.fullmove_number == 3

    def test_empty_moves(self):
        data = {
            "id": "test0000",
            "moves": "",
            "players": {"white": {}, "black": {}},
            "status": "started",
        }
        board, meta = game_data_to_board_and_meta(data)
        assert board.fen() == chess.STARTING_FEN
