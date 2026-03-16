"""Lichess API client for fetching live game state and game data."""

import logging
import re
from typing import Any, Dict, Optional, Tuple

import chess
import chess.pgn
import httpx
import io

from app.config import settings

logger = logging.getLogger(__name__)

# Lichess API base
LICHESS_API = "https://lichess.org/api"
LICHESS_BASE = "https://lichess.org"

# Regex to extract game ID from various Lichess URL formats
GAME_ID_PATTERN = re.compile(
    r"(?:https?://)?(?:www\.)?lichess\.org/(?:game/export/|embed/)?([a-zA-Z0-9]{8,12})(?:/(?:white|black))?(?:\?.*)?$"
)


def parse_game_id(input_str: str) -> str:
    """Extract game ID from a Lichess URL or raw game ID string.

    Args:
        input_str: Lichess URL or bare game ID.

    Returns:
        8-character game ID.

    Raises:
        ValueError: If the input cannot be parsed as a valid game ID.
    """
    input_str = input_str.strip()

    # Try URL pattern first
    match = GAME_ID_PATTERN.match(input_str)
    if match:
        return match.group(1)[:8]

    # Bare game ID (alphanumeric, 8-12 chars)
    if re.match(r"^[a-zA-Z0-9]{8,12}$", input_str):
        return input_str[:8]

    raise ValueError(
        f"Cannot parse Lichess game ID from: {input_str!r}. "
        "Expected a Lichess URL (https://lichess.org/XXXXX) or an 8-character game ID."
    )


def _headers() -> Dict[str, str]:
    """Build request headers, optionally with auth token."""
    h: Dict[str, str] = {"Accept": "application/json"}
    if settings.lichess_api_token:
        h["Authorization"] = f"Bearer {settings.lichess_api_token}"
    return h


def fetch_game_export(game_id: str) -> Dict[str, Any]:
    """Fetch game data via the Lichess game export API.

    Returns the full JSON export including moves, players, clocks, etc.
    """
    url = f"{LICHESS_API}/game/{game_id}"
    params = {"clocks": "true", "evals": "false", "opening": "true"}
    logger.info("Fetching game export: %s", url)

    resp = httpx.get(url, headers=_headers(), params=params, timeout=10.0)
    if resp.status_code == 404:
        raise ValueError(f"Game not found: {game_id}")
    if resp.status_code == 429:
        raise RuntimeError("Lichess API rate limit exceeded. Try again shortly.")
    resp.raise_for_status()
    return resp.json()


def fetch_game_stream(game_id: str) -> Dict[str, Any]:
    """Fetch current game state via the Lichess streaming endpoint.

    Uses the board game stream for ongoing games, falls back to export for finished.
    """
    # Try the TV/game stream first for live state
    url = f"{LICHESS_API}/game/{game_id}"
    params = {"clocks": "true"}
    logger.info("Fetching game state: %s", url)

    resp = httpx.get(url, headers=_headers(), params=params, timeout=10.0)
    if resp.status_code == 404:
        raise ValueError(f"Game not found: {game_id}")
    resp.raise_for_status()
    return resp.json()


def game_data_to_board_and_meta(
    data: Dict[str, Any],
) -> Tuple[chess.Board, Dict[str, Any]]:
    """Parse Lichess game JSON into a python-chess Board and metadata dict.

    Args:
        data: JSON response from Lichess API.

    Returns:
        Tuple of (Board at current position, metadata dict).
    """
    board = chess.Board()
    moves_str = data.get("moves", "")
    moves = moves_str.split() if moves_str else []

    for san in moves:
        try:
            board.push_san(san)
        except (chess.InvalidMoveError, chess.IllegalMoveError):
            logger.warning("Could not parse move: %s", san)
            break

    # Extract player info
    players = data.get("players", {})
    white_info = players.get("user") if "user" in players else players.get("white", {})
    black_info = players.get("black", {})

    # Handle nested player structure
    if "white" in players:
        white_info = players["white"]
        black_info = players["black"]

    white_user = white_info.get("user", white_info) if isinstance(white_info, dict) else {}
    black_user = black_info.get("user", black_info) if isinstance(black_info, dict) else {}

    # Clock info
    clocks = data.get("clocks", [])
    white_clock = None
    black_clock = None
    if clocks:
        # Clocks alternate: white_initial, black_initial, w_after_move1, b_after_move1, ...
        # Last two entries are current clocks
        if len(clocks) >= 2:
            if len(moves) % 2 == 0:
                # White to move: last clock entries are from black's last move
                white_clock = clocks[-2] / 100.0 if len(clocks) >= 2 else None
                black_clock = clocks[-1] / 100.0 if len(clocks) >= 1 else None
            else:
                white_clock = clocks[-1] / 100.0
                black_clock = clocks[-2] / 100.0 if len(clocks) >= 2 else None

    # Time control
    clock_data = data.get("clock", {})
    initial = clock_data.get("initial", 0)
    increment = clock_data.get("increment", 0)
    time_control = f"{initial}+{increment}" if clock_data else None

    meta = {
        "game_id": data.get("id", ""),
        "white_player": white_user.get("name", "Anonymous"),
        "black_player": black_user.get("name", "Anonymous"),
        "white_rating": white_info.get("rating"),
        "black_rating": black_info.get("rating"),
        "time_control": time_control,
        "speed": data.get("speed", "unknown"),
        "variant": data.get("variant", "standard"),
        "status": data.get("status", "unknown"),
        "move_number": board.fullmove_number,
        "side_to_move": "white" if board.turn == chess.WHITE else "black",
        "fen": board.fen(),
        "last_move": moves[-1] if moves else None,
        "white_clock": white_clock,
        "black_clock": black_clock,
        "initial_time": initial,
        "increment": increment,
    }

    return board, meta


def fen_to_board(fen: str) -> Tuple[chess.Board, Dict[str, Any]]:
    """Create a Board from a FEN string with minimal metadata."""
    board = chess.Board(fen)
    meta = {
        "game_id": None,
        "white_player": None,
        "black_player": None,
        "white_rating": None,
        "black_rating": None,
        "time_control": None,
        "speed": None,
        "variant": "standard",
        "status": "unknown",
        "move_number": board.fullmove_number,
        "side_to_move": "white" if board.turn == chess.WHITE else "black",
        "fen": fen,
        "last_move": None,
        "white_clock": None,
        "black_clock": None,
    }
    return board, meta


def pgn_to_board(pgn_text: str) -> Tuple[chess.Board, Dict[str, Any]]:
    """Parse PGN text and return the board at the final position."""
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if game is None:
        raise ValueError("Could not parse PGN text.")

    board = game.board()
    for move in game.mainline_moves():
        board.push(move)

    headers = game.headers
    meta = {
        "game_id": None,
        "white_player": headers.get("White", "Unknown"),
        "black_player": headers.get("Black", "Unknown"),
        "white_rating": _safe_int(headers.get("WhiteElo")),
        "black_rating": _safe_int(headers.get("BlackElo")),
        "time_control": headers.get("TimeControl"),
        "speed": None,
        "variant": headers.get("Variant", "standard"),
        "status": "pgn_import",
        "move_number": board.fullmove_number,
        "side_to_move": "white" if board.turn == chess.WHITE else "black",
        "fen": board.fen(),
        "last_move": None,
        "white_clock": None,
        "black_clock": None,
    }
    return board, meta


def _safe_int(val: Any) -> Optional[int]:
    """Safely convert a value to int, returning None on failure."""
    if val is None:
        return None
    try:
        return int(val)
    except (ValueError, TypeError):
        return None
