"""Stockfish engine integration for position evaluation.

Provides engine evaluation features when Stockfish is available,
with graceful degradation when it is not.
"""

import logging
import sqlite3
import threading
from pathlib import Path
from typing import Optional, Tuple

import chess
import chess.engine

from app.config import settings

logger = logging.getLogger(__name__)

# Thread-local storage for engine instances
_local = threading.local()

# SQLite cache for engine evaluations
_CACHE_DB = Path(settings.project_root) / "data" / "eval_cache.db"
_cache_lock = threading.Lock()


def _get_engine() -> Optional[chess.engine.SimpleEngine]:
    """Get or create a thread-local Stockfish engine instance."""
    if not settings.stockfish_path:
        return None

    engine = getattr(_local, "engine", None)
    if engine is not None:
        try:
            # Test if engine is still alive
            engine.ping()
            return engine
        except Exception:
            engine = None

    try:
        engine = chess.engine.SimpleEngine.popen_uci(settings.stockfish_path)
        _local.engine = engine
        logger.info("Stockfish engine initialized: %s", settings.stockfish_path)
        return engine
    except Exception as e:
        logger.warning("Could not initialize Stockfish: %s", e)
        return None


def is_available() -> bool:
    """Check if the engine is available."""
    return _get_engine() is not None


def evaluate(
    board: chess.Board,
    depth: Optional[int] = None,
    time_limit: Optional[float] = None,
) -> Tuple[Optional[float], Optional[int]]:
    """Evaluate a position using Stockfish.

    Args:
        board: The chess position to evaluate.
        depth: Search depth (overrides config).
        time_limit: Time limit in seconds (overrides config).

    Returns:
        Tuple of (centipawn_eval, mate_score).
        - centipawn_eval: Evaluation in centipawns from white's perspective, or None.
        - mate_score: Mate-in-N (positive = white mates), or None if no mate found.
    """
    # Check cache first
    fen = board.fen()
    cached = _cache_lookup(fen)
    if cached is not None:
        return cached

    engine = _get_engine()
    if engine is None:
        return None, None

    d = depth or settings.stockfish_depth
    t = time_limit or settings.stockfish_time_limit

    try:
        limit = chess.engine.Limit(depth=d, time=t)
        info = engine.analyse(board, limit)
        score = info.get("score")

        if score is None:
            return None, None

        pov = score.white()

        if pov.is_mate():
            mate_in = pov.mate()
            # Convert mate score to a large centipawn value for features
            cp = 10000 if mate_in > 0 else -10000
            result = (float(cp), mate_in)
        else:
            cp = pov.score()
            result = (float(cp) if cp is not None else None, None)

        # Cache the result
        _cache_store(fen, result[0], result[1])
        return result

    except Exception as e:
        logger.warning("Engine evaluation failed: %s", e)
        return None, None


def _init_cache_db() -> None:
    """Initialize the SQLite cache database."""
    _CACHE_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(_CACHE_DB))
    conn.execute(
        """CREATE TABLE IF NOT EXISTS eval_cache (
            fen TEXT PRIMARY KEY,
            cp REAL,
            mate INTEGER
        )"""
    )
    conn.commit()
    conn.close()


def _cache_lookup(fen: str) -> Optional[Tuple[Optional[float], Optional[int]]]:
    """Look up a cached evaluation."""
    try:
        _init_cache_db()
        conn = sqlite3.connect(str(_CACHE_DB))
        row = conn.execute("SELECT cp, mate FROM eval_cache WHERE fen = ?", (fen,)).fetchone()
        conn.close()
        if row:
            return (row[0], row[1])
        return None
    except Exception:
        return None


def _cache_store(fen: str, cp: Optional[float], mate: Optional[int]) -> None:
    """Store an evaluation in the cache."""
    try:
        with _cache_lock:
            _init_cache_db()
            conn = sqlite3.connect(str(_CACHE_DB))
            conn.execute(
                "INSERT OR REPLACE INTO eval_cache (fen, cp, mate) VALUES (?, ?, ?)",
                (fen, cp, mate),
            )
            conn.commit()
            conn.close()
    except Exception as e:
        logger.warning("Cache store failed: %s", e)


def shutdown() -> None:
    """Shut down the engine instance if running."""
    engine = getattr(_local, "engine", None)
    if engine is not None:
        try:
            engine.quit()
        except Exception:
            pass
        _local.engine = None
