"""Feature engineering from chess board states.

Extracts a comprehensive set of features from a python-chess Board object,
suitable for training and inference in the win/draw/loss prediction model.
"""

import logging
from typing import Any, Dict, List, Optional

import chess
import numpy as np

logger = logging.getLogger(__name__)

# Piece values (standard)
PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}

# Feature names for the full feature vector (excluding piece-square encoding)
CORE_FEATURE_NAMES: List[str] = [
    # Side to move
    "side_to_move",  # 1 = white, 0 = black
    # Move number
    "fullmove_number",
    "halfmove_clock",
    # Material counts
    "white_pawns",
    "white_knights",
    "white_bishops",
    "white_rooks",
    "white_queens",
    "black_pawns",
    "black_knights",
    "black_bishops",
    "black_rooks",
    "black_queens",
    # Material totals
    "white_material",
    "black_material",
    "material_diff",  # white - black
    "total_material",
    "white_non_pawn_material",
    "black_non_pawn_material",
    # Piece indicators
    "white_has_bishop_pair",
    "black_has_bishop_pair",
    # Castling rights
    "white_can_castle_kingside",
    "white_can_castle_queenside",
    "black_can_castle_kingside",
    "black_can_castle_queenside",
    "white_castling_rights_count",
    "black_castling_rights_count",
    # Check / terminal
    "is_check",
    "is_checkmate",
    "is_stalemate",
    "is_insufficient_material",
    # Mobility
    "legal_move_count",
    "capture_move_count",
    "check_move_count",
    # Pawn structure
    "white_doubled_pawns",
    "black_doubled_pawns",
    "white_isolated_pawns",
    "black_isolated_pawns",
    "white_passed_pawns",
    "black_passed_pawns",
    # King safety (simple)
    "white_king_file",
    "white_king_rank",
    "black_king_file",
    "black_king_rank",
    "kings_distance",
    # Center control
    "white_center_pawns",
    "black_center_pawns",
    "white_center_attacks",
    "black_center_attacks",
    # Game phase
    "game_phase",  # 0 = endgame, 1 = opening
    # Clock features (may be None -> filled with defaults)
    "white_clock",
    "black_clock",
    "clock_ratio",
    "white_time_pressure",
    "black_time_pressure",
    "increment",
    # Rating features (may be None -> filled with defaults)
    "white_rating",
    "black_rating",
    "rating_diff",
    "avg_rating",
    # Time control category one-hot
    "is_bullet",
    "is_blitz",
    "is_rapid",
    "is_classical",
    # Engine eval (may be None)
    "engine_eval_cp",
    "engine_mate_score",
]

# Piece-square feature names: 64 squares, each can be one of 12 piece types or empty
PIECE_SQUARE_FEATURE_NAMES: List[str] = [f"sq_{i}" for i in range(64)]

ALL_FEATURE_NAMES = CORE_FEATURE_NAMES + PIECE_SQUARE_FEATURE_NAMES

# Center squares
CENTER_SQUARES = [chess.D4, chess.D5, chess.E4, chess.E5]
EXTENDED_CENTER = CENTER_SQUARES + [
    chess.C3, chess.C4, chess.C5, chess.C6,
    chess.D3, chess.D6,
    chess.E3, chess.E6,
    chess.F3, chess.F4, chess.F5, chess.F6,
]


def extract_features(
    board: chess.Board,
    meta: Optional[Dict[str, Any]] = None,
    engine_eval_cp: Optional[float] = None,
    engine_mate_score: Optional[int] = None,
) -> Dict[str, float]:
    """Extract the full feature dictionary from a board state.

    Args:
        board: python-chess Board object.
        meta: Optional metadata dict with clock/rating info.
        engine_eval_cp: Engine evaluation in centipawns (from white's perspective).
        engine_mate_score: Mate-in-N score (positive = white mates, negative = black mates).

    Returns:
        Dictionary mapping feature names to float values.
    """
    if meta is None:
        meta = {}

    features: Dict[str, float] = {}

    # --- Side to move ---
    features["side_to_move"] = 1.0 if board.turn == chess.WHITE else 0.0

    # --- Move counters ---
    features["fullmove_number"] = float(board.fullmove_number)
    features["halfmove_clock"] = float(board.halfmove_clock)

    # --- Piece counts ---
    piece_counts = _count_pieces(board)
    features.update(piece_counts)

    # --- Material ---
    wm = _material(board, chess.WHITE)
    bm = _material(board, chess.BLACK)
    features["white_material"] = float(wm)
    features["black_material"] = float(bm)
    features["material_diff"] = float(wm - bm)
    features["total_material"] = float(wm + bm)
    features["white_non_pawn_material"] = float(wm - piece_counts["white_pawns"])
    features["black_non_pawn_material"] = float(bm - piece_counts["black_pawns"])

    # --- Bishop pair ---
    features["white_has_bishop_pair"] = 1.0 if piece_counts["white_bishops"] >= 2 else 0.0
    features["black_has_bishop_pair"] = 1.0 if piece_counts["black_bishops"] >= 2 else 0.0

    # --- Castling ---
    features["white_can_castle_kingside"] = 1.0 if board.has_kingside_castling_rights(chess.WHITE) else 0.0
    features["white_can_castle_queenside"] = 1.0 if board.has_queenside_castling_rights(chess.WHITE) else 0.0
    features["black_can_castle_kingside"] = 1.0 if board.has_kingside_castling_rights(chess.BLACK) else 0.0
    features["black_can_castle_queenside"] = 1.0 if board.has_queenside_castling_rights(chess.BLACK) else 0.0
    features["white_castling_rights_count"] = features["white_can_castle_kingside"] + features["white_can_castle_queenside"]
    features["black_castling_rights_count"] = features["black_can_castle_kingside"] + features["black_can_castle_queenside"]

    # --- Terminal states ---
    features["is_check"] = 1.0 if board.is_check() else 0.0
    features["is_checkmate"] = 1.0 if board.is_checkmate() else 0.0
    features["is_stalemate"] = 1.0 if board.is_stalemate() else 0.0
    features["is_insufficient_material"] = 1.0 if board.is_insufficient_material() else 0.0

    # --- Mobility ---
    legal_moves = list(board.legal_moves)
    features["legal_move_count"] = float(len(legal_moves))
    features["capture_move_count"] = float(sum(1 for m in legal_moves if board.is_capture(m)))
    features["check_move_count"] = float(_count_checking_moves(board, legal_moves))

    # --- Pawn structure ---
    wp = _pawn_structure(board, chess.WHITE)
    bp = _pawn_structure(board, chess.BLACK)
    features["white_doubled_pawns"] = float(wp["doubled"])
    features["black_doubled_pawns"] = float(bp["doubled"])
    features["white_isolated_pawns"] = float(wp["isolated"])
    features["black_isolated_pawns"] = float(bp["isolated"])
    features["white_passed_pawns"] = float(wp["passed"])
    features["black_passed_pawns"] = float(bp["passed"])

    # --- King position ---
    wk = board.king(chess.WHITE)
    bk = board.king(chess.BLACK)
    if wk is not None:
        features["white_king_file"] = float(chess.square_file(wk))
        features["white_king_rank"] = float(chess.square_rank(wk))
    else:
        features["white_king_file"] = 0.0
        features["white_king_rank"] = 0.0

    if bk is not None:
        features["black_king_file"] = float(chess.square_file(bk))
        features["black_king_rank"] = float(chess.square_rank(bk))
    else:
        features["black_king_file"] = 0.0
        features["black_king_rank"] = 0.0

    if wk is not None and bk is not None:
        features["kings_distance"] = float(chess.square_distance(wk, bk))
    else:
        features["kings_distance"] = 0.0

    # --- Center control ---
    features["white_center_pawns"] = float(
        sum(1 for sq in CENTER_SQUARES if board.piece_at(sq) == chess.Piece(chess.PAWN, chess.WHITE))
    )
    features["black_center_pawns"] = float(
        sum(1 for sq in CENTER_SQUARES if board.piece_at(sq) == chess.Piece(chess.PAWN, chess.BLACK))
    )
    features["white_center_attacks"] = float(_center_attacks(board, chess.WHITE))
    features["black_center_attacks"] = float(_center_attacks(board, chess.BLACK))

    # --- Game phase ---
    # Simple heuristic: phase based on non-pawn material (24 = max non-pawn material each side)
    max_npm = 2 * (3 + 3 + 5 + 5 + 3 + 3 + 9)  # 62
    current_npm = features["white_non_pawn_material"] + features["black_non_pawn_material"]
    features["game_phase"] = min(current_npm / max_npm, 1.0) if max_npm > 0 else 0.0

    # --- Clock features ---
    wc = meta.get("white_clock")
    bc = meta.get("black_clock")
    features["white_clock"] = float(wc) if wc is not None else -1.0
    features["black_clock"] = float(bc) if bc is not None else -1.0
    if wc is not None and bc is not None and bc > 0:
        features["clock_ratio"] = float(wc) / float(bc)
    else:
        features["clock_ratio"] = 1.0
    features["white_time_pressure"] = 1.0 if wc is not None and wc < 30 else 0.0
    features["black_time_pressure"] = 1.0 if bc is not None and bc < 30 else 0.0
    features["increment"] = float(meta.get("increment", 0))

    # --- Rating features ---
    wr = meta.get("white_rating")
    br = meta.get("black_rating")
    features["white_rating"] = float(wr) if wr is not None else 1500.0
    features["black_rating"] = float(br) if br is not None else 1500.0
    features["rating_diff"] = features["white_rating"] - features["black_rating"]
    features["avg_rating"] = (features["white_rating"] + features["black_rating"]) / 2.0

    # --- Time control category ---
    speed = meta.get("speed", "")
    features["is_bullet"] = 1.0 if speed == "bullet" else 0.0
    features["is_blitz"] = 1.0 if speed == "blitz" else 0.0
    features["is_rapid"] = 1.0 if speed == "rapid" else 0.0
    features["is_classical"] = 1.0 if speed == "classical" else 0.0

    # --- Engine eval ---
    if engine_eval_cp is not None:
        # Clip to reasonable range
        features["engine_eval_cp"] = float(np.clip(engine_eval_cp, -1500, 1500))
    else:
        features["engine_eval_cp"] = 0.0

    features["engine_mate_score"] = float(engine_mate_score) if engine_mate_score is not None else 0.0

    # --- Piece-square encoding ---
    # Each square encoded as: 0=empty, 1-6=white P/N/B/R/Q/K, 7-12=black P/N/B/R/Q/K
    for sq in range(64):
        piece = board.piece_at(sq)
        if piece is None:
            features[f"sq_{sq}"] = 0.0
        else:
            val = piece.piece_type  # 1-6
            if piece.color == chess.BLACK:
                val += 6
            features[f"sq_{sq}"] = float(val)

    return features


def features_to_array(features: Dict[str, float]) -> np.ndarray:
    """Convert feature dict to a numpy array in canonical order."""
    return np.array([features.get(name, 0.0) for name in ALL_FEATURE_NAMES], dtype=np.float32)


def features_summary(features: Dict[str, float]) -> Dict[str, Any]:
    """Return a human-readable summary of the most important features."""
    return {
        "material_white": features.get("white_material", 0),
        "material_black": features.get("black_material", 0),
        "material_diff": features.get("material_diff", 0),
        "move_number": features.get("fullmove_number", 0),
        "legal_moves": features.get("legal_move_count", 0),
        "is_check": bool(features.get("is_check", 0)),
        "game_phase": round(features.get("game_phase", 0), 2),
        "white_clock": features.get("white_clock", -1),
        "black_clock": features.get("black_clock", -1),
        "engine_eval_cp": features.get("engine_eval_cp", 0),
        "white_rating": features.get("white_rating", 1500),
        "black_rating": features.get("black_rating", 1500),
        "white_passed_pawns": features.get("white_passed_pawns", 0),
        "black_passed_pawns": features.get("black_passed_pawns", 0),
    }


# ---- Helper functions ----


def _count_pieces(board: chess.Board) -> Dict[str, float]:
    """Count pieces by type and color."""
    counts = {}
    for color_name, color in [("white", chess.WHITE), ("black", chess.BLACK)]:
        counts[f"{color_name}_pawns"] = float(len(board.pieces(chess.PAWN, color)))
        counts[f"{color_name}_knights"] = float(len(board.pieces(chess.KNIGHT, color)))
        counts[f"{color_name}_bishops"] = float(len(board.pieces(chess.BISHOP, color)))
        counts[f"{color_name}_rooks"] = float(len(board.pieces(chess.ROOK, color)))
        counts[f"{color_name}_queens"] = float(len(board.pieces(chess.QUEEN, color)))
    return counts


def _material(board: chess.Board, color: chess.Color) -> int:
    """Total material value for a side."""
    total = 0
    for piece_type, value in PIECE_VALUES.items():
        total += len(board.pieces(piece_type, color)) * value
    return total


def _count_checking_moves(board: chess.Board, legal_moves: list) -> int:
    """Count how many legal moves give check."""
    count = 0
    for move in legal_moves:
        board.push(move)
        if board.is_check():
            count += 1
        board.pop()
    return count


def _pawn_structure(board: chess.Board, color: chess.Color) -> Dict[str, int]:
    """Analyze pawn structure: doubled, isolated, passed pawns."""
    pawns = board.pieces(chess.PAWN, color)
    opp_pawns = board.pieces(chess.PAWN, not color)

    files_with_pawns = [chess.square_file(sq) for sq in pawns]
    opp_files = [chess.square_file(sq) for sq in opp_pawns]

    # Doubled: multiple pawns on the same file
    from collections import Counter
    file_counts = Counter(files_with_pawns)
    doubled = sum(c - 1 for c in file_counts.values() if c > 1)

    # Isolated: no friendly pawns on adjacent files
    isolated = 0
    for f in set(files_with_pawns):
        adj = {f - 1, f + 1} & set(range(8))
        if not adj & set(files_with_pawns):
            isolated += file_counts[f]

    # Passed: no opponent pawns on same or adjacent files ahead
    passed = 0
    direction = 1 if color == chess.WHITE else -1
    for sq in pawns:
        f = chess.square_file(sq)
        r = chess.square_rank(sq)
        adj_files = {f - 1, f, f + 1} & set(range(8))
        is_passed = True
        for opp_sq in opp_pawns:
            of = chess.square_file(opp_sq)
            orank = chess.square_rank(opp_sq)
            if of in adj_files:
                if color == chess.WHITE and orank > r:
                    is_passed = False
                    break
                elif color == chess.BLACK and orank < r:
                    is_passed = False
                    break
        if is_passed:
            passed += 1

    return {"doubled": doubled, "isolated": isolated, "passed": passed}


def _center_attacks(board: chess.Board, color: chess.Color) -> int:
    """Count how many center squares are attacked by the given color."""
    count = 0
    for sq in EXTENDED_CENTER:
        attackers = board.attackers(color, sq)
        count += len(attackers)
    return count
