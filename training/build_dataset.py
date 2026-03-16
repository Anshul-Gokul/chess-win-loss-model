"""Build training dataset from PGN files.

Parses PGN games, samples positions at various stages, extracts features,
and labels each position with the final game result.
"""

import argparse
import io
import logging
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chess
import chess.pgn
import numpy as np
import pandas as pd
from tqdm import tqdm

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.services.feature_engineering import ALL_FEATURE_NAMES, extract_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = PROJECT_ROOT / "data"

# Result mapping
RESULT_MAP = {"1-0": 0, "0-1": 2, "1/2-1/2": 1}  # White win  # Black win  # Draw

# Positions to sample per game
SAMPLES_PER_GAME = 5

# Minimum move number to start sampling (skip opening book moves)
MIN_SAMPLE_MOVE = 6


def parse_pgn_file(
    pgn_path: Path,
    max_games: int = 50000,
    samples_per_game: int = SAMPLES_PER_GAME,
    min_move: int = MIN_SAMPLE_MOVE,
) -> pd.DataFrame:
    """Parse a PGN file and build a feature dataset.

    For each game:
    1. Replay all moves on the board.
    2. At several randomly sampled positions, extract features.
    3. Label with the final game result.

    Args:
        pgn_path: Path to the PGN file.
        max_games: Maximum number of games to process.
        samples_per_game: Number of positions to sample per game.
        min_move: Minimum fullmove number before sampling starts.

    Returns:
        DataFrame with one row per sampled position.
    """
    logger.info("Parsing PGN: %s", pgn_path)

    rows: List[Dict[str, float]] = []
    game_count = 0

    with open(pgn_path, "r", encoding="utf-8", errors="replace") as f:
        while game_count < max_games:
            game = chess.pgn.read_game(f)
            if game is None:
                break

            result_str = game.headers.get("Result", "*")
            if result_str not in RESULT_MAP:
                continue

            label = RESULT_MAP[result_str]

            # Extract metadata from headers
            meta = _extract_game_meta(game)

            # Collect all board positions
            board = game.board()
            positions: List[Tuple[chess.Board, int]] = []

            move_num = 0
            for node in game.mainline():
                board.push(node.move)
                move_num += 1
                fm = board.fullmove_number
                if fm >= min_move:
                    positions.append((board.copy(), move_num))

            if len(positions) < 2:
                continue

            # Sample positions
            n_samples = min(samples_per_game, len(positions))
            sampled = random.sample(positions, n_samples)

            for sampled_board, _ in sampled:
                try:
                    feats = extract_features(sampled_board, meta)
                    feats["label"] = float(label)
                    rows.append(feats)
                except Exception as e:
                    logger.debug("Feature extraction failed: %s", e)

            game_count += 1
            if game_count % 500 == 0:
                logger.info("Processed %d games, %d samples", game_count, len(rows))

    logger.info("Finished: %d games, %d total samples", game_count, len(rows))

    df = pd.DataFrame(rows)

    # Ensure all feature columns exist
    for col in ALL_FEATURE_NAMES:
        if col not in df.columns:
            df[col] = 0.0

    # Reorder columns: features first, then label
    feature_cols = [c for c in ALL_FEATURE_NAMES if c in df.columns]
    df = df[feature_cols + ["label"]]

    return df


def _extract_game_meta(game: chess.pgn.Game) -> Dict:
    """Extract metadata from PGN headers for feature engineering."""
    headers = game.headers

    # Parse time control
    tc = headers.get("TimeControl", "")
    initial_time = 0
    increment = 0
    if "+" in tc:
        parts = tc.split("+")
        try:
            initial_time = int(parts[0])
            increment = int(parts[1])
        except ValueError:
            pass

    # Determine speed category
    total_time = initial_time + 40 * increment
    if total_time < 180:
        speed = "bullet"
    elif total_time < 480:
        speed = "blitz"
    elif total_time < 1500:
        speed = "rapid"
    else:
        speed = "classical"

    return {
        "white_rating": _safe_int(headers.get("WhiteElo")),
        "black_rating": _safe_int(headers.get("BlackElo")),
        "time_control": tc,
        "initial_time": initial_time,
        "increment": increment,
        "speed": speed,
        "white_clock": float(initial_time) if initial_time > 0 else None,
        "black_clock": float(initial_time) if initial_time > 0 else None,
    }


def _safe_int(val) -> Optional[int]:
    if val is None:
        return None
    try:
        return int(val)
    except (ValueError, TypeError):
        return None


def generate_synthetic_dataset(n_samples: int = 50000) -> pd.DataFrame:
    """Generate a synthetic training dataset from random positions.

    This is a fallback for when real PGN data is not available.
    It creates positions by playing random legal moves from the starting
    position, then labels them based on material and heuristics.

    Args:
        n_samples: Number of samples to generate.

    Returns:
        DataFrame with features and labels.
    """
    logger.info("Generating %d synthetic training samples...", n_samples)
    rows = []
    rng = random.Random(42)

    for i in tqdm(range(n_samples), desc="Generating positions"):
        board = chess.Board()

        # Play random number of moves (6 to 80)
        n_moves = rng.randint(6, 80)
        for _ in range(n_moves):
            legal = list(board.legal_moves)
            if not legal or board.is_game_over():
                break
            # Weighted random: prefer captures and central moves slightly
            move = rng.choice(legal)
            board.push(move)

        if board.is_game_over():
            result = board.result()
            if result == "1-0":
                label = 0
            elif result == "0-1":
                label = 2
            else:
                label = 1
        else:
            # Heuristic label based on material advantage
            from app.services.feature_engineering import _material
            wm = _material(board, chess.WHITE)
            bm = _material(board, chess.BLACK)
            diff = wm - bm

            # Add noise to label assignment for realism
            noise = rng.gauss(0, 1.5)
            score = diff + noise

            if score > 2:
                label = 0  # White wins
            elif score < -2:
                label = 2  # Black wins
            else:
                label = 1  # Draw

        # Generate fake metadata
        speed = rng.choice(["bullet", "blitz", "rapid", "classical"])
        base_rating = rng.randint(1000, 2500)
        meta = {
            "white_rating": base_rating + rng.randint(-200, 200),
            "black_rating": base_rating + rng.randint(-200, 200),
            "speed": speed,
            "white_clock": rng.uniform(10, 600) if speed != "classical" else None,
            "black_clock": rng.uniform(10, 600) if speed != "classical" else None,
            "increment": rng.choice([0, 1, 2, 3, 5]),
        }

        try:
            feats = extract_features(board, meta)
            feats["label"] = float(label)
            rows.append(feats)
        except Exception:
            pass

    df = pd.DataFrame(rows)

    for col in ALL_FEATURE_NAMES:
        if col not in df.columns:
            df[col] = 0.0

    feature_cols = [c for c in ALL_FEATURE_NAMES if c in df.columns]
    df = df[feature_cols + ["label"]]

    logger.info("Generated %d synthetic samples", len(df))
    return df


def main():
    parser = argparse.ArgumentParser(description="Build training dataset from PGN files")
    parser.add_argument("--pgn", type=str, default=None, help="Path to PGN file")
    parser.add_argument("--output", type=str, default=None, help="Output CSV path")
    parser.add_argument("--max-games", type=int, default=10000, help="Max games to process")
    parser.add_argument("--samples-per-game", type=int, default=5, help="Positions to sample per game")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate synthetic dataset (no PGN needed)",
    )
    parser.add_argument("--n-synthetic", type=int, default=50000, help="Number of synthetic samples")

    args = parser.parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        df = generate_synthetic_dataset(args.n_synthetic)
    else:
        pgn_path = Path(args.pgn) if args.pgn else DATA_DIR / "lichess_sample_2024-01.pgn"
        if not pgn_path.exists():
            logger.error("PGN file not found: %s. Use --synthetic flag or download data first.", pgn_path)
            sys.exit(1)
        df = parse_pgn_file(pgn_path, args.max_games, args.samples_per_game)

    output = Path(args.output) if args.output else DATA_DIR / "training_data.csv"
    df.to_csv(output, index=False)
    logger.info("Dataset saved to %s (%d rows, %d columns)", output, len(df), len(df.columns))

    # Print label distribution
    if "label" in df.columns:
        dist = df["label"].value_counts().sort_index()
        logger.info("Label distribution:")
        for label_val, count in dist.items():
            name = {0: "White win", 1: "Draw", 2: "Black win"}.get(int(label_val), "?")
            logger.info("  %s: %d (%.1f%%)", name, count, 100 * count / len(df))


if __name__ == "__main__":
    main()
