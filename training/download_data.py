"""Download historical PGN data from Lichess for model training.

Uses the Lichess game export API to download rated standard games.
Games are saved as PGN files in the data/ directory.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# Lichess API endpoints
LICHESS_API = "https://lichess.org/api"


def download_games_by_user(
    username: str,
    max_games: int = 500,
    perf_type: str = "blitz",
    rated_only: bool = True,
    output_path: Path | None = None,
) -> Path:
    """Download games for a specific Lichess user.

    Args:
        username: Lichess username.
        max_games: Maximum number of games to download.
        perf_type: Game type (bullet, blitz, rapid, classical).
        rated_only: Only download rated games.
        output_path: Output file path. Defaults to data/{username}_{perf_type}.pgn.

    Returns:
        Path to the downloaded PGN file.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        output_path = DATA_DIR / f"{username}_{perf_type}.pgn"

    url = f"{LICHESS_API}/games/user/{username}"
    params = {
        "max": max_games,
        "perfType": perf_type,
        "rated": str(rated_only).lower(),
        "clocks": "true",
        "evals": "false",
        "opening": "true",
    }
    headers = {"Accept": "application/x-chess-pgn"}

    logger.info("Downloading up to %d %s games for user '%s'...", max_games, perf_type, username)

    resp = requests.get(url, params=params, headers=headers, stream=True, timeout=120)
    resp.raise_for_status()

    total_bytes = 0
    with open(output_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)
            total_bytes += len(chunk)

    logger.info("Downloaded %.1f KB to %s", total_bytes / 1024, output_path)
    return output_path


def download_lichess_database_sample(
    month: str = "2024-01",
    variant: str = "standard",
    max_games: int = 10000,
    output_path: Path | None = None,
) -> Path:
    """Download a sample from the Lichess open database.

    Since the full database dumps are very large (tens of GB), this function
    downloads games from known active players as a practical alternative.

    For production training, download full database dumps from:
    https://database.lichess.org/

    Args:
        month: Target month (used for filename only).
        variant: Game variant.
        max_games: Total games to collect.
        output_path: Output file path.

    Returns:
        Path to the collected PGN file.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        output_path = DATA_DIR / f"lichess_sample_{month}.pgn"

    # Sample from known active players to build a diverse dataset
    # In production, replace with database.lichess.org bulk downloads
    sample_users = [
        "DrNykterstein",  # Magnus Carlsen
        "Hikaru",
        "nihalsarin2004",
        "GMWSO",
        "penguingm1",
        "alireza2003",
        "Polish_Fighter3000",
        "Msb2",
        "Zhigalko_Sergei",
        "LachesisQ",
    ]

    games_per_user = max(max_games // len(sample_users), 50)
    all_pgns = []

    for user in sample_users:
        try:
            logger.info("Fetching games for %s...", user)
            path = download_games_by_user(
                user,
                max_games=games_per_user,
                perf_type="blitz",
                output_path=DATA_DIR / f"_temp_{user}.pgn",
            )
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                all_pgns.append(f.read())
            path.unlink()  # Clean up temp file
            time.sleep(1.5)  # Rate limiting
        except Exception as e:
            logger.warning("Failed to fetch games for %s: %s", user, e)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(all_pgns))

    logger.info("Collected sample dataset: %s", output_path)
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Download chess game data from Lichess")
    parser.add_argument(
        "--mode",
        choices=["user", "sample"],
        default="sample",
        help="Download mode: 'user' for a specific user, 'sample' for a diverse sample.",
    )
    parser.add_argument("--username", type=str, default="DrNykterstein", help="Lichess username (for user mode)")
    parser.add_argument("--max-games", type=int, default=2000, help="Maximum games to download")
    parser.add_argument("--perf-type", type=str, default="blitz", help="Game type")
    parser.add_argument("--output", type=str, default=None, help="Output file path")

    args = parser.parse_args()
    output = Path(args.output) if args.output else None

    if args.mode == "user":
        download_games_by_user(args.username, args.max_games, args.perf_type, output_path=output)
    else:
        download_lichess_database_sample(max_games=args.max_games, output_path=output)


if __name__ == "__main__":
    main()
