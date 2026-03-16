"""FastAPI application for chess win/draw/loss prediction.

Provides REST endpoints for single predictions, live game monitoring,
and a health check.
"""

import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from app.config import settings
from app.schemas import (
    GameMetadata,
    HealthResponse,
    LivePrediction,
    PredictionRequest,
    PredictionResponse,
)
from app.services import engine, lichess_client, predictor, live_monitor
from app.services.feature_engineering import features_summary

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup/shutdown lifecycle."""
    # Startup
    logger.info("Loading prediction model...")
    loaded = predictor.load_model()
    if not loaded:
        logger.warning(
            "No trained model found at %s. "
            "Run the training pipeline first, or the API will use heuristic predictions.",
            settings.get_model_path(),
        )
    logger.info("Engine available: %s", engine.is_available())
    logger.info("Chess prediction API ready.")
    yield
    # Shutdown
    engine.shutdown()


app = FastAPI(
    title="Chess Win Probability Predictor",
    description="Real-time win/draw/loss probability prediction from live Lichess games.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    return HealthResponse(
        status="ok",
        model_loaded=predictor.is_loaded(),
        engine_available=engine.is_available(),
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(req: PredictionRequest):
    """Predict win/draw/loss probabilities for a chess position.

    Accepts a Lichess URL, FEN string, or PGN text.
    """
    start = time.perf_counter()

    try:
        if req.lichess_url:
            game_id = lichess_client.parse_game_id(req.lichess_url)
            data = lichess_client.fetch_game_export(game_id)
            board, meta = lichess_client.game_data_to_board_and_meta(data)
        elif req.fen:
            board, meta = lichess_client.fen_to_board(req.fen)
        elif req.pgn:
            board, meta = lichess_client.pgn_to_board(req.pgn)
        else:
            raise HTTPException(
                status_code=400,
                detail="Provide at least one of: lichess_url, fen, or pgn.",
            )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=429, detail=str(e))
    except Exception as e:
        logger.error("Failed to fetch game: %s", e)
        raise HTTPException(status_code=502, detail=f"Failed to fetch game data: {e}")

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
        fen=meta.get("fen", board.fen()),
        last_move=meta.get("last_move"),
        white_clock=meta.get("white_clock"),
        black_clock=meta.get("black_clock"),
    )

    total_ms = (time.perf_counter() - start) * 1000

    return PredictionResponse(
        white_win_prob=round(result.white_win_prob, 4),
        draw_prob=round(result.draw_prob, 4),
        black_win_prob=round(result.black_win_prob, 4),
        predicted_result=result.predicted_result,
        confidence=round(result.confidence, 4),
        metadata=game_meta,
        features_summary=features_summary(result.features),
        latency_ms=round(total_ms, 2),
        engine_eval=result.engine_eval_cp,
    )


@app.get("/predict/live", response_model=LivePrediction)
async def predict_live(
    url: str = Query(..., description="Lichess game URL or game ID"),
):
    """Get live prediction for an ongoing Lichess game.

    Returns current prediction plus probability history.
    """
    try:
        game_id = lichess_client.parse_game_id(url)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    monitor = live_monitor.get_monitor(game_id)

    try:
        return monitor.poll()
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=429, detail=str(e))
    except Exception as e:
        logger.error("Live prediction failed: %s", e)
        raise HTTPException(status_code=502, detail=str(e))


@app.get("/game_state")
async def game_state(
    url: str = Query(..., description="Lichess game URL or game ID"),
):
    """Fetch current game state and metadata without prediction."""
    try:
        game_id = lichess_client.parse_game_id(url)
        data = lichess_client.fetch_game_export(game_id)
        board, meta = lichess_client.game_data_to_board_and_meta(data)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))

    return {
        "game_id": game_id,
        "fen": board.fen(),
        "metadata": meta,
        "legal_moves": [m.uci() for m in board.legal_moves],
        "is_game_over": board.is_game_over(),
    }


@app.get("/", response_class=HTMLResponse)
async def root():
    """Simple landing page."""
    return """
    <!DOCTYPE html>
    <html>
    <head><title>Chess Win Predictor</title></head>
    <body style="font-family: sans-serif; max-width: 800px; margin: 50px auto; padding: 20px;">
        <h1>Chess Win/Draw/Loss Predictor</h1>
        <p>API endpoints:</p>
        <ul>
            <li><code>GET /health</code> - Health check</li>
            <li><code>POST /predict</code> - Predict from URL, FEN, or PGN</li>
            <li><code>GET /predict/live?url=...</code> - Live game prediction</li>
            <li><code>GET /game_state?url=...</code> - Game state info</li>
            <li><code>GET /docs</code> - Interactive API documentation</li>
        </ul>
        <h3>Quick test</h3>
        <form id="predict-form">
            <input type="text" id="url-input" placeholder="Lichess URL or Game ID"
                   style="width: 400px; padding: 8px; font-size: 16px;">
            <button type="submit" style="padding: 8px 16px; font-size: 16px;">Predict</button>
        </form>
        <pre id="result" style="background: #f4f4f4; padding: 16px; margin-top: 16px; white-space: pre-wrap;"></pre>
        <script>
        document.getElementById('predict-form').onsubmit = async (e) => {
            e.preventDefault();
            const url = document.getElementById('url-input').value;
            const res = await fetch('/predict', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({lichess_url: url})
            });
            const data = await res.json();
            document.getElementById('result').textContent = JSON.stringify(data, null, 2);
        };
        </script>
    </body>
    </html>
    """
