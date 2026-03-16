# Chess Win/Draw/Loss Probability Predictor

End-to-end ML pipeline that predicts **real-time win, draw, and loss probabilities** from live Lichess game states. Accepts a Lichess game URL, extracts the current position, computes 100+ chess-state features, and runs a trained multiclass model to return calibrated probabilities.

## Architecture

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  Lichess API │────▶│   Feature    │────▶│   ML Model   │────▶│  FastAPI /   │
│  / FEN / PGN │     │  Engineering │     │  (XGBoost)   │     │  Dashboard   │
└──────────────┘     └──────────────┘     └──────────────┘     └──────────────┘
                           │                     │
                     ┌─────▼─────┐         ┌─────▼─────┐
                     │ Stockfish │         │  SQLite    │
                     │ (optional)│         │  Cache     │
                     └───────────┘         └───────────┘
```

**Training pipeline:** Download PGN → Parse positions → Extract features → Label with game result → Train models → Evaluate → Save best model

**Inference pipeline:** Lichess URL → Fetch game state → Extract features → Run model → Return calibrated probabilities

## Features

### Input Methods
- Lichess game URL (`https://lichess.org/XXXXXXXX`)
- Raw game ID
- FEN string
- PGN text

### 100+ Engineered Features
- **Material:** piece counts, material balance, non-pawn material, bishop pair
- **Position:** piece-square encoding (64 squares), center control, king positions
- **Pawn structure:** doubled, isolated, passed pawn counts
- **Mobility:** legal move count, captures, checking moves
- **Game state:** check/checkmate/stalemate flags, castling rights, game phase
- **Clock:** time remaining, clock ratio, time pressure flags
- **Ratings:** player ratings, rating difference, average rating
- **Engine eval:** Stockfish centipawn evaluation (optional)
- **Time control:** bullet/blitz/rapid/classical classification

### Models
- Logistic Regression (baseline)
- XGBoost (primary)
- Random Forest
- Isotonic probability calibration
- Automatic best-model selection by log loss

### Evaluation Metrics
- Multiclass log loss
- Top-class accuracy
- Per-class Brier scores
- Calibration quality
- Confusion matrix
- Full classification report

## Project Structure

```
chess/
├── app/
│   ├── main.py                  # FastAPI application
│   ├── schemas.py               # Pydantic request/response models
│   ├── config.py                # Environment-based configuration
│   ├── services/
│   │   ├── lichess_client.py    # Lichess API integration
│   │   ├── feature_engineering.py # 100+ feature extraction
│   │   ├── predictor.py         # Model loading and inference
│   │   ├── live_monitor.py      # Live game polling with deduplication
│   │   └── engine.py            # Stockfish integration + SQLite cache
│   └── models/
│       └── best_model.joblib    # Trained model artifact
├── training/
│   ├── download_data.py         # Lichess PGN data download
│   ├── build_dataset.py         # Feature extraction + dataset creation
│   ├── train_model.py           # Multi-model training + evaluation
│   └── evaluate.py              # Evaluation metrics suite
├── dashboard/
│   └── streamlit_app.py         # Live prediction dashboard
├── tests/
│   ├── test_feature_engineering.py
│   ├── test_lichess_client.py
│   └── test_predictor.py
├── data/                        # Training data (gitignored)
├── requirements.txt
├── .env.example
└── README.md
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the model

**Option A: Synthetic data (no downloads needed, fast)**
```bash
python -m training.build_dataset --synthetic --n-synthetic 50000
python -m training.train_model
```

**Option B: Real Lichess data**
```bash
python -m training.download_data --mode sample --max-games 5000
python -m training.build_dataset --max-games 5000
python -m training.train_model
```

### 3. Run the API

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 4. Run the dashboard

```bash
streamlit run dashboard/streamlit_app.py
```

### 5. Run tests

```bash
pytest tests/ -v
```

## Configuration

Copy `.env.example` to `.env` and configure:

```bash
cp .env.example .env
```

Key settings:
- `STOCKFISH_PATH` — Path to Stockfish binary (optional, improves accuracy)
- `LICHESS_API_TOKEN` — Lichess API token (optional, increases rate limits)
- `STOCKFISH_DEPTH` — Engine search depth (default: 12)
- `LIVE_POLL_INTERVAL` — Live game refresh interval in seconds (default: 3)

## API Endpoints

### `GET /health`
Health check with model and engine status.

### `POST /predict`
Predict from a Lichess URL, FEN, or PGN.

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"lichess_url": "https://lichess.org/abcd1234"}'
```

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"}'
```

### `GET /predict/live?url=...`
Live game prediction with probability history and deduplication.

```bash
curl "http://localhost:8000/predict/live?url=https://lichess.org/abcd1234"
```

### `GET /game_state?url=...`
Fetch game state and metadata without prediction.

### `GET /docs`
Interactive Swagger API documentation.

## Example Response

```json
{
  "white_win_prob": 0.5234,
  "draw_prob": 0.2891,
  "black_win_prob": 0.1875,
  "predicted_result": "White wins",
  "confidence": 0.5234,
  "metadata": {
    "game_id": "abcd1234",
    "white_player": "Magnus",
    "black_player": "Hikaru",
    "white_rating": 2850,
    "black_rating": 2780,
    "time_control": "180+2",
    "speed": "blitz",
    "move_number": 23,
    "side_to_move": "black",
    "fen": "r1bq1rk1/ppp2ppp/2n2n2/3pp3/2B1P3/3P1N2/PPP2PPP/RNBQ1RK1 b - - 0 7",
    "white_clock": 142.5,
    "black_clock": 118.3
  },
  "features_summary": {
    "material_white": 39,
    "material_black": 39,
    "material_diff": 0,
    "move_number": 23,
    "legal_moves": 32,
    "is_check": false,
    "game_phase": 0.87
  },
  "latency_ms": 45.2,
  "engine_eval": 52.0,
  "model_version": "v1"
}
```

## Limitations & Future Improvements

### Current Limitations
- Synthetic training data produces a reasonable but not tournament-grade model
- Clock features from Lichess API may be approximate during rapid play
- Engine evaluation requires Stockfish installed locally
- Rate limiting applies when querying Lichess API frequently

### Future Improvements
- Train on millions of real Lichess database games for production accuracy
- Add SHAP/feature importance visualizations to the dashboard
- WebSocket support for true real-time streaming updates
- Neural network (transformer) model on raw board representations
- Opening book integration for early-game probability adjustment
- Backtesting framework to evaluate prediction curves on historical games
- Model versioning with MLflow or similar
- Docker containerization for deployment
