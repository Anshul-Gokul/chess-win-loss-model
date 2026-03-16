"""Train multiclass win/draw/loss prediction models.

Trains logistic regression and XGBoost models, evaluates both,
selects the best, and saves it as a joblib artifact.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.services.feature_engineering import ALL_FEATURE_NAMES
from app.services.predictor import ScaledModelWrapper
from training.evaluate import full_evaluation

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "app" / "models"


def load_dataset(csv_path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Load dataset and separate features from labels."""
    df = pd.read_csv(csv_path)

    # Ensure all expected columns exist
    for col in ALL_FEATURE_NAMES:
        if col not in df.columns:
            df[col] = 0.0

    X = df[ALL_FEATURE_NAMES].fillna(0).astype(np.float32)
    y = df["label"].astype(int).values

    logger.info("Dataset: %d samples, %d features, %d classes", len(X), X.shape[1], len(np.unique(y)))
    return X, y


def train_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    calibrate: bool = True,
) -> tuple:
    """Train a logistic regression baseline."""
    logger.info("Training Logistic Regression...")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    lr = LogisticRegression(
        solver="lbfgs",
        max_iter=1000,
        C=1.0,
        random_state=42,
    )
    lr.fit(X_scaled, y_train)

    if calibrate:
        logger.info("Calibrating with isotonic regression...")
        cal = CalibratedClassifierCV(lr, cv=3, method="isotonic")
        cal.fit(X_scaled, y_train)
        return cal, scaler

    return lr, scaler


def train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    calibrate: bool = True,
) -> tuple:
    """Train an XGBoost model."""
    logger.info("Training XGBoost...")

    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    xgb.fit(X_train, y_train)

    if calibrate:
        logger.info("Calibrating XGBoost with isotonic regression...")
        cal = CalibratedClassifierCV(xgb, cv=3, method="isotonic")
        cal.fit(X_train, y_train)
        return cal, None  # XGBoost doesn't need a scaler

    return xgb, None


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> tuple:
    """Train a Random Forest model."""
    logger.info("Training Random Forest...")

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    return rf, None


def main():
    parser = argparse.ArgumentParser(description="Train chess prediction models")
    parser.add_argument("--data", type=str, default=None, help="Path to training CSV")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test set fraction")
    parser.add_argument("--no-calibrate", action="store_true", help="Skip probability calibration")
    parser.add_argument("--output", type=str, default=None, help="Output model path")

    args = parser.parse_args()

    # Load data
    csv_path = Path(args.data) if args.data else DATA_DIR / "training_data.csv"
    if not csv_path.exists():
        logger.error("Training data not found: %s. Run build_dataset.py first.", csv_path)
        sys.exit(1)

    X, y = load_dataset(csv_path)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y
    )
    logger.info("Train: %d, Test: %d", len(X_train), len(X_test))

    calibrate = not args.no_calibrate
    results = {}

    # Train models
    # 1. Logistic Regression
    lr_model, lr_scaler = train_logistic_regression(X_train.values, y_train, calibrate)
    lr_wrapped = ScaledModelWrapper(lr_model, lr_scaler)
    lr_metrics = full_evaluation(lr_wrapped, X_test.values, y_test, "Logistic Regression")
    results["logistic_regression"] = {"model": lr_wrapped, "metrics": lr_metrics}

    # 2. XGBoost
    xgb_model, _ = train_xgboost(X_train.values, y_train, calibrate)
    xgb_wrapped = ScaledModelWrapper(xgb_model, None)
    xgb_metrics = full_evaluation(xgb_wrapped, X_test.values, y_test, "XGBoost")
    results["xgboost"] = {"model": xgb_wrapped, "metrics": xgb_metrics}

    # 3. Random Forest
    rf_model, _ = train_random_forest(X_train.values, y_train)
    rf_wrapped = ScaledModelWrapper(rf_model, None)
    rf_metrics = full_evaluation(rf_wrapped, X_test.values, y_test, "Random Forest")
    results["random_forest"] = {"model": rf_wrapped, "metrics": rf_metrics}

    # Select best model by log loss
    best_name = min(results, key=lambda k: results[k]["metrics"]["log_loss"])
    best = results[best_name]

    logger.info("=" * 60)
    logger.info("BEST MODEL: %s (log_loss=%.4f, accuracy=%.4f)",
                best_name, best["metrics"]["log_loss"], best["metrics"]["accuracy"])
    logger.info("=" * 60)

    # Save best model
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = Path(args.output) if args.output else MODEL_DIR / "best_model.joblib"

    artifact = {
        "model": best["model"],
        "metadata": {
            "model_type": best_name,
            "feature_names": ALL_FEATURE_NAMES,
            "n_features": len(ALL_FEATURE_NAMES),
            "n_train": len(X_train),
            "n_test": len(X_test),
            "metrics": best["metrics"],
            "version": "v1",
        },
    }
    joblib.dump(artifact, model_path)
    logger.info("Model saved to %s", model_path)

    # Save all metrics
    metrics_path = MODEL_DIR / "training_metrics.json"
    all_metrics = {name: r["metrics"] for name, r in results.items()}
    all_metrics["best_model"] = best_name
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2, default=str)
    logger.info("Metrics saved to %s", metrics_path)

    # Feature importance for tree models
    try:
        base_model = best["model"].model
        if hasattr(base_model, "estimator"):
            base_model = base_model.estimator
        if hasattr(base_model, "feature_importances_"):
            importances = base_model.feature_importances_
            top_k = 20
            indices = np.argsort(importances)[-top_k:][::-1]
            logger.info("Top %d features:", top_k)
            for i in indices:
                logger.info("  %s: %.4f", ALL_FEATURE_NAMES[i], importances[i])
    except Exception:
        pass


if __name__ == "__main__":
    main()
