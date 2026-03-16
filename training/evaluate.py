"""Model evaluation utilities.

Computes multiclass metrics for win/draw/loss prediction models:
log loss, accuracy, Brier score, confusion matrix, calibration quality.
"""

import logging
from typing import Any, Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    log_loss,
)

logger = logging.getLogger(__name__)

CLASS_NAMES = ["White win", "Draw", "Black win"]


def full_evaluation(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str = "Model",
) -> Dict[str, Any]:
    """Run full evaluation suite on a model.

    Args:
        model: Trained model with predict_proba method.
        X_test: Test feature matrix.
        y_test: True labels (0, 1, 2).
        model_name: Name for logging.

    Returns:
        Dictionary of evaluation metrics.
    """
    logger.info("Evaluating %s on %d test samples...", model_name, len(y_test))

    # Predictions
    y_proba = model.predict_proba(X_test)
    y_pred = np.argmax(y_proba, axis=1)

    # Log loss
    ll = log_loss(y_test, y_proba, labels=[0, 1, 2])

    # Accuracy
    acc = accuracy_score(y_test, y_pred)

    # Per-class Brier scores
    brier_scores = {}
    for i, name in enumerate(CLASS_NAMES):
        binary_true = (y_test == i).astype(int)
        brier_scores[name] = brier_score_loss(binary_true, y_proba[:, i])
    avg_brier = np.mean(list(brier_scores.values()))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])

    # Classification report
    report = classification_report(
        y_test, y_pred, labels=[0, 1, 2], target_names=CLASS_NAMES, output_dict=True
    )

    # Calibration quality: mean absolute difference between predicted prob and observed frequency
    cal_quality = _calibration_quality(y_test, y_proba)

    # Log results
    logger.info("--- %s Results ---", model_name)
    logger.info("  Log Loss:       %.4f", ll)
    logger.info("  Accuracy:       %.4f", acc)
    logger.info("  Avg Brier:      %.4f", avg_brier)
    logger.info("  Calibration:    %.4f (lower is better)", cal_quality)
    logger.info("  Confusion Matrix:")
    for i, name in enumerate(CLASS_NAMES):
        logger.info("    %s: %s", name, cm[i])

    print(classification_report(y_test, y_pred, labels=[0, 1, 2], target_names=CLASS_NAMES))

    return {
        "log_loss": float(ll),
        "accuracy": float(acc),
        "brier_scores": {k: float(v) for k, v in brier_scores.items()},
        "avg_brier": float(avg_brier),
        "calibration_quality": float(cal_quality),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


def _calibration_quality(y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10) -> float:
    """Compute calibration quality across all classes.

    Uses binned reliability: for each probability bin, compare mean predicted
    probability to observed frequency.
    """
    total_error = 0.0
    n_comparisons = 0

    for class_idx in range(y_proba.shape[1]):
        probs = y_proba[:, class_idx]
        true_binary = (y_true == class_idx).astype(float)

        bin_edges = np.linspace(0, 1, n_bins + 1)
        for b in range(n_bins):
            mask = (probs >= bin_edges[b]) & (probs < bin_edges[b + 1])
            if mask.sum() < 5:
                continue
            mean_pred = probs[mask].mean()
            mean_true = true_binary[mask].mean()
            total_error += abs(mean_pred - mean_true)
            n_comparisons += 1

    return total_error / max(n_comparisons, 1)
