"""
Classification metrics: precision, recall, F1, confusion matrix.
"""

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

logger = logging.getLogger(__name__)

LABEL_NAMES = ["SELL", "HOLD", "BUY"]


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    split: str = "test",
) -> dict:
    """
    Computes and logs a comprehensive classification report.
    Returns a dict of key metrics.
    """
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    per_class_precision = precision_score(y_true, y_pred, average=None, zero_division=0, labels=[0, 1, 2])
    per_class_recall = recall_score(y_true, y_pred, average=None, zero_division=0, labels=[0, 1, 2])
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0, labels=[0, 1, 2])

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    logger.info("=== %s metrics ===", split.upper())
    logger.info("Accuracy:     %.4f", acc)
    logger.info("Macro F1:     %.4f", macro_f1)
    logger.info("Weighted F1:  %.4f", weighted_f1)
    logger.info("\n%s", classification_report(y_true, y_pred, target_names=LABEL_NAMES, zero_division=0))
    logger.info("Confusion matrix:\n%s", pd.DataFrame(cm, index=LABEL_NAMES, columns=LABEL_NAMES))

    return {
        "split": split,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": {
            LABEL_NAMES[i]: {
                "precision": float(per_class_precision[i]),
                "recall": float(per_class_recall[i]),
                "f1": float(per_class_f1[i]),
            }
            for i in range(3)
        },
        "confusion_matrix": cm.tolist(),
    }


def label_distribution(y: np.ndarray) -> dict:
    total = len(y)
    counts = {LABEL_NAMES[i]: int(np.sum(y == i)) for i in range(3)}
    return {k: {"count": v, "pct": round(v / total * 100, 1)} for k, v in counts.items()}
