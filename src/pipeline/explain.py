"""
SHAP-based explainability for the XGBoost fusion classifier.
Groups feature contributions by category and returns a ranked summary.
"""

import logging
from typing import Optional

import numpy as np
import shap

from src.features.financial_metrics import FINANCIAL_FEATURE_NAMES
from src.features.rag_features import RAG_FEATURE_NAMES
from src.features.sentiment import SENTIMENT_FEATURE_NAMES
from src.models.classifier import ALL_FEATURE_NAMES, EarningsClassifier, LABEL_MAP

logger = logging.getLogger(__name__)

# Feature group boundaries for grouped SHAP summaries
FEATURE_GROUPS = {
    "financial_metrics": FINANCIAL_FEATURE_NAMES,
    "sentiment": SENTIMENT_FEATURE_NAMES,
    "rag_similarity": RAG_FEATURE_NAMES,
    "text_embedding": [f"emb_{i}" for i in range(768)],
}


def build_shap_explanation(
    classifier: EarningsClassifier,
    X: np.ndarray,
    top_n: int = 10,
) -> dict:
    """
    Computes SHAP values for a single sample (X must be shape (1, D)).
    Returns a structured explanation dict with:
    - top_features: ranked list of top_n individual feature contributions
    - group_contributions: aggregate SHAP by feature group
    - predicted_class: the class SHAP values are reported for (the predicted class)
    """
    if classifier.explainer is None:
        raise RuntimeError("SHAP explainer not initialized. Train or load the model first.")

    shap_vals = classifier.explainer.shap_values(X)

    # shap_vals shape: (n_classes, n_samples, n_features) for XGBoost multiclass
    # or (n_samples, n_features, n_classes) — handle both
    if isinstance(shap_vals, list):
        # list of arrays, one per class
        shap_matrix = np.stack(shap_vals, axis=-1)  # (n_samples, n_features, n_classes)
    else:
        shap_matrix = shap_vals  # already (n_samples, n_features, n_classes)

    # Predicted class index
    proba = classifier.predict_proba(X)[0]
    pred_class = int(np.argmax(proba))

    # Per-feature SHAP for predicted class, first sample
    feature_shap = shap_matrix[0, :, pred_class]  # (n_features,)

    # --- Top-N individual features ---
    sorted_idx = np.argsort(np.abs(feature_shap))[::-1][:top_n]
    top_features = []
    for idx in sorted_idx:
        name = ALL_FEATURE_NAMES[idx] if idx < len(ALL_FEATURE_NAMES) else f"feature_{idx}"
        top_features.append({
            "feature": name,
            "shap_value": round(float(feature_shap[idx]), 6),
            "direction": "positive" if feature_shap[idx] > 0 else "negative",
        })

    # --- Group contributions ---
    group_contribs = {}
    for group_name, group_features in FEATURE_GROUPS.items():
        group_indices = [
            ALL_FEATURE_NAMES.index(f) for f in group_features if f in ALL_FEATURE_NAMES
        ]
        if not group_indices:
            group_contribs[group_name] = 0.0
            continue
        group_shap = feature_shap[group_indices]
        group_contribs[group_name] = round(float(np.sum(group_shap)), 6)

    # --- Human-readable narrative ---
    narrative = _build_narrative(pred_class, top_features, group_contribs, proba)

    return {
        "predicted_class": LABEL_MAP[pred_class],
        "top_features": top_features,
        "group_contributions": group_contribs,
        "narrative": narrative,
    }


def _build_narrative(
    pred_class: int,
    top_features: list[dict],
    group_contribs: dict[str, float],
    proba: np.ndarray,
) -> str:
    label = LABEL_MAP[pred_class]
    confidence = proba[pred_class]

    # Identify dominant contributor group
    dominant_group = max(group_contribs, key=lambda k: abs(group_contribs[k]))
    dominant_contrib = group_contribs[dominant_group]

    # Top 3 individual features as bullet points
    top3 = top_features[:3]
    bullets = "; ".join(
        f"{f['feature']} ({'+' if f['shap_value'] > 0 else ''}{f['shap_value']:.3f})"
        for f in top3
    )

    direction = "supporting" if dominant_contrib > 0 else "against"

    return (
        f"Classified as {label} with {confidence:.1%} confidence. "
        f"Primary driver: {dominant_group.replace('_', ' ')} ({direction} {label}, "
        f"contribution={dominant_contrib:+.3f}). "
        f"Top features: {bullets}."
    )
