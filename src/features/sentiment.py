"""
FinBERT-based sentiment analysis per filing section.
ProsusAI/finbert classifies text as positive/negative/neutral.
Runs in batches over chunks to handle long sections.
"""

import logging
from functools import lru_cache
from typing import Optional

import numpy as np
import torch
import yaml
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

logger = logging.getLogger(__name__)

FINBERT_MODEL = "ProsusAI/finbert"
LABELS = ["positive", "negative", "neutral"]

# Sections to score; each produces 3 features (pos, neg, neu)
SENTIMENT_SECTIONS = ["mda", "results_of_operations", "guidance", "risk_factors", "ceo_remarks"]

SENTIMENT_FEATURE_NAMES = [
    f"{section}_{label}"
    for section in SENTIMENT_SECTIONS
    for label in LABELS
]


@lru_cache(maxsize=1)
def _load_pipeline(model_name: str = FINBERT_MODEL, device: int = -1):
    """Load FinBERT sentiment pipeline (cached, loaded once per process)."""
    logger.info("Loading FinBERT model: %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    device_arg = 0 if torch.cuda.is_available() else -1
    return pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        device=device_arg,
        top_k=None,          # return all labels with scores
        truncation=True,
        max_length=512,
    )


def _chunk_text(text: str, max_chars: int = 1800) -> list[str]:
    """Split text into chunks that fit within the tokenizer's limit."""
    words = text.split()
    chunks, current = [], []
    current_len = 0
    for word in words:
        current_len += len(word) + 1
        if current_len > max_chars and current:
            chunks.append(" ".join(current))
            current, current_len = [word], len(word) + 1
        else:
            current.append(word)
    if current:
        chunks.append(" ".join(current))
    return chunks or [""]


def score_text(text: str, pipe=None) -> dict[str, float]:
    """
    Returns averaged pos/neg/neutral scores for a (potentially long) text.
    """
    if pipe is None:
        pipe = _load_pipeline()

    text = text.strip()
    if not text:
        return {"positive": 0.0, "negative": 0.0, "neutral": 1.0}

    chunks = _chunk_text(text)
    results = pipe(chunks, batch_size=8)

    # results is a list of lists: [[{label, score}, ...], ...]
    scores_agg = {"positive": [], "negative": [], "neutral": []}
    for chunk_result in results:
        for item in chunk_result:
            label = item["label"].lower()
            if label in scores_agg:
                scores_agg[label].append(item["score"])

    return {
        label: float(np.mean(vals)) if vals else 0.0
        for label, vals in scores_agg.items()
    }


def build_sentiment_features(
    sections: dict[str, str],
    model_name: str = FINBERT_MODEL,
) -> dict[str, float]:
    """
    Scores each relevant section with FinBERT.
    Returns a flat dict of {section_label: score} for all sections × sentiments.
    """
    pipe = _load_pipeline(model_name)
    features: dict[str, float] = {}

    for section in SENTIMENT_SECTIONS:
        text = sections.get(section, "")
        scores = score_text(text, pipe)
        for label in LABELS:
            features[f"{section}_{label}"] = scores.get(label, 0.0)

    return features


def sentiment_summary(features: dict[str, float]) -> dict[str, float]:
    """
    Aggregates per-section sentiment into overall positive/negative/neutral averages.
    Useful for quick inspection.
    """
    pos_vals = [v for k, v in features.items() if k.endswith("_positive")]
    neg_vals = [v for k, v in features.items() if k.endswith("_negative")]
    neu_vals = [v for k, v in features.items() if k.endswith("_neutral")]

    return {
        "overall_positive": float(np.mean(pos_vals)) if pos_vals else 0.0,
        "overall_negative": float(np.mean(neg_vals)) if neg_vals else 0.0,
        "overall_neutral": float(np.mean(neu_vals)) if neu_vals else 0.0,
        "net_sentiment": (
            (float(np.mean(pos_vals)) if pos_vals else 0.0)
            - (float(np.mean(neg_vals)) if neg_vals else 0.0)
        ),
    }
