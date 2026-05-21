"""
Training pipeline.
Loads processed features from labels.csv + cached sections/embeddings,
builds the full feature matrix, performs time-based train/val/test split,
runs Optuna hyperparameter tuning, and saves the best model.
"""

import json
import logging
import pickle
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import yaml
from sklearn.metrics import f1_score

from src.features.financial_metrics import build_financial_features
from src.features.rag_features import FaissIndex, IndexEntry, get_global_index
from src.features.sentiment import build_sentiment_features
from src.models.classifier import EarningsClassifier, build_feature_vector
from src.models.encoder import batch_encode, encode_with_cache
from src.processing.section_extractor import extract_sections
from src.processing.text_cleaner import clean_text

logger = logging.getLogger(__name__)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Feature matrix builder
# ---------------------------------------------------------------------------

def build_dataset(
    labels_path: str = "data/labels/labels.csv",
    processed_dir: str = "data/processed",
    config_path: str = "config.yaml",
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Returns (X, y, filing_dates) where X is (N, D) feature matrix and y is (N,) label array.
    Sections JSON must exist at processed_dir/{ticker}_{filing_date}_sections.json.
    """
    cfg = _load_config(config_path)
    labels_df = pd.read_csv(labels_path, parse_dates=["filing_date"])
    labels_df = labels_df.sort_values("filing_date").reset_index(drop=True)

    faiss_idx = get_global_index(config_path)
    cache_path = cfg["data"]["embedding_cache"]

    X_rows, y_rows, dates = [], [], []
    skipped = 0

    for _, row in labels_df.iterrows():
        sections_file = (
            Path(processed_dir) / f"{row['ticker']}_{row['filing_date'].strftime('%Y-%m-%d')}_sections.json"
        )
        if not sections_file.exists():
            skipped += 1
            continue

        with open(sections_file, encoding="utf-8") as f:
            sections = json.load(f)

        mda_text = sections.get("mda", "")
        if not mda_text.strip():
            skipped += 1
            continue

        # --- Feature groups ---
        fin_feats = build_financial_features(
            sections,
            ticker=row["ticker"],
            filing_date=row["filing_date"].strftime("%Y-%m-%d"),
        )
        sent_feats = build_sentiment_features(sections)
        rag_feats = faiss_idx.build_rag_features(mda_text, k=cfg["features"]["rag_k"])
        embedding = encode_with_cache(mda_text, cache_path=cache_path)

        vec = build_feature_vector(fin_feats, sent_feats, rag_feats, embedding)
        X_rows.append(vec)
        y_rows.append(int(row["label_int"]))
        dates.append(row["filing_date"].strftime("%Y-%m-%d"))

    logger.info("Built dataset: %d samples (%d skipped due to missing sections)", len(X_rows), skipped)
    return np.vstack(X_rows), np.array(y_rows), dates


# ---------------------------------------------------------------------------
# Train / val / test split (time-based)
# ---------------------------------------------------------------------------

def time_split(
    X: np.ndarray,
    y: np.ndarray,
    dates: list[str],
    train_cutoff: str,
    val_cutoff: str,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    dates_arr = np.array(dates)
    train_mask = dates_arr < train_cutoff
    val_mask = (dates_arr >= train_cutoff) & (dates_arr < val_cutoff)
    test_mask = dates_arr >= val_cutoff

    return {
        "train": (X[train_mask], y[train_mask]),
        "val": (X[val_mask], y[val_mask]),
        "test": (X[test_mask], y[test_mask]),
    }


# ---------------------------------------------------------------------------
# Optuna tuning
# ---------------------------------------------------------------------------

def _objective(trial, X_train, y_train, X_val, y_val):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 800),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "objective": "multi:softprob",
        "num_class": 3,
        "eval_metric": "mlogloss",
        "use_label_encoder": False,
        "random_state": 42,
    }
    import xgboost as xgb
    from sklearn.utils.class_weight import compute_sample_weight

    sw = compute_sample_weight("balanced", y_train)
    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train, sample_weight=sw, verbose=False)
    preds = model.predict(X_val)
    return f1_score(y_val, preds, average="macro")


def tune_hyperparams(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_trials: int = 50,
) -> dict:
    study = optuna.create_study(direction="maximize")
    study.optimize(
        lambda trial: _objective(trial, X_train, y_train, X_val, y_val),
        n_trials=n_trials,
        show_progress_bar=True,
    )
    logger.info("Best trial: macro F1=%.4f params=%s", study.best_value, study.best_params)
    return study.best_params


# ---------------------------------------------------------------------------
# Main training entry point
# ---------------------------------------------------------------------------

def train(config_path: str = "config.yaml") -> EarningsClassifier:
    cfg = _load_config(config_path)
    train_cfg = cfg["training"]
    model_cfg = cfg["models"]

    logger.info("Building feature dataset...")
    X, y, dates = build_dataset(
        labels_path=cfg["data"]["labels_file"],
        processed_dir=cfg["data"]["processed_dir"],
        config_path=config_path,
    )

    splits = time_split(X, y, dates, train_cfg["train_cutoff"], train_cfg["val_cutoff"])
    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    X_test, y_test = splits["test"]

    logger.info("Split sizes — train: %d, val: %d, test: %d", len(y_train), len(y_val), len(y_test))

    logger.info("Running Optuna hyperparameter search (%d trials)...", model_cfg["optuna_trials"])
    best_params = tune_hyperparams(X_train, y_train, X_val, y_val, n_trials=model_cfg["optuna_trials"])

    # Update config with best params and retrain on train+val
    cfg["models"]["xgb_params"].update(best_params)
    clf = EarningsClassifier(config_path)
    X_trainval = np.concatenate([X_train, X_val])
    y_trainval = np.concatenate([y_train, y_val])
    clf.fit(X_trainval, y_trainval)
    clf.save()

    # Test evaluation
    from src.monitoring.metrics import evaluate_predictions
    preds = clf.predict(X_test)
    evaluate_predictions(y_test, preds, split="test")

    return clf


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    train()
