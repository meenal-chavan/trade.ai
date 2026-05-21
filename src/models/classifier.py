"""
XGBoost fusion classifier.
Combines FinBERT text embeddings, financial metrics, sentiment scores,
and RAG features into a single feature vector for 3-class prediction.
"""

import logging
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import shap
import xgboost as xgb
import yaml

from src.features.financial_metrics import FINANCIAL_FEATURE_NAMES
from src.features.rag_features import RAG_FEATURE_NAMES
from src.features.sentiment import SENTIMENT_FEATURE_NAMES
from src.models.encoder import EMBEDDING_DIM

logger = logging.getLogger(__name__)

LABEL_NAMES = ["SELL", "HOLD", "BUY"]  # indices 0, 1, 2

# Feature vector layout (in order):
# [financial_metrics (9)] + [sentiment (15)] + [rag (4)] + [text_embedding (768)]
STRUCTURED_FEATURE_NAMES = FINANCIAL_FEATURE_NAMES + SENTIMENT_FEATURE_NAMES + RAG_FEATURE_NAMES
ALL_FEATURE_NAMES = STRUCTURED_FEATURE_NAMES + [f"emb_{i}" for i in range(EMBEDDING_DIM)]


def _load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_feature_vector(
    financial_features: dict[str, float],
    sentiment_features: dict[str, float],
    rag_features: dict[str, float],
    text_embedding: np.ndarray,
) -> np.ndarray:
    """
    Concatenates all feature dicts + embedding into a single 1-D numpy array.
    NaN values in structured features are replaced with 0.0.
    """
    fin_vec = np.array(
        [financial_features.get(k, 0.0) for k in FINANCIAL_FEATURE_NAMES], dtype=np.float32
    )
    sent_vec = np.array(
        [sentiment_features.get(k, 0.0) for k in SENTIMENT_FEATURE_NAMES], dtype=np.float32
    )
    rag_vec = np.array(
        [rag_features.get(k, 0.0) for k in RAG_FEATURE_NAMES], dtype=np.float32
    )
    # Replace NaN with 0 in structured features
    fin_vec = np.nan_to_num(fin_vec, nan=0.0)
    sent_vec = np.nan_to_num(sent_vec, nan=0.0)
    rag_vec = np.nan_to_num(rag_vec, nan=0.0)

    return np.concatenate([fin_vec, sent_vec, rag_vec, text_embedding.flatten()])


class EarningsClassifier:
    def __init__(self, config_path: str = "config.yaml"):
        cfg = _load_config(config_path)
        self.xgb_params = cfg["models"]["xgb_params"]
        self.model_path = cfg["models"]["model_path"]
        self.explainer_path = cfg["models"]["explainer_path"]
        self.model: Optional[xgb.XGBClassifier] = None
        self.explainer: Optional[shap.TreeExplainer] = None

    def _make_model(self, class_weights: Optional[dict] = None) -> xgb.XGBClassifier:
        params = dict(self.xgb_params)
        params["num_class"] = 3
        params["objective"] = "multi:softprob"
        return xgb.XGBClassifier(**params)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> None:
        from sklearn.utils.class_weight import compute_sample_weight

        sample_weights = compute_sample_weight("balanced", y_train)
        self.model = self._make_model()

        eval_set = [(X_val, y_val)] if X_val is not None and y_val is not None else None
        fit_params = {
            "sample_weight": sample_weights,
            "verbose": 50,
        }
        if eval_set:
            fit_params["eval_set"] = eval_set

        self.model.fit(X_train, y_train, **fit_params)
        self.explainer = shap.TreeExplainer(self.model)
        logger.info("Model trained on %d samples.", len(y_train))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def shap_values(self, X: np.ndarray) -> np.ndarray:
        """Returns SHAP values array of shape (n_samples, n_features, n_classes)."""
        return self.explainer.shap_values(X)

    def save(self) -> None:
        Path(self.model_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, self.model_path)
        joblib.dump(self.explainer, self.explainer_path)
        logger.info("Model saved to %s", self.model_path)

    def load(self) -> None:
        self.model = joblib.load(self.model_path)
        self.explainer = joblib.load(self.explainer_path)
        logger.info("Model loaded from %s", self.model_path)

    @classmethod
    def from_saved(cls, config_path: str = "config.yaml") -> "EarningsClassifier":
        inst = cls(config_path)
        inst.load()
        return inst
