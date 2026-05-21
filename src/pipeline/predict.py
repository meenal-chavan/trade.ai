"""
End-to-end inference pipeline.
Takes a new SEC filing (local path or URL) + ticker and returns
a Buy/Sell/Hold signal with confidence scores and SHAP explanation.
"""

import json
import logging
import tempfile
from pathlib import Path
from typing import Optional, Union

import numpy as np
import requests
import yaml

from src.features.financial_metrics import build_financial_features
from src.features.rag_features import get_global_index
from src.features.sentiment import build_sentiment_features
from src.models.classifier import EarningsClassifier, build_feature_vector
from src.models.encoder import encode_with_cache
from src.pipeline.explain import build_shap_explanation
from src.processing.pdf_parser import parse_filing_from_config, get_full_text
from src.processing.section_extractor import extract_sections
from src.processing.text_cleaner import clean_text

logger = logging.getLogger(__name__)

LABEL_MAP = {0: "SELL", 1: "HOLD", 2: "BUY"}


def _load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _download_url(url: str) -> str:
    """Downloads a remote filing to a temp file and returns the path."""
    resp = requests.get(url, timeout=60, headers={"User-Agent": "EarningsClassifier research"})
    resp.raise_for_status()
    suffix = ".html" if "text/html" in resp.headers.get("Content-Type", "") else ".pdf"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(resp.content)
    tmp.flush()
    return tmp.name


class PredictionPipeline:
    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        self.cfg = _load_config(config_path)
        self._classifier: Optional[EarningsClassifier] = None

    @property
    def classifier(self) -> EarningsClassifier:
        if self._classifier is None:
            self._classifier = EarningsClassifier.from_saved(self.config_path)
        return self._classifier

    def predict_from_file(
        self,
        file_path: str,
        ticker: str,
        filing_date: str,
    ) -> dict:
        """
        Full pipeline: parse → extract → feature build → predict → explain.

        Args:
            file_path: local path to the filing PDF or HTML
            ticker: stock ticker (e.g., "NVDA")
            filing_date: YYYY-MM-DD string of the filing date

        Returns:
            dict with keys: signal, confidence, probabilities, shap_explanation, sections_used
        """
        # 1. Parse document into text
        chunks = parse_filing_from_config(
            file_path,
            metadata={"ticker": ticker, "filing_date": filing_date},
            config_path=self.config_path,
        )
        raw_text = clean_text(get_full_text(chunks))

        # 2. Extract sections
        sections = extract_sections(raw_text)
        sections_used = {k: bool(v.strip()) for k, v in sections.items()}
        logger.info("Sections extracted: %s", sections_used)

        # 3. Build features
        fin_feats = build_financial_features(sections, ticker=ticker, filing_date=filing_date)
        sent_feats = build_sentiment_features(sections)

        faiss_idx = get_global_index(self.config_path)
        rag_feats = faiss_idx.build_rag_features(
            sections.get("mda", raw_text[:3000]),
            k=self.cfg["features"]["rag_k"],
        )

        embedding = encode_with_cache(
            sections.get("mda", raw_text[:3000]),
            cache_path=self.cfg["data"]["embedding_cache"],
        )

        # 4. Fuse features
        feature_vector = build_feature_vector(fin_feats, sent_feats, rag_feats, embedding)
        X = feature_vector.reshape(1, -1)

        # 5. Predict
        proba = self.classifier.predict_proba(X)[0]
        pred_idx = int(np.argmax(proba))
        signal = LABEL_MAP[pred_idx]
        confidence = float(proba[pred_idx])

        # 6. Explain
        shap_explanation = build_shap_explanation(
            self.classifier,
            X,
            top_n=self.cfg["monitoring"]["top_shap_features"],
        )

        return {
            "signal": signal,
            "confidence": round(confidence, 4),
            "probabilities": {
                "BUY": round(float(proba[2]), 4),
                "HOLD": round(float(proba[1]), 4),
                "SELL": round(float(proba[0]), 4),
            },
            "shap_explanation": shap_explanation,
            "sections_used": sections_used,
            "ticker": ticker,
            "filing_date": filing_date,
        }

    def predict_from_url(
        self,
        url: str,
        ticker: str,
        filing_date: str,
    ) -> dict:
        local_path = _download_url(url)
        try:
            return self.predict_from_file(local_path, ticker, filing_date)
        finally:
            Path(local_path).unlink(missing_ok=True)

    def predict_from_text(
        self,
        text: str,
        ticker: str,
        filing_date: str,
    ) -> dict:
        """Accepts raw pre-extracted text (e.g., already parsed by caller)."""
        sections = extract_sections(clean_text(text))

        fin_feats = build_financial_features(sections, ticker=ticker, filing_date=filing_date)
        sent_feats = build_sentiment_features(sections)
        faiss_idx = get_global_index(self.config_path)
        rag_feats = faiss_idx.build_rag_features(
            sections.get("mda", text[:3000]),
            k=self.cfg["features"]["rag_k"],
        )
        embedding = encode_with_cache(sections.get("mda", text[:3000]))

        feature_vector = build_feature_vector(fin_feats, sent_feats, rag_feats, embedding)
        X = feature_vector.reshape(1, -1)

        proba = self.classifier.predict_proba(X)[0]
        pred_idx = int(np.argmax(proba))
        signal = LABEL_MAP[pred_idx]

        shap_explanation = build_shap_explanation(
            self.classifier, X,
            top_n=self.cfg["monitoring"]["top_shap_features"],
        )

        return {
            "signal": signal,
            "confidence": round(float(proba[pred_idx]), 4),
            "probabilities": {
                "BUY": round(float(proba[2]), 4),
                "HOLD": round(float(proba[1]), 4),
                "SELL": round(float(proba[0]), 4),
            },
            "shap_explanation": shap_explanation,
            "ticker": ticker,
            "filing_date": filing_date,
        }
