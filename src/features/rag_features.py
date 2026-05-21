"""
RAG feature module.
Builds and queries a FAISS index of historical filing embeddings.
Retrieves k nearest neighbors and derives features used as model inputs.
"""

import logging
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
import yaml
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384  # dimension for all-MiniLM-L6-v2

RAG_FEATURE_NAMES = [
    "rag_mean_label",      # weighted mean label of k neighbors (0=SELL, 1=HOLD, 2=BUY)
    "rag_top1_similarity", # cosine similarity to nearest neighbor
    "rag_buy_ratio",       # fraction of k neighbors labeled BUY
    "rag_sell_ratio",      # fraction of k neighbors labeled SELL
]


def _load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass
class IndexEntry:
    ticker: str
    filing_date: str
    period_of_report: str
    label_int: int           # 0=SELL, 1=HOLD, 2=BUY
    label_str: str


class FaissIndex:
    def __init__(self, embedding_model: str = EMBEDDING_MODEL):
        self._model: Optional[SentenceTransformer] = None
        self._model_name = embedding_model
        self.index: Optional[faiss.IndexFlatIP] = None  # inner product (normalized = cosine)
        self.metadata: list[IndexEntry] = []

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            logger.info("Loading sentence-transformer: %s", self._model_name)
            self._model = SentenceTransformer(self._model_name)
        return self._model

    def embed(self, text: str) -> np.ndarray:
        vec = self.model.encode([text], normalize_embeddings=True)
        return vec.astype(np.float32)

    # ------------------------------------------------------------------
    # Index construction
    # ------------------------------------------------------------------

    def build(
        self,
        entries: list[tuple[str, IndexEntry]],  # (mda_text, metadata)
        batch_size: int = 64,
    ) -> None:
        """Build FAISS index from (text, metadata) pairs."""
        if not entries:
            raise ValueError("No entries to index.")

        texts = [t for t, _ in entries]
        metas = [m for _, m in entries]

        logger.info("Embedding %d documents for FAISS index...", len(texts))
        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        ).astype(np.float32)

        dim = vectors.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(vectors)
        self.metadata = metas
        logger.info("FAISS index built: %d vectors (dim=%d)", self.index.ntotal, dim)

    def add(self, text: str, entry: IndexEntry) -> None:
        """Add a single document to an existing index."""
        vec = self.embed(text)
        if self.index is None:
            self.index = faiss.IndexFlatIP(vec.shape[1])
        self.index.add(vec)
        self.metadata.append(entry)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve(self, query_text: str, k: int = 5) -> list[tuple[IndexEntry, float]]:
        """
        Returns the k most similar historical entries and their cosine similarities.
        """
        if self.index is None or self.index.ntotal == 0:
            logger.warning("FAISS index is empty — returning empty results.")
            return []

        k = min(k, self.index.ntotal)
        query_vec = self.embed(query_text)
        distances, indices = self.index.search(query_vec, k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0:
                continue
            results.append((self.metadata[idx], float(dist)))
        return results

    def build_rag_features(self, query_text: str, k: int = 5) -> dict[str, float]:
        """
        High-level helper: retrieve k neighbors and return feature dict.
        """
        results = self.retrieve(query_text, k=k)
        if not results:
            return {name: 0.0 for name in RAG_FEATURE_NAMES}

        labels = [entry.label_int for entry, _ in results]
        sims = [sim for _, sim in results]

        buy_count = sum(1 for lbl in labels if lbl == 2)
        sell_count = sum(1 for lbl in labels if lbl == 0)

        return {
            "rag_mean_label": float(np.mean(labels)),
            "rag_top1_similarity": sims[0] if sims else 0.0,
            "rag_buy_ratio": buy_count / len(labels),
            "rag_sell_ratio": sell_count / len(labels),
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, index_path: str, metadata_path: str) -> None:
        faiss.write_index(self.index, index_path)
        with open(metadata_path, "wb") as f:
            pickle.dump(self.metadata, f)
        logger.info("FAISS index saved to %s", index_path)

    def load(self, index_path: str, metadata_path: str) -> None:
        self.index = faiss.read_index(index_path)
        with open(metadata_path, "rb") as f:
            self.metadata = pickle.load(f)
        logger.info("FAISS index loaded: %d vectors", self.index.ntotal)


# ------------------------------------------------------------------
# Convenience loader
# ------------------------------------------------------------------

_GLOBAL_INDEX: Optional[FaissIndex] = None


def get_global_index(config_path: str = "config.yaml") -> FaissIndex:
    global _GLOBAL_INDEX
    if _GLOBAL_INDEX is None:
        cfg = _load_config(config_path)
        idx = FaissIndex(embedding_model=cfg["features"]["embedding_model"])
        index_path = cfg["data"]["faiss_index"]
        meta_path = cfg["data"]["faiss_metadata"]
        if Path(index_path).exists() and Path(meta_path).exists():
            idx.load(index_path, meta_path)
        else:
            logger.warning(
                "FAISS index not found at %s. Call build_index_from_labels() first.", index_path
            )
        _GLOBAL_INDEX = idx
    return _GLOBAL_INDEX


def build_index_from_labels(
    labels_path: str = "data/labels/labels.csv",
    processed_dir: str = "data/processed",
    config_path: str = "config.yaml",
) -> FaissIndex:
    """
    Builds the FAISS index from all processed filings in labels.csv.
    Requires that section extraction has been run and results are cached
    as JSON in processed_dir/{ticker}_{filing_date}_sections.json.
    """
    import json
    import pandas as pd

    cfg = _load_config(config_path)
    labels_df = pd.read_csv(labels_path, encoding="utf-8")

    entries: list[tuple[str, IndexEntry]] = []
    for _, row in labels_df.iterrows():
        sections_file = Path(processed_dir) / f"{row['ticker']}_{row['filing_date']}_sections.json"
        if not sections_file.exists():
            continue
        with open(sections_file, encoding="utf-8") as f:
            sections = json.load(f)
        mda_text = sections.get("mda", "")
        if not mda_text.strip():
            continue
        entry = IndexEntry(
            ticker=row["ticker"],
            filing_date=row["filing_date"],
            period_of_report=row.get("period_of_report", ""),
            label_int=int(row["label_int"]),
            label_str=row["label"],
        )
        entries.append((mda_text, entry))

    idx = FaissIndex(embedding_model=cfg["features"]["embedding_model"])
    idx.build(entries)
    idx.save(cfg["data"]["faiss_index"], cfg["data"]["faiss_metadata"])

    global _GLOBAL_INDEX
    _GLOBAL_INDEX = idx
    return idx
