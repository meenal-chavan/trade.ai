"""
FinBERT text encoder.
Produces a 768-d mean-pooled embedding from the MD&A section.
Embeddings are cached to disk to avoid re-encoding on every run.
"""

import hashlib
import logging
import pickle
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import yaml
from transformers import AutoModel, AutoTokenizer

logger = logging.getLogger(__name__)

FINBERT_MODEL = "ProsusAI/finbert"
EMBEDDING_DIM = 768


def _load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=1)
def _load_finbert(model_name: str = FINBERT_MODEL):
    logger.info("Loading FinBERT encoder: %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
    return tokenizer, model


def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
    sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask


@torch.no_grad()
def encode_text(
    text: str,
    model_name: str = FINBERT_MODEL,
    max_length: int = 512,
) -> np.ndarray:
    """
    Encodes up to max_length tokens of text into a 768-d vector.
    For texts longer than max_length, encode the first and last halves
    and average them (captures beginning + conclusion of MD&A).
    """
    tokenizer, model = _load_finbert(model_name)
    device = next(model.parameters()).device

    tokens = tokenizer.encode(text, add_special_tokens=False)

    if len(tokens) <= max_length - 2:
        input_text = text
    else:
        # First half: leading context (revenue, EPS summary)
        # Last half: guidance / outlook (often at end of MD&A)
        half = (max_length - 2) // 2
        first_ids = tokens[:half]
        last_ids = tokens[-half:]

        first_emb = _encode_token_ids(first_ids, tokenizer, model, device)
        last_emb = _encode_token_ids(last_ids, tokenizer, model, device)
        return ((first_emb + last_emb) / 2.0).astype(np.float32)

    enc = tokenizer(
        input_text,
        return_tensors="pt",
        max_length=max_length,
        truncation=True,
        padding=True,
    ).to(device)
    output = model(**enc)
    emb = _mean_pool(output.last_hidden_state, enc["attention_mask"])
    return emb.squeeze(0).cpu().numpy().astype(np.float32)


def _encode_token_ids(
    token_ids: list[int],
    tokenizer,
    model,
    device: torch.device,
) -> np.ndarray:
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    ids = [cls_id] + token_ids + [sep_id]
    input_ids = torch.tensor([ids], dtype=torch.long).to(device)
    attention_mask = torch.ones_like(input_ids)
    output = model(input_ids=input_ids, attention_mask=attention_mask)
    emb = _mean_pool(output.last_hidden_state, attention_mask)
    return emb.squeeze(0).cpu().numpy()


# ------------------------------------------------------------------
# Disk cache
# ------------------------------------------------------------------

def _cache_key(text: str, model_name: str) -> str:
    return hashlib.md5((model_name + text[:2000]).encode()).hexdigest()


def encode_with_cache(
    text: str,
    cache_path: str = "data/processed/embeddings_cache.pkl",
    model_name: str = FINBERT_MODEL,
) -> np.ndarray:
    """
    Returns the cached embedding for `text` if available, else encodes and caches.
    """
    cache: dict[str, np.ndarray] = {}
    cache_file = Path(cache_path)
    if cache_file.exists():
        with open(cache_file, "rb") as f:
            cache = pickle.load(f)

    key = _cache_key(text, model_name)
    if key in cache:
        return cache[key]

    emb = encode_text(text, model_name=model_name)
    cache[key] = emb
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "wb") as f:
        pickle.dump(cache, f)
    return emb


def batch_encode(
    texts: list[str],
    cache_path: str = "data/processed/embeddings_cache.pkl",
    model_name: str = FINBERT_MODEL,
) -> np.ndarray:
    """
    Encode a list of texts, using cache where available.
    Returns (N, 768) array.
    """
    embeddings = [encode_with_cache(t, cache_path=cache_path, model_name=model_name) for t in texts]
    return np.vstack(embeddings)
