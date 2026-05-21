"""
Boilerplate removal and text normalization for SEC filings.
"""

import re
import unicodedata


BOILERPLATE_PATTERNS = [
    # Safe harbor / forward-looking disclaimer blocks
    r"this (?:press release|report|document) contains? forward[- ]looking statements?.{0,500}?actual results may differ",
    # Table of contents lines
    r"^\s*(?:table of contents|index)\s*$",
    # Page number artifacts
    r"^\s*-?\s*\d+\s*-?\s*$",
    # EDGAR filing header junk
    r"<SEQUENCE>\d+",
    r"<FILENAME>[^\n]+",
    r"<DESCRIPTION>[^\n]+",
    r"<TYPE>[^\n]+",
    # Repeated dashes/equals used as visual dividers
    r"-{5,}",
    r"={5,}",
    r"_{5,}",
]

_COMPILED = [re.compile(p, re.IGNORECASE | re.MULTILINE | re.DOTALL) for p in BOILERPLATE_PATTERNS]


def clean_text(text: str) -> str:
    # Normalize unicode (convert curly quotes, em-dashes, etc.)
    text = unicodedata.normalize("NFKC", text)

    # Strip HTML tags that slip through
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove boilerplate patterns
    for pattern in _COMPILED:
        text = pattern.sub(" ", text)

    # Collapse excessive whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)

    return text.strip()


def deduplicate_chunks(chunks: list[str], min_unique_ratio: float = 0.3) -> list[str]:
    """Remove near-duplicate chunks by checking word-level Jaccard similarity."""
    seen_sets: list[set] = []
    unique: list[str] = []
    for chunk in chunks:
        words = set(chunk.lower().split())
        if not words:
            continue
        is_dup = any(
            len(words & s) / len(words | s) > (1 - min_unique_ratio)
            for s in seen_sets
        )
        if not is_dup:
            unique.append(chunk)
            seen_sets.append(words)
    return unique
