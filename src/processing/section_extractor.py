"""
Extracts named sections from raw SEC filing text.
Uses regex heading patterns to locate MD&A, Results of Operations,
Risk Factors, guidance language, and CEO/CFO remarks.
"""

import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Section boundary patterns (SEC filing headings, case-insensitive)
# ---------------------------------------------------------------------------

SECTION_PATTERNS: dict[str, list[str]] = {
    "mda": [
        r"management['’s]*\s+discussion\s+and\s+analysis",
        r"md\s*&\s*a",
        r"management['’s]*\s+discussion",
    ],
    "results_of_operations": [
        r"results\s+of\s+operations",
        r"operating\s+results",
    ],
    "risk_factors": [
        r"risk\s+factors",
        r"risks\s+and\s+uncertainties",
    ],
    "guidance": [
        r"outlook",
        r"financial\s+guidance",
        r"forward[- ]looking",
        r"future\s+expectations",
        r"fiscal\s+(?:year|quarter)\s+(?:\d{4}\s+)?(?:outlook|guidance)",
    ],
    "ceo_remarks": [
        r"ceo\s+(?:remarks|comments|statement)",
        r"president(?:'s)?\s+(?:message|letter|remarks)",
        r"(?:letter|message)\s+(?:to|from)\s+shareholders",
        r"executive\s+overview",
    ],
    "financial_highlights": [
        r"financial\s+highlights",
        r"key\s+(?:financial\s+)?metrics",
        r"quarterly\s+(?:financial\s+)?highlights",
    ],
}

# Patterns that commonly start the NEXT section (used to bound extraction)
NEXT_SECTION_MARKERS = [
    r"\bitem\s+\d+[a-z]?\b",
    r"\bpart\s+[ivx]+\b",
    r"\bquantitative\s+and\s+qualitative\b",
    r"\bliquidity\s+and\s+capital\b",
    r"\bcritical\s+accounting\b",
    r"\bcontrols\s+and\s+procedures\b",
    r"\blegal\s+proceedings\b",
]

# Forward-looking language indicators
FORWARD_LOOKING_PATTERNS = [
    r"\bexpect\b",
    r"\banticipat\b",
    r"\bforecast\b",
    r"\bguidance\b",
    r"\boutlook\b",
    r"\bproject\b",
    r"\bbeliev\b",
    r"\bestimate\b",
    r"\bwill\s+(?:be|grow|increase|decrease|reach)\b",
    r"\bintend\b",
    r"\bplan\s+to\b",
]

# Uncertainty / hedging language
UNCERTAINTY_PATTERNS = [
    r"\bcould\b",
    r"\bmight\b",
    r"\bmay\b",
    r"\buncertain\b",
    r"\brisk\b",
    r"\bchallenging?\b",
    r"\bvolatil\b",
    r"\bheadwind\b",
    r"\bpressure\b",
]


MIN_SECTION_CHARS = 150  # shorter than this → likely a TOC entry, skip it


def extract_sections(text: str) -> dict[str, str]:
    """
    Given the full text of a filing, returns a dict mapping section name
    to the extracted text for that section.
    Sections not found are returned as empty strings.
    """
    sections: dict[str, str] = {name: "" for name in SECTION_PATTERNS}
    text_lower = text.lower()

    for section_name, patterns in SECTION_PATTERNS.items():
        for pattern in patterns:
            for match in re.finditer(pattern, text_lower):
                start = match.start()
                end = _find_section_end(text_lower, start + len(match.group()))
                content = text[start:end].strip()
                if len(content) >= MIN_SECTION_CHARS:
                    sections[section_name] = content
                    break  # first substantive match wins
            if sections[section_name]:
                break  # pattern found content; skip remaining patterns

    if not sections.get("mda") and not sections.get("results_of_operations"):
        logger.warning(
            "extract_sections: no mda or results_of_operations found — "
            "filing may not be an earnings release"
        )
    return sections


def _find_section_end(text_lower: str, from_pos: int, max_chars: int = 50000) -> int:
    """
    Searches for the next section header after from_pos to bound the extraction.
    Markers must appear at the start of a line to avoid cutting off mid-sentence
    references (e.g. "our liquidity and capital resources").
    Returns the position of the next header, or from_pos + max_chars if not found.
    """
    search_end = min(from_pos + max_chars, len(text_lower))
    best_end = search_end
    window = text_lower[from_pos:search_end]

    for marker in NEXT_SECTION_MARKERS:
        m = re.search(r"(?:^|\n)\s*" + marker, window, re.MULTILINE)
        if m:
            candidate = from_pos + m.start()
            if candidate < best_end:
                best_end = candidate

    return best_end


def compute_text_signals(text: str) -> dict[str, float]:
    """
    Computes simple lexical signals from text:
    - forward_looking_ratio: fraction of sentences with forward-looking language
    - uncertainty_count: raw count of uncertainty terms
    """
    if not text:
        return {"forward_looking_ratio": 0.0, "uncertainty_count": 0}

    sentences = re.split(r"[.!?]+", text)
    sentences = [s.strip() for s in sentences if s.strip()]
    if not sentences:
        return {"forward_looking_ratio": 0.0, "uncertainty_count": 0}

    fl_pattern = re.compile("|".join(FORWARD_LOOKING_PATTERNS), re.IGNORECASE)
    unc_pattern = re.compile("|".join(UNCERTAINTY_PATTERNS), re.IGNORECASE)

    fl_count = sum(1 for s in sentences if fl_pattern.search(s))
    unc_count = len(unc_pattern.findall(text))

    return {
        "forward_looking_ratio": fl_count / len(sentences),
        "uncertainty_ratio": unc_count / len(sentences),
    }


def extract_guidance_flag(sections: dict[str, str]) -> int:
    """
    Heuristic: +1 if guidance raised, -1 if lowered/withdrawn, 0 if maintained.
    Scans guidance and MD&A sections for raise/lower/withdraw keywords.
    """
    text = (sections.get("guidance", "") + " " + sections.get("mda", "")).lower()

    raised = re.search(
        r"\b(rais|increas|upward|higher|better|above|exceed|strong|outperform|above)\w*\s+"
        r"(?:guidance|outlook|forecast|estimate|expect)",
        text,
    )
    lowered = re.search(
        r"\b(lower|decreas|reduc|downward|below|miss|withdraw|pull|revise\s+down)\w*\s+"
        r"(?:guidance|outlook|forecast|estimate|expect)",
        text,
    )

    if raised and not lowered:
        return 1
    if lowered and not raised:
        return -1
    return 0
