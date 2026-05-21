"""
Structured financial feature extraction.
Parses numerical tables from SEC filing text and combines with
analyst estimates from yfinance to compute surprise metrics.
"""

import logging
import re
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

from src.processing.section_extractor import extract_guidance_flag

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Number extraction helpers
# ---------------------------------------------------------------------------

_NUM_PATTERN = re.compile(
    r"""
    (?P<neg>[\(\-])?           # optional negative / open-paren
    \$?\s*                     # optional dollar sign
    (?P<val>[\d,]+(?:\.\d+)?)  # numeric value with optional commas/decimals
    \s*(?P<unit>[BbMmKk])?     # optional scale: B, M, K
    [\)]?                      # optional closing paren
    """,
    re.VERBOSE,
)

_UNIT_SCALE = {"b": 1e9, "m": 1e6, "k": 1e3, "B": 1e9, "M": 1e6, "K": 1e3}


def _parse_number(text: str) -> Optional[float]:
    """Extract and scale the first financial number found in text."""
    m = _NUM_PATTERN.search(text)
    if not m:
        return None
    val_str = m.group("val").replace(",", "")
    try:
        val = float(val_str)
    except ValueError:
        return None
    unit = m.group("unit") or ""
    val *= _UNIT_SCALE.get(unit, 1.0)
    if m.group("neg"):
        val = -val
    return val


def _extract_metric_near_keyword(text: str, keyword: str, window: int = 200) -> Optional[float]:
    """Search for `keyword` in text, then parse the first number within `window` chars after it."""
    idx = text.lower().find(keyword.lower())
    if idx == -1:
        return None
    snippet = text[idx: idx + window]
    return _parse_number(snippet)


# ---------------------------------------------------------------------------
# EPS / Revenue surprise via yfinance
# ---------------------------------------------------------------------------

def get_analyst_estimates(ticker: str) -> pd.DataFrame:
    """
    Returns a DataFrame with columns: [period, eps_estimate, revenue_estimate].
    Uses yfinance earnings calendar / analyst info.
    """
    try:
        t = yf.Ticker(ticker)
        # earnings_dates gives upcoming/past earnings with EPS estimates
        cal = t.earnings_dates
        if cal is None or cal.empty:
            return pd.DataFrame()
        cal = cal.reset_index()
        cal.columns = [c.lower().replace(" ", "_") for c in cal.columns]
        return cal
    except Exception as e:
        logger.warning("Could not fetch analyst estimates for %s: %s", ticker, e)
        return pd.DataFrame()


def compute_eps_surprise(
    actual_eps: Optional[float],
    estimate_eps: Optional[float],
) -> Optional[float]:
    if actual_eps is None or estimate_eps is None or estimate_eps == 0:
        return None
    return (actual_eps - estimate_eps) / abs(estimate_eps)


def compute_revenue_surprise(
    actual_rev: Optional[float],
    estimate_rev: Optional[float],
) -> Optional[float]:
    if actual_rev is None or estimate_rev is None or estimate_rev == 0:
        return None
    return (actual_rev - estimate_rev) / abs(estimate_rev)


# ---------------------------------------------------------------------------
# Metric extraction from filing text
# ---------------------------------------------------------------------------

def extract_metrics_from_text(sections: dict[str, str]) -> dict[str, Optional[float]]:
    """
    Parses MD&A and Results of Operations sections for key financial numbers.
    Returns a dict of raw financial metrics (may contain None for missing values).
    """
    text = (
        sections.get("results_of_operations", "")
        + "\n"
        + sections.get("mda", "")
        + "\n"
        + sections.get("financial_highlights", "")
    )

    metrics: dict[str, Optional[float]] = {
        "revenue": _extract_metric_near_keyword(text, "revenue"),
        "gross_profit": _extract_metric_near_keyword(text, "gross profit"),
        "operating_income": _extract_metric_near_keyword(text, "operating income"),
        "net_income": _extract_metric_near_keyword(text, "net income"),
        "eps_diluted": _extract_metric_near_keyword(text, "diluted earnings per share")
            or _extract_metric_near_keyword(text, "diluted eps")
            or _extract_metric_near_keyword(text, "earnings per diluted share"),
    }
    return metrics


def compute_yoy_growth(current: Optional[float], prior: Optional[float]) -> Optional[float]:
    if current is None or prior is None or prior == 0:
        return None
    return (current - prior) / abs(prior)


def compute_margins(
    gross_profit: Optional[float],
    operating_income: Optional[float],
    revenue: Optional[float],
) -> dict[str, Optional[float]]:
    if revenue is None or revenue == 0:
        return {"gross_margin": None, "op_margin": None}
    return {
        "gross_margin": gross_profit / revenue if gross_profit is not None else None,
        "op_margin": operating_income / revenue if operating_income is not None else None,
    }


# ---------------------------------------------------------------------------
# Main feature builder
# ---------------------------------------------------------------------------

FINANCIAL_FEATURE_NAMES = [
    "eps_surprise_pct",
    "revenue_surprise_pct",
    "gross_margin",
    "op_margin",
    "revenue_yoy_growth",
    "net_income_yoy_growth",
    "guidance_flag",
    "forward_looking_ratio",
    "uncertainty_ratio",
]


def build_financial_features(
    sections: dict[str, str],
    ticker: str,
    filing_date: str,
    prior_sections: Optional[dict[str, str]] = None,
) -> dict[str, float]:
    """
    Combines text-parsed metrics, analyst surprise calculations, and
    text signals into the final financial feature vector.

    Args:
        sections: extracted sections from the current filing
        ticker: stock ticker (for analyst estimate lookup)
        filing_date: YYYY-MM-DD (for matching analyst calendar)
        prior_sections: sections from the same-quarter prior year filing (for YoY)

    Returns:
        dict mapping FINANCIAL_FEATURE_NAMES → float (NaN for unavailable)
    """
    from src.processing.section_extractor import compute_text_signals

    current_metrics = extract_metrics_from_text(sections)
    prior_metrics = extract_metrics_from_text(prior_sections) if prior_sections else {}

    # Analyst estimates
    estimates = get_analyst_estimates(ticker)
    eps_estimate = None
    rev_estimate = None
    if not estimates.empty:
        filing_ts = pd.Timestamp(filing_date)
        nearby = estimates[
            (estimates.get("earnings_date", estimates.index) - filing_ts).abs()
            < pd.Timedelta(days=45)
        ] if "earnings_date" in estimates.columns else pd.DataFrame()
        if not nearby.empty:
            row = nearby.iloc[0]
            eps_estimate = row.get("eps_estimate")
            rev_estimate = row.get("revenue_estimate")

    eps_surprise = compute_eps_surprise(current_metrics.get("eps_diluted"), eps_estimate)
    rev_surprise = compute_revenue_surprise(current_metrics.get("revenue"), rev_estimate)
    margins = compute_margins(
        current_metrics.get("gross_profit"),
        current_metrics.get("operating_income"),
        current_metrics.get("revenue"),
    )
    revenue_yoy = compute_yoy_growth(
        current_metrics.get("revenue"),
        prior_metrics.get("revenue"),
    )
    ni_yoy = compute_yoy_growth(
        current_metrics.get("net_income"),
        prior_metrics.get("net_income"),
    )
    guidance_flag = extract_guidance_flag(sections)
    text_signals = compute_text_signals(sections.get("mda", "") + sections.get("guidance", ""))

    def _to_float(v) -> float:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return float("nan")
        return float(v)

    return {
        "eps_surprise_pct": _to_float(eps_surprise),
        "revenue_surprise_pct": _to_float(rev_surprise),
        "gross_margin": _to_float(margins["gross_margin"]),
        "op_margin": _to_float(margins["op_margin"]),
        "revenue_yoy_growth": _to_float(revenue_yoy),
        "net_income_yoy_growth": _to_float(ni_yoy),
        "guidance_flag": float(guidance_flag),
        "forward_looking_ratio": _to_float(text_signals["forward_looking_ratio"]),
        "uncertainty_ratio": _to_float(text_signals["uncertainty_ratio"]),
    }
