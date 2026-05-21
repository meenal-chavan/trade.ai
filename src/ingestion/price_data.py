"""
Price label generator.
Fetches OHLCV data from yfinance around each filing date and assigns
Buy/Sell/Hold labels based on the next-trading-day return.
"""

import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf
import yaml

logger = logging.getLogger(__name__)


def _load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_next_trading_day_return(
    ticker: str,
    filing_date: str,
    window_days: int = 5,
) -> Optional[float]:
    """
    Computes the 1-day return for the trading day immediately following filing_date.
    Uses close-to-open: (open_next_day - close_filing_day) / close_filing_day.
    Falls back to close-to-close if open is unavailable.

    Returns None if price data cannot be fetched.
    """
    start = pd.Timestamp(filing_date) - pd.Timedelta(days=3)
    end = pd.Timestamp(filing_date) + pd.Timedelta(days=window_days)

    try:
        df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    except Exception as e:
        logger.error("yfinance download failed for %s on %s: %s", ticker, filing_date, e)
        return None

    # yfinance >= 0.2.18 returns MultiIndex columns (e.g. ("Close", "NVDA")) for single-ticker downloads
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    if df.empty:
        logger.warning("No price data for %s around %s", ticker, filing_date)
        return None

    df.index = pd.to_datetime(df.index).normalize()
    filing_ts = pd.Timestamp(filing_date)

    # Find the last trading day on or before filing_date (close price)
    prior_days = df[df.index <= filing_ts]
    if prior_days.empty:
        return None
    close_day = prior_days.index[-1]
    close_price = float(prior_days.loc[close_day, "Close"])

    # Find the first trading day strictly after filing_date
    next_days = df[df.index > filing_ts]
    if next_days.empty:
        return None
    next_day = next_days.index[0]

    # Prefer open price for next day (pre-market reaction); fall back to close
    if "Open" in next_days.columns:
        open_price = float(next_days.loc[next_day, "Open"])
    else:
        open_price = float(next_days.loc[next_day, "Close"])

    if close_price == 0:
        return None

    return (open_price - close_price) / close_price


def assign_label(return_1d: float, buy_threshold: float, sell_threshold: float) -> str:
    if return_1d > buy_threshold:
        return "BUY"
    elif return_1d < sell_threshold:
        return "SELL"
    return "HOLD"


def generate_labels(
    manifest_path: str = "data/raw/manifest.jsonl",
    output_path: str = "data/labels/labels.csv",
    config_path: str = "config.yaml",
) -> pd.DataFrame:
    """
    Reads the filing manifest, fetches price returns, assigns labels,
    and writes labels.csv.
    """
    cfg = _load_config(config_path)
    buy_thr = cfg["labels"]["buy_threshold"]
    sell_thr = cfg["labels"]["sell_threshold"]
    label_map = cfg["labels"]["label_map"]

    if not Path(manifest_path).exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}\n"
            "Run SEC EDGAR ingestion first:\n"
            "  python -m src.ingestion.sec_edgar"
        )

    from src.ingestion.sec_edgar import EdgarClient
    records = EdgarClient.load_manifest(manifest_path)

    rows = []
    for i, rec in enumerate(records):
        logger.info("[%d/%d] Fetching return for %s on %s", i + 1, len(records), rec.ticker, rec.filed_date)
        ret = get_next_trading_day_return(rec.ticker, rec.filed_date)
        if ret is None:
            logger.warning("Skipping %s %s — no return data", rec.ticker, rec.filed_date)
            continue
        label_str = assign_label(ret, buy_thr, sell_thr)
        rows.append({
            "ticker": rec.ticker,
            "form_type": rec.form_type,
            "period_of_report": rec.period_of_report,
            "filing_date": rec.filed_date,
            "return_1d": round(ret, 6),
            "label": label_str,
            "label_int": label_map[label_str],
            "local_path": rec.local_path or "",
        })

    df = pd.DataFrame(rows)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Labels saved: %s (%d rows)", output_path, len(df))
    _log_distribution(df)
    return df


def _log_distribution(df: pd.DataFrame) -> None:
    counts = df["label"].value_counts()
    total = len(df)
    logger.info("Label distribution:")
    for label, count in counts.items():
        logger.info("  %s: %d (%.1f%%)", label, count, 100 * count / total)


def load_labels(path: str = "data/labels/labels.csv") -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["filing_date"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    generate_labels()
