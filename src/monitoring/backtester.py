"""
Backtester: validates model signals against real price movements from yfinance.
Simulates: BUY → long, SELL → short, HOLD → flat.
Reports cumulative return, win rate per class, Sharpe ratio, and max drawdown.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

RISK_FREE_RATE_ANNUAL = 0.05  # 5% annualized for Sharpe calculation


def fetch_returns_for_predictions(
    predictions_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    predictions_df must have columns: [ticker, filing_date, signal, label]
    Adds a `actual_return_1d` column from yfinance.
    """
    from src.ingestion.price_data import get_next_trading_day_return

    returns = []
    for _, row in predictions_df.iterrows():
        ret = get_next_trading_day_return(row["ticker"], str(row["filing_date"]))
        returns.append(ret)
    predictions_df = predictions_df.copy()
    predictions_df["actual_return_1d"] = returns
    return predictions_df.dropna(subset=["actual_return_1d"])


def simulate_returns(predictions_df: pd.DataFrame) -> pd.Series:
    """
    Maps signals to position sizes: BUY=+1, SELL=-1, HOLD=0.
    Returns a Series of per-trade returns.
    """
    signal_to_position = {"BUY": 1, "SELL": -1, "HOLD": 0}
    positions = predictions_df["signal"].map(signal_to_position).fillna(0)
    trade_returns = positions * predictions_df["actual_return_1d"]
    return trade_returns


def compute_sharpe(returns: pd.Series, periods_per_year: int = 252) -> float:
    if returns.std() == 0:
        return 0.0
    rf_per_period = RISK_FREE_RATE_ANNUAL / periods_per_year
    excess = returns - rf_per_period
    return float(np.sqrt(periods_per_year) * excess.mean() / excess.std())


def compute_max_drawdown(cumulative_returns: pd.Series) -> float:
    peak = cumulative_returns.cummax()
    drawdown = (cumulative_returns - peak) / (peak + 1)
    return float(drawdown.min())


def run_backtest(
    predictions_df: pd.DataFrame,
    fetch_missing_returns: bool = True,
) -> dict:
    """
    Args:
        predictions_df: DataFrame with [ticker, filing_date, signal, label, actual_return_1d]
            If actual_return_1d is missing and fetch_missing_returns=True, fetches from yfinance.

    Returns:
        dict with backtest statistics.
    """
    if "actual_return_1d" not in predictions_df.columns and fetch_missing_returns:
        predictions_df = fetch_returns_for_predictions(predictions_df)

    df = predictions_df.dropna(subset=["actual_return_1d"]).copy()
    df = df.sort_values("filing_date").reset_index(drop=True)

    trade_returns = simulate_returns(df)
    cumulative = (1 + trade_returns).cumprod()

    # Buy-and-hold baseline (always long)
    bah_returns = df["actual_return_1d"]
    bah_cumulative = (1 + bah_returns).cumprod()

    # Win rate per signal
    df["pnl"] = trade_returns
    win_rates = {}
    for signal in ["BUY", "SELL", "HOLD"]:
        subset = df[df["signal"] == signal]
        if len(subset) == 0:
            win_rates[signal] = {"trades": 0, "win_rate": None}
            continue
        wins = (subset["pnl"] > 0).sum()
        win_rates[signal] = {
            "trades": len(subset),
            "win_rate": round(float(wins / len(subset)), 4),
        }

    # Signal accuracy vs. label
    label_map_inv = {0: "SELL", 1: "HOLD", 2: "BUY"}
    df["true_signal"] = df["label"].map(label_map_inv) if "label" in df.columns else None
    signal_accuracy = None
    if df["true_signal"].notna().any():
        signal_accuracy = float((df["signal"] == df["true_signal"]).mean())

    stats = {
        "total_trades": len(df),
        "active_trades": int((df["signal"] != "HOLD").sum()),
        "cumulative_return": round(float(cumulative.iloc[-1] - 1), 4),
        "buy_and_hold_return": round(float(bah_cumulative.iloc[-1] - 1), 4),
        "sharpe_ratio": round(compute_sharpe(trade_returns), 4),
        "max_drawdown": round(compute_max_drawdown(cumulative), 4),
        "win_rates_by_signal": win_rates,
        "signal_accuracy_vs_label": signal_accuracy,
    }

    logger.info("=== Backtest Results ===")
    for k, v in stats.items():
        logger.info("  %s: %s", k, v)

    return stats


def load_test_predictions(
    labels_path: str = "data/labels/labels.csv",
    val_cutoff: str = "2023-01-01",
) -> pd.DataFrame:
    """Loads test-split rows from labels CSV for backtesting."""
    df = pd.read_csv(labels_path, parse_dates=["filing_date"])
    return df[df["filing_date"] >= val_cutoff].copy()
