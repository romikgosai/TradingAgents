"""Shared technical-indicator window rendering.

Every vendor that answers ``get_indicators`` returns the same shape: a short
header, one ``date: value`` line per calendar day in the look-back window
(weekends and holidays are called out as non-trading days), and a one-line
description of what the indicator means. The descriptions live here so the
prompts the analysts see stay identical no matter which vendor produced the
numbers.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import date, datetime, timedelta

import pandas as pd
from stockstats import StockDataFrame

NON_TRADING_DAY = "N/A: Not a trading day (weekend or holiday)"

INDICATOR_DESCRIPTIONS: dict[str, str] = {
    # Moving Averages
    "close_50_sma": (
        "50 SMA: A medium-term trend indicator. "
        "Usage: Identify trend direction and serve as dynamic support/resistance. "
        "Tips: It lags price; combine with faster indicators for timely signals."
    ),
    "close_200_sma": (
        "200 SMA: A long-term trend benchmark. "
        "Usage: Confirm overall market trend and identify golden/death cross setups. "
        "Tips: It reacts slowly; best for strategic trend confirmation rather than frequent trading entries."
    ),
    "close_10_ema": (
        "10 EMA: A responsive short-term average. "
        "Usage: Capture quick shifts in momentum and potential entry points. "
        "Tips: Prone to noise in choppy markets; use alongside longer averages for filtering false signals."
    ),
    # MACD Related
    "macd": (
        "MACD: Computes momentum via differences of EMAs. "
        "Usage: Look for crossovers and divergence as signals of trend changes. "
        "Tips: Confirm with other indicators in low-volatility or sideways markets."
    ),
    "macds": (
        "MACD Signal: An EMA smoothing of the MACD line. "
        "Usage: Use crossovers with the MACD line to trigger trades. "
        "Tips: Should be part of a broader strategy to avoid false positives."
    ),
    "macdh": (
        "MACD Histogram: Shows the gap between the MACD line and its signal. "
        "Usage: Visualize momentum strength and spot divergence early. "
        "Tips: Can be volatile; complement with additional filters in fast-moving markets."
    ),
    # Momentum Indicators
    "rsi": (
        "RSI: Measures momentum to flag overbought/oversold conditions. "
        "Usage: Apply 70/30 thresholds and watch for divergence to signal reversals. "
        "Tips: In strong trends, RSI may remain extreme; always cross-check with trend analysis."
    ),
    # Volatility Indicators
    "boll": (
        "Bollinger Middle: A 20 SMA serving as the basis for Bollinger Bands. "
        "Usage: Acts as a dynamic benchmark for price movement. "
        "Tips: Combine with the upper and lower bands to effectively spot breakouts or reversals."
    ),
    "boll_ub": (
        "Bollinger Upper Band: Typically 2 standard deviations above the middle line. "
        "Usage: Signals potential overbought conditions and breakout zones. "
        "Tips: Confirm signals with other tools; prices may ride the band in strong trends."
    ),
    "boll_lb": (
        "Bollinger Lower Band: Typically 2 standard deviations below the middle line. "
        "Usage: Indicates potential oversold conditions. "
        "Tips: Use additional analysis to avoid false reversal signals."
    ),
    "atr": (
        "ATR: Averages true range to measure volatility. "
        "Usage: Set stop-loss levels and adjust position sizes based on current market volatility. "
        "Tips: It's a reactive measure, so use it as part of a broader risk management strategy."
    ),
    # Volume-Based Indicators
    "vwma": (
        "VWMA: A moving average weighted by volume. "
        "Usage: Confirm trends by integrating price action with volume data. "
        "Tips: Watch for skewed results from volume spikes; use in combination with other volume analyses."
    ),
    "mfi": (
        "MFI: The Money Flow Index is a momentum indicator that uses both price and volume to measure buying and selling pressure. "
        "Usage: Identify overbought (>80) or oversold (<20) conditions and confirm the strength of trends or reversals. "
        "Tips: Use alongside RSI or MACD to confirm signals; divergence between price and MFI can indicate potential reversals."
    ),
}


def require_indicator(indicator: str) -> str:
    """Normalize and validate an indicator key, or explain the valid ones."""
    key = indicator.strip().lower()
    if key not in INDICATOR_DESCRIPTIONS:
        raise ValueError(
            f"Indicator {indicator} is not supported. Please choose from: {list(INDICATOR_DESCRIPTIONS)}"
        )
    return key


# Sessions an indicator needs before its value means what its name says.
# stockstats happily averages whatever it has, so a 200-day average computed on
# 159 sessions is a different statistic wearing the same label.
REQUIRED_SESSIONS: dict[str, int] = {
    "close_10_ema": 10,
    "close_50_sma": 50,
    "close_200_sma": 200,
    "macd": 34,
    "macds": 34,
    "macdh": 34,
    "rsi": 15,
    "boll": 20,
    "boll_ub": 20,
    "boll_lb": 20,
    "atr": 15,
    "vwma": 20,
    "mfi": 14,
}


class InsufficientHistory(ValueError):
    """The frame is shorter than the indicator's window."""

    def __init__(self, indicator: str, available: int, required: int) -> None:
        self.indicator = indicator
        self.available = available
        self.required = required
        super().__init__(
            f"{indicator} needs {required} sessions of history but only {available} are available"
        )


def required_sessions(indicator: str) -> int:
    """How many sessions an indicator needs before it is that indicator."""
    return REQUIRED_SESSIONS.get(indicator, 1)


def indicator_values(frame: pd.DataFrame, indicator: str) -> dict[str, str]:
    """Compute one indicator over a price frame and return ``{YYYY-MM-DD: value}``.

    ``frame`` needs ``date``, ``high``, ``low``, ``close`` and ``volume``
    columns (case-insensitive). Days whose indicator is undefined - warm-up
    periods, gaps - are omitted so the caller can label them as non-trading
    days rather than emit NaN. Raises ``InsufficientHistory`` when the whole
    frame is shorter than the indicator's window, because a truncated window
    silently turns a 200-day average into something else.
    """
    required = required_sessions(indicator)
    if len(frame) < required:
        raise InsufficientHistory(indicator, len(frame), required)
    frame = frame.rename(columns=str.lower).copy()
    frame["date"] = pd.to_datetime(frame["date"]).astype("datetime64[ns]")
    stats = StockDataFrame.retype(frame)
    series = stats[indicator]

    dates = frame["date"].dt.strftime("%Y-%m-%d").to_numpy()
    out: dict[str, str] = {}
    for position, value in enumerate(series.to_numpy()):
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isnan(number) or math.isinf(number):
            continue
        out[dates[position]] = f"{number:.4f}"
    return out


def format_indicator_window(
    indicator: str,
    before: date | datetime,
    end_date: date | datetime,
    values: Mapping[str, str],
) -> str:
    """Render the look-back window exactly as the Yahoo vendor does."""
    before_day = before.date() if isinstance(before, datetime) else before
    end_day = end_date.date() if isinstance(end_date, datetime) else end_date

    lines = []
    current = end_day
    while current >= before_day:
        day = current.strftime("%Y-%m-%d")
        lines.append(f"{day}: {values.get(day, NON_TRADING_DAY)}")
        current = current - timedelta(days=1)

    return (
        f"## {indicator} values from {before_day.strftime('%Y-%m-%d')} to {end_day.strftime('%Y-%m-%d')}:\n\n"
        + "\n".join(lines)
        + "\n\n"
        + INDICATOR_DESCRIPTIONS.get(indicator, "No description available.")
    )
