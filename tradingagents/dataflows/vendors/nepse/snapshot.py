"""Verified market-data snapshot for NEPSE rows.

The exchange publishes no per-session opening price, so the snapshot reports
the fields that exist and says so; an ``Open`` cell would be a number nobody
traded at.
"""

from __future__ import annotations

import pandas as pd

from tradingagents.dataflows.errors import NoMarketDataError
from tradingagents.dataflows.snapshot import render_market_snapshot
from tradingagents.dataflows.vendors.nepse.catalog import normalize_nepse_symbol
from tradingagents.dataflows.vendors.nepse.ohlcv import load_ohlcv

FIELDS: tuple[str, ...] = ("High", "Low", "Close", "Volume", "Turnover", "Trades")

NOTES: tuple[str, ...] = (
    "NEPSE publishes no per-session opening price, so there is no Open row.",
    "Prices are as traded; history before a bonus or right-share ex-date is back-adjusted to today's share basis, so an older level can differ from the quote of that day.",
)


def build_verified_market_snapshot(
    symbol: str,
    as_of_date: str,
    look_back_days: int = 30,
    indicators=None,
) -> str:
    """Render a ground-truth snapshot: latest NEPSE row, indicators, recent closes."""
    data = load_ohlcv(symbol, as_of_date)
    if data is None or data.empty:
        raise NoMarketDataError(symbol, normalize_nepse_symbol(symbol), "no price rows")

    df = data.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])
    df = df[df["Date"] <= pd.to_datetime(as_of_date)].sort_values("Date")
    if df.empty:
        raise NoMarketDataError(
            symbol, normalize_nepse_symbol(symbol), f"no price rows on or before {as_of_date}"
        )

    notes = list(NOTES)
    latest = df["Date"].max().date()
    requested = pd.to_datetime(as_of_date).date()
    if latest < requested:
        notes.append(
            f"The exchange has not published a price row for {requested} yet; "
            f"the figures below and every indicator above end at {latest}. "
            "Do not read today's quote as if the indicators had seen it."
        )

    return render_market_snapshot(
        symbol, as_of_date, df, look_back_days, indicators, fields=FIELDS, notes=notes
    )
