"""A backtest cell needs prices: a rating before the listing date is noise.

LSL listed as the merged entity in 2023, so the first five-year sweep produced
five "Hold" verdicts whose market report was DATA_UNAVAILABLE - decisions made
about nothing, then scored against the index.
"""

from __future__ import annotations

import pandas as pd

from tradingagents.dataflows.errors import NoMarketDataError
from tradingagents.dataflows.vendors.nepse import ohlcv
from scripts.nepse_backtest import _priced_dates


def test_dates_before_the_first_quote_are_dropped(monkeypatch):
    frame = pd.DataFrame(
        {"Date": ["2023-08-28", "2023-12-26"], "Close": [400.0, 420.0]}
    )
    monkeypatch.setattr(ohlcv, "load_ohlcv", lambda ticker, as_of: frame)

    dates = ["2021-12-06", "2023-08-28", "2026-11-10"]
    assert _priced_dates("LSL", dates) == ["2023-08-28", "2026-11-10"]


def test_a_scrip_without_history_yields_no_dates(monkeypatch):
    def missing(ticker, as_of):
        raise NoMarketDataError(ticker)

    monkeypatch.setattr(ohlcv, "load_ohlcv", missing)

    assert _priced_dates("NOSUCH", ["2025-01-01"]) == []
