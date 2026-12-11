"""The end-of-day bar the history endpoint has not published yet."""

from __future__ import annotations

import pandas as pd
import pytest

from tradingagents.dataflows.vendors.nepse import client as nepse_client
from tradingagents.dataflows.vendors.nepse import ohlcv
from tradingagents.dataflows.vendors.nepse.catalog import Security


@pytest.fixture
def cached_history(monkeypatch):
    """A cache that ends on 2026-11-30, with the network stubbed out."""
    frame = pd.DataFrame(
        [
            {"Date": pd.Timestamp("2026-11-27"), "High": 205.4, "Low": 197.0,
             "Close": 204.4, "Volume": 69135, "Turnover": 14113881.0, "Trades": 370},
            {"Date": pd.Timestamp("2026-11-30"), "High": 204.4, "Low": 201.5,
             "Close": 203.5, "Volume": 85815, "Turnover": 17394756.8, "Trades": 480},
        ]
    )
    monkeypatch.setattr(
        ohlcv, "resolve", lambda symbol: Security(symbol, 134, "Himalayan Bank", "Commercial Banks", "Equity", True)
    )
    monkeypatch.setattr(ohlcv, "read_frame", lambda path: frame)
    monkeypatch.setattr(ohlcv, "write_frame", lambda path, data: None)
    monkeypatch.setattr(ohlcv, "age_seconds", lambda path: 3600)
    monkeypatch.setattr(ohlcv, "_fetch_recent", lambda symbol, security_id: frame.copy())
    monkeypatch.setattr(nepse_client, "session_date", lambda: "2026-12-01")
    return frame


def _quote(**overrides):
    quote = {
        "businessDate": "2026-12-01",
        "openPrice": 200.0,
        "highPrice": 210.0,
        "lowPrice": 200.0,
        "closePrice": 209.9,
        "totalTradeQuantity": 178914,
        "totalTrades": 752,
    }
    quote.update(overrides)
    return quote


def test_the_live_quote_completes_the_session_the_history_endpoint_lags(monkeypatch, cached_history):
    from tradingagents.dataflows.vendors.nepse import catalog

    monkeypatch.setattr(catalog, "snapshot", lambda symbol: _quote())

    frame = ohlcv.load_ohlcv("HBL", "2026-12-01")

    assert frame["Date"].max().date().isoformat() == "2026-12-01"
    last = frame.iloc[-1]
    assert last["Close"] == 209.9
    assert last["Volume"] == 178914
    assert last["Trades"] == 752


def test_a_quote_for_another_session_is_never_used(monkeypatch, cached_history):
    from tradingagents.dataflows.vendors.nepse import catalog

    monkeypatch.setattr(catalog, "snapshot", lambda symbol: _quote(businessDate="2026-11-30"))

    frame = ohlcv.load_ohlcv("HBL", "2026-12-01")

    assert frame["Date"].max().date().isoformat() == "2026-11-30"


def test_a_closed_market_does_not_offer_a_bar(monkeypatch, cached_history):
    from tradingagents.dataflows.vendors.nepse import catalog

    monkeypatch.setattr(nepse_client, "session_date", lambda: "2026-12-02")
    monkeypatch.setattr(catalog, "snapshot", lambda symbol: _quote())

    frame = ohlcv.load_ohlcv("HBL", "2026-12-01")

    assert frame["Date"].max().date().isoformat() == "2026-11-30"


def test_the_snapshot_says_so_when_the_row_is_still_missing(monkeypatch, cached_history):
    from tradingagents.dataflows.vendors.nepse import snapshot as nepse_snapshot

    monkeypatch.setattr(nepse_snapshot, "load_ohlcv", lambda symbol, as_of: cached_history.copy())

    text = nepse_snapshot.build_verified_market_snapshot("HBL", "2026-12-01")

    assert "has not published a price row for 2026-12-01 yet" in text
    assert "every indicator above end at 2026-11-30" in text
