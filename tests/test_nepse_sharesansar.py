"""Sharesansar's deep per-company history and how it fills behind the exchange."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import pytest

from tradingagents.dataflows.vendors.nepse import ohlcv, sharesansar


def _payload(days: list[date], total: int | None = None) -> dict:
    return {
        "draw": 1,
        "recordsTotal": total if total is not None else len(days),
        "recordsFiltered": total if total is not None else len(days),
        "data": [
            {
                "published_date": day.isoformat(),
                "open": "100",
                "high": "110",
                "low": "90",
                "close": "105",
                "traded_quantity": "1000",
                "traded_amount": "105000",
            }
            for day in days
        ],
    }


def test_paging_stops_once_the_page_reaches_past_the_requested_start(monkeypatch):
    """The real table answers newest-first, in pages of at most 50."""
    session_days = [date(2019, 7, 20) - timedelta(days=offset) for offset in range(200)]
    offsets: list[int] = []

    monkeypatch.setattr(sharesansar, "_company_page", lambda symbol: ("token", "16"))

    def fake_post(symbol, start, length):
        offsets.append(start)
        assert length <= sharesansar.PAGE_SIZE
        return _payload(session_days[start: start + length], total=len(session_days))

    monkeypatch.setattr(sharesansar, "_page", fake_post)

    frame = sharesansar.fetch_daily_history("NABIL", date(2019, 4, 1), date(2019, 7, 20))

    assert offsets == [0, 50, 100], "stop as soon as a page reaches behind the window start"
    assert frame["Date"].is_monotonic_increasing
    assert frame["Date"].min().date() >= date(2019, 4, 1)
    assert frame["Close"].eq(105.0).all()


def test_an_ascending_mirror_is_read_to_the_end_of_the_window(monkeypatch):
    session_days = [date(2019, 1, 1) + timedelta(days=offset) for offset in range(200)]
    offsets: list[int] = []
    monkeypatch.setattr(sharesansar, "_company_page", lambda symbol: ("token", "16"))

    def fake_post(symbol, start, length):
        offsets.append(start)
        return _payload(session_days[start: start + length], total=len(session_days))

    monkeypatch.setattr(sharesansar, "_page", fake_post)

    frame = sharesansar.fetch_daily_history("NABIL", date(2019, 4, 1), date(2019, 7, 20))

    assert offsets == [0, 50, 100, 150], "an ascending table is read to the end of the window"
    assert frame["Date"].max().date() <= date(2019, 7, 20)
    assert frame["Date"].min().date() >= date(2019, 4, 1)


def test_the_trade_count_is_left_empty_rather_than_invented(monkeypatch):
    monkeypatch.setattr(sharesansar, "_company_page", lambda symbol: ("token", "16"))
    monkeypatch.setattr(
        sharesansar, "_page", lambda *args: _payload([date(2020, 1, 2)], total=1)
    )

    frame = sharesansar.fetch_daily_history("NABIL", date(2020, 1, 1), date(2020, 1, 5))

    assert frame["Trades"].isna().all()
    assert frame["Turnover"].iloc[0] == 105000.0


@pytest.fixture
def exchange_only_cache(monkeypatch):
    """A cache holding just the exchange's one-year window, as a fresh install is."""
    frame = pd.DataFrame(
        [
            {"Date": pd.Timestamp("2026-11-27"), "High": 562.0, "Low": 535.0, "Close": 557.0,
             "Volume": 47616, "Turnover": 26501345.5, "Trades": 300},
            {"Date": pd.Timestamp("2026-12-01"), "High": 573.0, "Low": 555.6, "Close": 557.5,
             "Volume": 29098, "Turnover": 16226189.2, "Trades": 142},
        ]
    )
    written: list[pd.DataFrame] = []
    monkeypatch.setattr(ohlcv, "write_frame", lambda path, data: written.append(data))
    return frame, written


def test_backfill_only_adds_sessions_older_than_the_exchange_window(monkeypatch, exchange_only_cache):
    frame, written = exchange_only_cache
    requested: list[tuple[date, date]] = []

    def fake_fetch(symbol, start, end):
        requested.append((start, end))
        return pd.DataFrame(
            [
                {"Date": pd.Timestamp("2019-01-02"), "High": 900.0, "Low": 880.0, "Close": 890.0,
                 "Volume": 100, "Turnover": 89000.0, "Trades": float("nan")},
                # the mirror also carries a recent row; the exchange must win it
                {"Date": pd.Timestamp("2026-12-01"), "High": 573.0, "Low": 555.6, "Close": 556.0,
                 "Volume": 29098, "Turnover": 16226189.2, "Trades": float("nan")},
            ]
        )

    monkeypatch.setattr(sharesansar, "fetch_daily_history", fake_fetch)

    combined = ohlcv._extend_history("NABIL", frame, date(2026, 12, 2), "path")

    assert requested and requested[0][1] < date(2026, 11, 27)
    assert combined["Date"].min().date() == date(2019, 1, 2)
    assert combined.loc[combined["Date"] == pd.Timestamp("2026-12-01"), "Close"].iloc[0] == 557.5
    assert written, "the extended frame is cached"


def test_a_deep_cache_is_not_backfilled_again(monkeypatch, exchange_only_cache):
    frame, written = exchange_only_cache

    def boom(*args, **kwargs):
        raise AssertionError("no fetch when the window is already covered")

    monkeypatch.setattr(sharesansar, "fetch_daily_history", boom)

    combined = ohlcv._extend_history("NABIL", frame, date(2020, 1, 2), "path")

    assert len(combined) == len(frame)
    assert not written


def test_a_failing_mirror_degrades_to_the_exchange_year(monkeypatch, exchange_only_cache):
    frame, written = exchange_only_cache

    def broken(*args, **kwargs):
        raise RuntimeError("mirror down")

    monkeypatch.setattr(sharesansar, "fetch_daily_history", broken)

    combined = ohlcv._extend_history("NABIL", frame, date(2026, 12, 2), "path")

    assert combined is frame
    assert not written
