"""NEPSE Index daily history: paging, cache reuse, and the proxy fallback.

The exchange publishes no daily index history, so the benchmark comes from
Sharesansar's paged table. These tests pin the paging contract (50 rows a page,
``recordsTotal`` to stop) and the rule that a covered window never refetches.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import pytest

from tradingagents.dataflows.errors import NoMarketDataError
from tradingagents.dataflows.vendors.nepse import index


def _row(day: date, close: float) -> dict:
    return {
        "published_date": day.isoformat(),
        "open": close - 2,
        "high": close + 3,
        "low": close - 4,
        "current": close,
        "turnover": 4_000_000_000,
    }


@pytest.fixture(autouse=True)
def _cache_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(index, "cache_dir", lambda: tmp_path)
    index._client = None
    index._primed = True          # no page priming in tests
    yield


def test_paging_walks_until_records_total(monkeypatch):
    start, end = date(2026, 10, 1), date(2026, 11, 28)
    sessions = [start + timedelta(days=offset) for offset in range(120)]
    offsets = []

    def fake_page(page_start, page_end, offset):
        offsets.append(offset)
        page = sessions[offset: offset + index.SHARESANSAR_PAGE_SIZE]
        return 120, [_row(day, 2500 + day.day) for day in page]

    monkeypatch.setattr(index, "_fetch_page", fake_page)

    frame = index.fetch_daily_history(start, end)
    assert offsets == [0, 50, 100]
    assert len(frame) == 120
    assert list(frame.columns)[:6] == ["Date", "Open", "High", "Low", "Close", "Turnover"]
    assert frame["Date"].is_monotonic_increasing


def test_a_covered_window_is_served_from_the_cache(monkeypatch):
    calls = []
    days = [date(2026, 11, 2) + timedelta(days=n) for n in range(20)]
    monkeypatch.setattr(
        index,
        "_fetch_page",
        lambda s, e, o: (calls.append(o), (20, [_row(d, 2600.0) for d in days[o:o + 50]]))[1],
    )

    index.history(date(2026, 11, 2), date(2026, 11, 20))
    assert calls == [0]

    index.history(date(2026, 11, 4), date(2026, 11, 18))
    assert calls == [0], "a window inside the cache must not refetch"


def test_get_closes_is_end_exclusive_and_named(monkeypatch):
    days = [date(2026, 11, 2) + timedelta(days=n) for n in range(10)]
    monkeypatch.setattr(
        index, "_fetch_page", lambda s, e, o: (10, [_row(d, 2600.0 + d.day) for d in days[o:o + 50]])
    )

    closes = index.get_closes("NEPSE", "2026-11-02", "2026-11-08")
    assert closes.name == "NEPSE"
    assert closes.index[-1].date() == date(2026, 11, 7)


def test_a_dead_source_falls_back_to_the_exchange_level(monkeypatch):
    monkeypatch.setattr(
        index, "_fetch_page", lambda s, e, o: (_ for _ in ()).throw(RuntimeError("blocked"))
    )
    monkeypatch.setattr(index, "_intraday_close", lambda: (date(2026, 11, 27), 2636.76))

    frame = index.update_daily_cache()
    assert frame["Close"].tolist() == [2636.76]

    closes = index.get_closes("NEPSE", "2026-11-01", "2026-11-28")
    assert closes.to_list() == [2636.76]


def test_no_source_at_all_raises_from_the_basket(monkeypatch):
    monkeypatch.setattr(index, "_fetch_page", lambda s, e, o: (0, []))
    monkeypatch.setattr(index, "_intraday_close", lambda: None)
    monkeypatch.setattr(index, "security_closes", lambda *a, **k: pd.Series(dtype=float))

    with pytest.raises(NoMarketDataError):
        index.get_closes("NEPSE", "2026-11-01", "2026-11-28")


def test_the_basket_proxy_chains_returns_onto_1000(monkeypatch):
    days = pd.date_range("2026-11-02", periods=3, freq="D")
    series = pd.Series([100.0, 110.0, 99.0], index=days)
    monkeypatch.setattr(index, "security_closes", lambda *a, **k: series)

    proxy = index._basket_closes(date(2026, 11, 2), date(2026, 11, 6))
    assert proxy.name == "NEPSE-EW"
    assert round(float(proxy.iloc[0]), 6) == 1000.0
    assert round(float(proxy.iloc[1]), 6) == 1100.0
    assert round(float(proxy.iloc[2]), 6) == 990.0
