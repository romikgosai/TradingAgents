"""Bonus and right-share adjustments against controlled frames.

The fixtures are synthetic on purpose: the point is the arithmetic and the
ex-date rule, not today's Shareansar response.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import pytest

from tradingagents.dataflows.vendors.nepse import corporate_actions as ca


def _frame(closes: list[float], start: date = date(2026, 1, 1)) -> pd.DataFrame:
    days = [start + timedelta(days=index) for index in range(len(closes))]
    return pd.DataFrame(
        {
            "Date": [pd.Timestamp(day) for day in days],
            "High": closes,
            "Low": closes,
            "Close": closes,
            "Volume": [1000.0] * len(closes),
            "Turnover": [closes[i] * 1000.0 for i in range(len(closes))],
            "Trades": [10.0] * len(closes),
        }
    )


def _dividend(book_close: date, bonus: float) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "symbol": "TEST",
                "kind": "bonus",
                "book_close": pd.Timestamp(book_close),
                "bonus_pct": bonus,
                "cash_pct": 0.0,
                "fiscal_year": "2082/2083",
            }
        ]
    )


def test_a_bonus_discounts_only_bars_before_the_ex_date(monkeypatch):
    frame = _frame([100.0] * 10)
    monkeypatch.setattr(ca, "_raw_actions", lambda symbol, force=False: _dividend(frame["Date"][5].date(), 25.0))

    actions = ca.ledger("TEST", frame)
    adjusted = ca.apply(frame, actions)

    factor = 1 / 1.25
    assert adjusted["Close"][:5].tolist() == pytest.approx([100.0 * factor] * 5)
    assert adjusted["Close"][5:].tolist() == pytest.approx([100.0] * 5)


def test_volume_is_scaled_inverse_to_the_price_factor(monkeypatch):
    frame = _frame([100.0] * 10)
    monkeypatch.setattr(ca, "_raw_actions", lambda symbol, force=False: _dividend(frame["Date"][5].date(), 25.0))

    adjusted = ca.apply(frame, ca.ledger("TEST", frame))

    assert adjusted["Volume"][:5].tolist() == pytest.approx([1250.0] * 5)
    assert adjusted["Volume"][5:].tolist() == pytest.approx([1000.0] * 5)
    # turnover is already in rupees and must not move
    assert adjusted["Turnover"][:5].tolist() == pytest.approx([100_000.0] * 5)


def test_actions_before_the_frame_are_ignored(monkeypatch):
    frame = _frame([100.0] * 6)
    monkeypatch.setattr(ca, "_raw_actions", lambda symbol, force=False: _dividend(date(2015, 1, 1), 30.0))

    ledger = ca.ledger("TEST", frame)

    assert ledger.empty
    assert ca.apply(frame, ledger)["Close"].tolist() == pytest.approx([100.0] * 6)


def test_an_announced_action_after_the_frame_is_ignored(monkeypatch):
    frame = _frame([100.0] * 6)
    monkeypatch.setattr(ca, "_raw_actions", lambda symbol, force=False: _dividend(date(2027, 1, 1), 10.0))

    assert ca.ledger("TEST", frame).empty


def test_a_large_gap_locates_the_ex_date_ahead_of_the_book_closure(monkeypatch):
    # book closure is reported three sessions after the price actually dropped
    closes = [100.0] * 4 + [76.9] * 6
    frame = _frame(closes)
    monkeypatch.setattr(ca, "_raw_actions", lambda symbol, force=False: _dividend(frame["Date"][7].date(), 30.0))

    ledger = ca.ledger("TEST", frame)

    assert ledger.iloc[0]["ex_date"].date() == frame["Date"][4].date()


def test_a_small_bonus_keeps_the_book_closure_date(monkeypatch):
    frame = _frame([100.0 + index for index in range(10)])
    monkeypatch.setattr(ca, "_raw_actions", lambda symbol, force=False: _dividend(frame["Date"][4].date(), 5.0))

    ledger = ca.ledger("TEST", frame)

    assert ledger.iloc[0]["ex_date"].date() == frame["Date"][4].date()


def _right(book_close: date, ratio: str, issue: float) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "symbol": "TEST",
                "kind": "right",
                "book_close": pd.Timestamp(book_close),
                "ratio": ratio,
                "units": 1_000_000.0,
                "issue_price": issue,
                "detail": ratio,
            }
        ]
    )


def test_right_share_ratio_direction_is_chosen_by_the_gap(monkeypatch):
    # 1 new for 4 held at 100 when the cum price is 200: (200 + 0.25*100)/1.25 = 180
    closes = [200.0] * 5 + [180.0] * 5
    frame = _frame(closes)
    monkeypatch.setattr(ca, "_raw_actions", lambda symbol, force=False: _right(frame["Date"][5].date(), "4:1", 100.0))

    ledger = ca.ledger("TEST", frame)

    assert len(ledger) == 1
    assert ledger.iloc[0]["factor"] == pytest.approx(0.9, abs=1e-6)


def test_a_right_share_with_no_matching_gap_is_skipped(monkeypatch):
    frame = _frame([200.0] * 10)
    monkeypatch.setattr(ca, "_raw_actions", lambda symbol, force=False: _right(frame["Date"][5].date(), "1:2", 100.0))

    assert ca.ledger("TEST", frame).empty


def test_a_failed_lookup_leaves_prices_untouched(monkeypatch):
    import httpx

    frame = _frame([100.0] * 4)

    def boom(symbol, force=False):
        raise httpx.ConnectError("mirror down")

    monkeypatch.setattr(ca, "_raw_actions", boom)

    assert ca.adjusted("TEST", frame)["Close"].tolist() == pytest.approx([100.0] * 4)


class _Table:
    """Stands in for ``sharesansar.post_table`` and records each page request."""

    def __init__(self, rows: int) -> None:
        self.rows = rows
        self.requests: list[dict] = []

    def __call__(self, symbol, url, data):
        self.requests.append(dict(data))
        start, length = int(data["start"]), int(data["length"])
        assert length <= 50, "Sharesansar answers 202 with no rows above fifty"
        universe = [
            {"bonus_share": "5", "cash_dividend": "1", "bookclose_date": "2026-09-30 [Closed]", "year": "2082/2083"}
        ] * self.rows
        chunk = universe[start : start + length]
        return {"recordsTotal": self.rows, "data": chunk}


def test_the_history_table_is_paged_at_fifty_rows(monkeypatch):
    table = _Table(rows=120)
    monkeypatch.setattr(ca.sharesansar, "post_table", table)

    rows = ca._post("NABIL", ca.DIVIDEND_URL)

    assert [request["start"] for request in table.requests] == [0, 50, 100]
    assert len(rows) == 120


def test_a_dividend_row_without_a_closure_date_is_skipped(monkeypatch):
    """NaT.date() is a float: comparing it with a date used to fail every NICA cell."""
    import pandas as pd

    frame = pd.DataFrame(
        {
            "Date": ["2021-12-05", "2021-12-06", "2021-12-07"],
            "High": [1510.0, 1520.0, 1530.0],
            "Low": [1490.0, 1500.0, 1510.0],
            "Close": [1500.0, 1510.0, 1520.0],
            "Volume": [1000, 1100, 1200],
            "Turnover": [1.0, 2.0, 3.0],
            "Trades": [10, 11, 12],
        }
    )
    actions = pd.DataFrame(
        [
            {"symbol": "NICA", "kind": "bonus", "bonus_pct": 10.0,
             "book_close": pd.NaT, "detail": "unknown date"},
        ]
    )
    monkeypatch.setattr(ca, "_raw_actions", lambda symbol, force=False: actions)

    ledger = ca.ledger("NICA", frame)
    assert ledger.empty
