"""The screener's arithmetic: ranking, annual figures and RSI.

The script sits outside the package, so it is loaded from its path; these tests
pin the parts that decide which scrips reach a full multi-agent review.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pandas as pd
import pytest

SCREEN_PATH = Path(__file__).resolve().parents[1] / "scripts" / "nepse_screen.py"


@pytest.fixture(scope="module")
def screen():
    spec = importlib.util.spec_from_file_location("nepse_screen", SCREEN_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_return_measures_the_requested_session_count(screen):
    close = pd.Series([100.0, 110.0, 121.0])
    assert screen._return(close, 2) == pytest.approx(0.21)
    assert math.isnan(screen._return(close, 3))


def test_rsi_reaches_one_hundred_when_nothing_falls(screen):
    close = pd.Series([100.0 + i for i in range(20)])
    assert screen._rsi(close, 14) == 100.0


def test_rsi_is_neutral_for_a_sawtooth(screen):
    close = pd.Series([100.0, 101.0] * 12)
    assert 30 <= screen._rsi(close, 14) <= 70


def _table(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    frame["period_end"] = pd.to_datetime(frame["period_end"])
    return frame


def test_audited_year_derives_eps_from_profit_and_paid_up_capital(screen):
    rows = _table(
        [
            {"period_end": "2026-07-16", "quarter": "Q4", "eps": None,
             "book_value_per_share": 247.28, "net_profit_mn": 7910.0,
             "paid_up_capital_mn": 27060.0},
            {"period_end": "2026-10-17", "quarter": "Q1", "eps": 8.4725,
             "book_value_per_share": 233.90, "net_profit_mn": 2555.10,
             "paid_up_capital_mn": 28409.85},
        ]
    )
    figures = screen._figures_for(rows.sort_values("period_end"))
    assert figures["eps"] == pytest.approx(7910.0 / 27060.0 * 100)
    assert figures["bvps"] == 233.90


def test_a_quarter_without_an_audited_year_annualises_four_times(screen):
    rows = _table(
        [
            {"period_end": "2026-10-17", "quarter": "Q1", "eps": 8.4725,
             "book_value_per_share": 233.90, "net_profit_mn": 2555.10,
             "paid_up_capital_mn": 28409.85},
        ]
    )
    figures = screen._figures_for(rows)
    assert figures["eps"] == pytest.approx(33.89)
    assert figures["bvps"] == 233.90


def test_score_orders_a_stronger_scrip_above_a_weaker_one(screen):
    frame = pd.DataFrame(
        [
            {"symbol": "STRONG", "turnover_20d": 90e6, "ret_1m": 0.10, "ret_3m": 0.30,
             "vol_20d": 15.0, "trend": 0.08, "pe": 12.0, "pb": 1.5},
            {"symbol": "WEAK", "turnover_20d": 10e6, "ret_1m": -0.05, "ret_3m": -0.10,
             "vol_20d": 45.0, "trend": -0.06, "pe": 40.0, "pb": 4.0},
        ]
    )
    scored = screen._score(frame).set_index("symbol")["score"]
    assert scored["STRONG"] > scored["WEAK"]


def _row(symbol: str, pe: float, pb: float, **overrides) -> dict:
    row = {"symbol": symbol, "turnover_20d": 50e6, "ret_1m": 0.02, "ret_3m": 0.05,
           "vol_20d": 20.0, "trend": 0.01, "pe": pe, "pb": pb}
    row.update(overrides)
    return row


def test_valuation_is_dropped_when_too_few_peers_have_figures(screen):
    frame = pd.DataFrame([_row("CHEAP", 10.0, 1.2), _row("UNKNOWN", math.nan, math.nan)])
    scored = screen._score(frame).set_index("symbol")["score"]
    assert scored["UNKNOWN"] == pytest.approx(scored["CHEAP"])


def test_cheap_scrips_outrank_expensive_ones_once_the_pool_is_wide_enough(screen):
    frame = pd.DataFrame(
        [_row(f"P{i}", 10.0 + 5 * i, 1.0 + 0.5 * i) for i in range(screen.MIN_VALUATION_PEERS)]
    )
    scored = screen._score(frame).set_index("symbol")["score"]
    assert scored["P0"] > scored["P4"]
