"""Indicators whose window the available history cannot fill.

stockstats averages whatever rows it is given, so a "200-day" average computed
on 159 sessions is a different statistic wearing the same label - the same
failure mode as a stale price bar: a number that looks authoritative and
measures something else.
"""

from __future__ import annotations

import pandas as pd
import pytest

from tradingagents.dataflows.indicator_window import (
    InsufficientHistory,
    indicator_values,
    required_sessions,
)
from tradingagents.dataflows.snapshot import render_market_snapshot


def _frame(sessions: int) -> pd.DataFrame:
    days = pd.bdate_range("2026-01-01", periods=sessions)
    return pd.DataFrame(
        {
            "Date": days,
            "High": [101.0] * sessions,
            "Low": [99.0] * sessions,
            "Close": [100.0 + index for index in range(sessions)],
            "Volume": [1000] * sessions,
            "Turnover": [100_000.0] * sessions,
            "Trades": [10] * sessions,
        }
    )


def test_a_200_day_average_refuses_a_shorter_history():
    with pytest.raises(InsufficientHistory) as caught:
        indicator_values(_frame(159), "close_200_sma")

    assert caught.value.available == 159
    assert caught.value.required == 200
    assert "needs 200 sessions" in str(caught.value)


def test_every_supported_indicator_declares_its_window():
    from tradingagents.dataflows.indicator_window import INDICATOR_DESCRIPTIONS, REQUIRED_SESSIONS

    assert set(REQUIRED_SESSIONS) == set(INDICATOR_DESCRIPTIONS)
    assert required_sessions("close_200_sma") == 200


def test_a_long_enough_history_still_computes():
    values = indicator_values(_frame(210), "close_200_sma")

    assert values, "a full window must produce values"
    assert len(values) >= 10


def test_the_snapshot_names_the_shortfall_instead_of_printing_a_wrong_average():
    text = render_market_snapshot("GHL", "2026-08-03", _frame(159)[["Date", "High", "Low", "Close", "Volume"]])

    assert "close_200_sma | N/A (needs 200 sessions, 159 available)" in text
    assert "close_50_sma |" in text and "N/A (needs" not in text.split("close_50_sma")[1].split("|")[1]
