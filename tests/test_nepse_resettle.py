"""Re-settling stored cells: the arithmetic that scores a finished run."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from scripts import nepse_resettle as resettle


def _cell(tmp_path: Path, run: str, symbol: str, trade_date: str, rating: str) -> None:
    path = tmp_path / "backtest" / run / symbol / "TradingAgentsStrategy_logs" / f"full_states_log_{trade_date}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"company_of_interest": symbol, "trade_date": trade_date, "final_rating": rating}),
        encoding="utf-8",
    )


def test_cells_are_discovered_per_run_and_skip_malformed_logs(tmp_path):
    _cell(tmp_path, "phase5c", "NABIL", "2026-10-26", "Hold")
    _cell(tmp_path, "phase5c", "GHL", "2026-10-26", "Overweight")
    broken = tmp_path / "backtest" / "phase5c" / "LSL" / "TradingAgentsStrategy_logs" / "full_states_log_x.json"
    broken.parent.mkdir(parents=True, exist_ok=True)
    broken.write_text("{not json", encoding="utf-8")

    cells = resettle.load_cells(tmp_path, ["phase5c"])

    assert {(cell.symbol, cell.rating) for cell in cells} == {("NABIL", "Hold"), ("GHL", "Overweight")}


def test_direction_reads_the_rating_as_the_claim_it_makes():
    assert resettle._direction("Buy") == 1
    assert resettle._direction("Overweight") == 1
    assert resettle._direction("Sell") == -1
    assert resettle._direction("Underweight") == -1
    assert resettle._direction("Hold") == 0


def test_a_bearish_call_that_beat_the_index_scores_as_a_miss():
    cell = resettle.Cell("phase5c", "GHL", "2026-08-03", "Underweight", Path("log.json"))
    text = resettle.report([resettle.Scored(cell, 0.10, 0.12, "2026-09-02")], 21)

    assert "bearish (Sell/Underweight): n=1 mean alpha +12.00% | 0/1 correct (0%)" in text
    assert "mean signed alpha -12.00%" in text


def test_an_unsettled_cell_is_counted_as_unsettled_not_as_a_loss():
    cell = resettle.Cell("phase5c", "GHL", "2026-08-03", "Overweight", Path("log.json"))
    text = resettle.report([resettle.Scored(cell, None, None, "unsettled")], 21)

    assert "0/1 settled" in text
    assert "mean alpha" not in text


def test_returns_are_measured_between_sessions_not_calendar_days():
    series = pd.Series(
        [100.0, 101.0, 102.0, 110.0, 120.0],
        index=pd.to_datetime(["2026-08-03", "2026-08-04", "2026-08-05", "2026-08-06", "2026-08-07"]),
    )

    move = resettle._return(series, "2026-08-03", 4)

    assert move == (pytest.approx(0.20), "2026-08-07")


def test_a_window_that_ends_before_the_horizon_stays_unsettled():
    series = pd.Series([100.0, 101.0], index=pd.to_datetime(["2026-08-03", "2026-08-04"]))

    assert resettle._return(series, "2026-08-03", 5) is None
