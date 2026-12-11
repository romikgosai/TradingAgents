"""Re-score stored analysis cells at several holding horizons.

Every backtest cell is an LLM run that already happened; the settlement that
follows it is pure arithmetic on prices. The runner settles each cell once, at
``--holding-days`` (5 by default), which scores a thesis the reports describe in
weeks over a single trading week. This script re-reads the stored logs and
re-settles them at any horizon, so a horizon question never costs another
13-minute run per cell.

    .venv/bin/python scripts/nepse_resettle.py --runs phase5b,phase5c --horizons 5,10,21

Ratings are directional claims: Buy/Overweight expect the scrip to beat the
NEPSE Index, Sell/Underweight expect it to lag, Hold claims nothing and is
scored separately rather than counted as a miss.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from tradingagents.dataflows.vendors.nepse import index, ohlcv

DEFAULT_RESULTS_DIR = Path("/tmp/opencode/nepse_results")
BULLISH = {"Buy", "Overweight"}
BEARISH = {"Sell", "Underweight"}


@dataclass
class Cell:
    run: str
    symbol: str
    trade_date: str
    rating: str
    log_path: Path


@dataclass
class Scored:
    cell: Cell
    raw: float | None
    alpha: float | None
    resolution: str


def _direction(rating: str) -> int:
    if rating in BULLISH:
        return 1
    if rating in BEARISH:
        return -1
    return 0


def load_cells(results_dir: Path, runs: list[str]) -> list[Cell]:
    cells: list[Cell] = []
    for run in runs:
        for path in sorted((results_dir / "backtest" / run).glob("*/TradingAgentsStrategy_logs/*.json")):
            try:
                state = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            symbol = state.get("company_of_interest")
            trade_date = state.get("trade_date")
            rating = state.get("final_rating")
            if symbol and trade_date and rating:
                cells.append(Cell(run, symbol, trade_date, rating, path))
    return cells


def _closes(ticker: str, first: str) -> pd.Series:
    frame = ohlcv.load_ohlcv(ticker, pd.Timestamp.today().date().isoformat())
    series = frame.set_index("Date")["Close"]
    return series[series.index >= pd.Timestamp(first)]


def _return(series: pd.Series, start: str, sessions: int) -> tuple[float, str] | None:
    window = series[series.index >= pd.Timestamp(start)]
    if len(window) <= sessions:
        return None
    begin = window.iloc[0]
    end = window.iloc[sessions]
    if not begin:
        return None
    return float(end / begin - 1.0), window.index[sessions].date().isoformat()


def score(cell: Cell, sessions: int) -> Scored:
    symbol_series = _closes(cell.symbol, cell.trade_date)
    bench_series = index.get_closes("NEPSE", cell.trade_date, (pd.Timestamp(cell.trade_date) + pd.Timedelta(days=sessions * 3 + 30)).date().isoformat())
    symbol_move = _return(symbol_series, cell.trade_date, sessions)
    bench_move = _return(bench_series, cell.trade_date, sessions)
    if symbol_move is None or bench_move is None:
        return Scored(cell, None, None, "unsettled")
    raw, resolution = symbol_move
    return Scored(cell, raw, raw - bench_move[0], resolution)


def report(scored: list[Scored], sessions: int) -> str:
    settled = [row for row in scored if row.alpha is not None]
    lines = [f"## {sessions}-session horizon ({len(settled)}/{len(scored)} settled)"]
    by_direction: dict[int, list[Scored]] = {1: [], 0: [], -1: []}
    for row in settled:
        by_direction[_direction(row.cell.rating)].append(row)
    labels = {1: "bullish (Buy/Overweight)", 0: "Hold (no claim)", -1: "bearish (Sell/Underweight)"}
    for direction, rows in by_direction.items():
        if not rows:
            continue
        alphas = [row.alpha for row in rows]
        hit = sum(1 for a in alphas if (a > 0) == (direction > 0)) if direction else sum(1 for a in alphas if a > 0)
        mean = sum(alphas) / len(alphas)
        suffix = "positive" if direction == 0 else "correct"
        lines.append(
            f"- {labels[direction]}: n={len(rows)} mean alpha {mean:+.2%} | "
            f"{hit}/{len(rows)} {suffix} ({hit / len(rows):.0%})"
        )
    directional = [row for row in settled if _direction(row.cell.rating)]
    if directional:
        weighted = sum(row.alpha * _direction(row.cell.rating) for row in directional) / len(directional)
        lines.append(f"- directional calls: n={len(directional)} mean signed alpha {weighted:+.2%}")
    lines.append("| date | symbol | rating | raw | alpha | resolved |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for row in settled:
        lines.append(
            f"| {row.cell.trade_date} | {row.cell.symbol} | {row.cell.rating} | "
            f"{row.raw:+.2%} | {row.alpha:+.2%} | {row.resolution} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", default="phase5b,phase5c", help="comma-separated run ids under results/backtest")
    parser.add_argument("--horizons", default="5,10,21", help="comma-separated holding periods in sessions")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--csv", type=Path, help="write the per-cell rows to this CSV")
    args = parser.parse_args()

    runs = [run.strip() for run in args.runs.split(",") if run.strip()]
    cells = load_cells(args.results_dir, runs)
    if not cells:
        raise SystemExit(f"no stored cells found for {runs} under {args.results_dir}/backtest")
    print(f"{len(cells)} stored cells from {', '.join(runs)}\n")

    rows: list[dict[str, object]] = []
    for sessions in (int(item) for item in args.horizons.split(",")):
        scored = [score(cell, sessions) for cell in cells]
        print(report(scored, sessions))
        print()
        for row in scored:
            if row.alpha is None:
                continue
            rows.append(
                {
                    "run": row.cell.run,
                    "horizon": sessions,
                    "date": row.cell.trade_date,
                    "symbol": row.cell.symbol,
                    "rating": row.cell.rating,
                    "raw": row.raw,
                    "alpha": row.alpha,
                    "resolved": row.resolution,
                }
            )
    if args.csv:
        pd.DataFrame(rows).to_csv(args.csv, index=False)
        print(f"wrote {len(rows)} rows to {args.csv}")


if __name__ == "__main__":
    main()
