#!/usr/bin/env python
"""Score the multi-agent ratings over a grid of NEPSE sessions.

One run gives one opinion; this runs the same graph over many (ticker, date)
cells and reads the aggregate from the memory log, where every cell is settled
against the NEPSE Index. It evaluates decisions - it is not a portfolio
simulator - so cells are independent and no orders are modelled.

    .venv/bin/python scripts/nepse_backtest.py --screen --start 2026-06-01 --every 14
    .venv/bin/python scripts/nepse_backtest.py --tickers NABIL,GBIME,NICA \\
        --start 2026-07-01 --end 2026-11-14 --every 21

Each cell is a full analyst + debate run, so cost scales with tickers x dates.
The run is resumable: cells already in the run's memory log are skipped, and a
re-run with the same --run-id continues where it stopped.

Text coverage is the weak side of an old cell: Google News keeps only the recent
weeks of results, so a date from months ago is scored mostly on price and
fundamentals, and broker flow is withheld for any date before the latest
session (see the sentiment analyst's look-ahead guard).
"""

from __future__ import annotations

import argparse
import copy
import logging
import sys
from datetime import datetime, timedelta

from tradingagents.backtest import iter_grid, run_backtest, summarize
from tradingagents.dataflows.config import set_config
from tradingagents.dataflows.vendors.nepse.client import session_date
from tradingagents.default_config import DEFAULT_CONFIG

# A settled cell needs the holding window to have closed after its analysis
# date, so the default end leaves room for it.
DEFAULT_HOLDING_DAYS = 5


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    set_config({})

    last_session = args.end or session_date()
    if not last_session:
        print("No published NEPSE session; cannot choose a backtest end date.", file=sys.stderr)
        return 1

    dates = iter_grid(args.start, last_session, args.every)
    if not dates:
        print(f"No analysis dates between {args.start} and {last_session}.", file=sys.stderr)
        return 1

    tickers = _tickers(args)
    if not tickers:
        print("No tickers selected; pass --tickers or --screen.", file=sys.stderr)
        return 1

    config = _config(args)
    print(
        f"Backtesting {len(tickers)} scrip(s) x {len(dates)} date(s) = "
        f"{len(tickers) * len(dates)} cells on {args.provider}/{args.deep_think} "
        f"(quick: {args.quick_think}), benchmark {config['nepse_benchmark']}."
    )
    print(f"Analysis dates: {dates[0]} .. {dates[-1]} every {args.every} day(s).")

    planned = [(ticker, date) for ticker in tickers for date in dates]
    available = {ticker: _priced_dates(ticker, dates) for ticker in tickers}
    for ticker in tickers:
        missing = [date for date in dates if date not in available[ticker]]
        if missing:
            first = available[ticker][0] if available[ticker] else None
            print(
                f"{ticker}: skipping {len(missing)} date(s) before its first quote "
                f"({first or 'no history'}): {', '.join(missing)}",
                flush=True,
            )
    planned = [(ticker, date) for ticker in tickers for date in available[ticker]]
    print(f"{len(planned)} of {len(tickers) * len(dates)} cells have prices to score.")

    results = [
        run_backtest(
            [ticker],
            available[ticker],
            config,
            run_id=args.run_id,
            progress=lambda done, total, tk, date: print(
                f"[{tk}] [{done}/{total}] {date}", flush=True
            ),
        )
        for ticker in tickers
        if available[ticker]
    ]
    if not results:
        print("No scrip had prices in this window; nothing to score.", file=sys.stderr)
        return 1

    cells_run = sum(r.cells_run for r in results)
    skipped = sum(r.skipped for r in results)
    failures = [f for r in results for f in r.failures]
    settlement_failures = [f for r in results for f in r.settlement_failures]
    log_path = results[0].log_path

    print(f"\nRun {results[0].run_id}: {cells_run} cells run, {skipped} skipped")
    print(f"Memory log: {log_path}")
    if failures:
        print(f"\nFailed cells ({len(failures)}):")
        for ticker, date, reason in failures[:20]:
            print(f"- {ticker} {date}: {reason}")
        if len(failures) > 20:
            print(f"- ... and {len(failures) - 20} more")
    if settlement_failures:
        print(f"\nUnsettled ({len(settlement_failures)}):")
        for ticker, reason in settlement_failures[:20]:
            print(f"- {ticker}: {reason}")

    if not log_path.exists():
        print("\nNo memory log was written: every cell failed.", file=sys.stderr)
        return 1
    print("\n" + summarize(log_path).render())
    return 0


def _priced_dates(ticker: str, dates: list[str]) -> list[str]:
    """Drop dates the scrip did not trade yet.

    A listing date is a hard floor: before it there is no price, so the market
    analyst has nothing to read and the graph still returns a rating - a Hold
    scored against a benchmark is noise, not evidence.
    """
    from tradingagents.dataflows.errors import NoMarketDataError
    from tradingagents.dataflows.vendors.nepse.ohlcv import load_ohlcv

    try:
        frame = load_ohlcv(ticker, dates[-1])
    except NoMarketDataError:
        return []
    first = str(frame["Date"].min())[:10]
    return [date for date in dates if date >= first]


def _tickers(args) -> list[str]:
    if args.tickers:
        return [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    if not args.screen:
        return []

    import pandas as pd

    from scripts.nepse_screen import (
        DEFAULT_MIN_TURNOVER,
        DEFAULT_POOL,
        _metrics,
        _score,
        _valuation,
        _yearly_figures,
    )
    from tradingagents.dataflows.vendors.nepse.market import turnover_leaders

    as_of = args.end or session_date()
    leaders = turnover_leaders()
    pool = [row for row in leaders if row["turnover"] >= DEFAULT_MIN_TURNOVER][:DEFAULT_POOL]
    yearly = _yearly_figures()
    rows = []
    for leader in pool:
        metrics = _metrics(leader["symbol"], as_of)
        if metrics is None:
            continue
        metrics.update(_valuation(leader["symbol"], leader["close"], yearly))
        rows.append(metrics)
    if not rows:
        return []
    ranked = _score(pd.DataFrame(rows)).sort_values("score", ascending=False)
    chosen = ranked.head(args.screen)
    print("Screened on " + as_of + ": " + ", ".join(chosen["symbol"].tolist()))
    return chosen["symbol"].tolist()


def _config(args) -> dict:
    config = copy.deepcopy(DEFAULT_CONFIG)
    config.update(
        {
            "llm_provider": args.provider,
            "deep_think_llm": args.deep_think,
            "quick_think_llm": args.quick_think,
            "max_debate_rounds": args.debate_rounds,
            "max_risk_discuss_rounds": args.risk_rounds,
            "holding_period_days": args.holding_days,
        }
    )
    if args.results_dir:
        config["results_dir"] = args.results_dir
    return config


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", required=True, help="first analysis date, YYYY-MM-DD")
    parser.add_argument("--end", help="last analysis date (default: the last published session)")
    parser.add_argument("--every", type=int, default=7, help="days between analysis dates")
    parser.add_argument("--tickers", help="comma-separated NEPSE symbols")
    parser.add_argument(
        "--screen", type=int, default=0, metavar="N",
        help="take the top N names from the screener instead of --tickers",
    )
    parser.add_argument("--provider", default="opencode")
    parser.add_argument("--deep-think", default="deepseek-v4.1-flash")
    parser.add_argument("--quick-think", default="deepseek-v4.1-flash")
    parser.add_argument("--debate-rounds", type=int, default=1)
    parser.add_argument("--risk-rounds", type=int, default=1)
    parser.add_argument("--holding-days", type=int, default=DEFAULT_HOLDING_DAYS)
    parser.add_argument("--run-id", help="continue an earlier run with this id")
    parser.add_argument("--results-dir", help="where run logs live (default: config results dir)")
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
