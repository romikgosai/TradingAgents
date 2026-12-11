#!/usr/bin/env python
"""Rank NEPSE scrips down to a shortlist worth a full multi-agent review.

NEPSE lists ~270 scrips but only 40-60 trade enough to enter or exit without
moving the price, and a full TradingAgents run costs real tokens. This screen
does the cheap part: take the session's turnover ranking, measure each scrip's
liquidity, trend, volatility and valuation, rank the survivors, and print a
shortlist.

    .venv/bin/python scripts/nepse_screen.py
    .venv/bin/python scripts/nepse_screen.py --as-of 2026-11-27 --top 10
    .venv/bin/python scripts/nepse_screen.py --min-turnover 10000000 --csv /tmp/screen.csv

The scores are relative to the pool that day, so a score of 70 means "better
than 70% of the liquid pool on the blended metrics", not "buy". Run the full
graph on the shortlist and let it decide.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from tradingagents.dataflows.config import set_config
from tradingagents.dataflows.vendors.nepse import fundamentals, ohlcv
from tradingagents.dataflows.vendors.nepse.client import session_date
from tradingagents.dataflows.vendors.nepse.market import turnover_leaders

# A scrip needs this much daily turnover to absorb a normal retail position
# without moving the price; the default is deliberately the retail floor.
DEFAULT_MIN_TURNOVER = 5_000_000.0
DEFAULT_POOL = 60
DEFAULT_TOP = 15
MIN_VALUATION_PEERS = 5

# Weights on the percentile ranks, chosen so a scrip must have both a trend and
# a tradable book to score well; valuation is a tie-breaker, not the thesis.
WEIGHTS = {
    "ret_3m": 0.25,
    "ret_1m": 0.15,
    "liquidity": 0.20,
    "trend": 0.15,
    "calm": 0.10,
    "value": 0.15,
}

COLUMNS = [
    "rank",
    "symbol",
    "name",
    "close",
    "turnover_20d",
    "ret_1m",
    "ret_3m",
    "rsi14",
    "vol_20d",
    "off_high",
    "pe",
    "pb",
    "score",
]


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    set_config({})

    as_of = args.as_of or session_date()
    leaders = turnover_leaders()
    pool = [row for row in leaders if row["turnover"] >= args.min_turnover][: args.pool]
    if not pool:
        print(
            f"No scrip traded at least NPR {args.min_turnover:,.0f} on {as_of}. "
            "Lower --min-turnover or check that a session has been published.",
            file=sys.stderr,
        )
        return 1

    yearly = _yearly_figures()
    rows = []
    for leader in pool:
        metrics = _metrics(leader["symbol"], as_of)
        if metrics is None:
            continue
        metrics.update(_valuation(leader["symbol"], leader["close"], yearly))
        metrics["symbol"] = leader["symbol"]
        metrics["name"] = leader["name"]
        rows.append(metrics)

    if not rows:
        print(f"No price history available for the pool on {as_of}.", file=sys.stderr)
        return 1

    frame = pd.DataFrame(rows)
    frame = _score(frame)
    frame = frame.sort_values("score", ascending=False).head(args.top)
    frame.insert(0, "rank", range(1, len(frame) + 1))
    frame = frame[COLUMNS]

    if args.csv:
        destination = Path(args.csv).expanduser()
        destination.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(destination, index=False)
        print(f"Wrote {len(frame)} rows to {destination}", file=sys.stderr)

    _print(frame, as_of, len(pool))
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--as-of", help="analysis date (YYYY-MM-DD); defaults to the latest published session")
    parser.add_argument("--pool", type=int, default=DEFAULT_POOL, help="how many of the most-traded scrips to measure")
    parser.add_argument("--top", type=int, default=DEFAULT_TOP, help="how many to print")
    parser.add_argument(
        "--min-turnover",
        type=float,
        default=DEFAULT_MIN_TURNOVER,
        help="session turnover floor in NPR (default %(default)s)",
    )
    parser.add_argument("--csv", help="also write the shortlist to this CSV path")
    return parser.parse_args(argv)


def _metrics(symbol: str, as_of: str) -> dict | None:
    """Liquidity, trend, volatility and momentum from the stored daily history."""
    try:
        frame = ohlcv.load_ohlcv(symbol, as_of)
    except Exception:  # a thin scrip with no usable history is simply skipped
        return None
    if frame.empty or len(frame) < 21:
        return None

    close = frame["Close"].astype(float)
    last = close.iloc[-1]
    if not last > 0:
        return None

    turnover = frame["Turnover"].astype(float) if "Turnover" in frame else pd.Series(dtype=float)
    sma50 = close.tail(50).mean() if len(close) >= 50 else math.nan
    high = frame["High"].astype(float).tail(252).max()

    return {
        "close": last,
        "turnover_20d": float(turnover.tail(20).median()) if not turnover.empty else math.nan,
        "ret_1m": _return(close, 21),
        "ret_3m": _return(close, 63),
        "rsi14": _rsi(close, 14),
        "vol_20d": float(close.pct_change().tail(20).std() * math.sqrt(252) * 100),
        "trend": last / sma50 - 1 if sma50 == sma50 else math.nan,
        "off_high": last / high - 1 if high and high == high else math.nan,
    }


def _return(close: pd.Series, sessions: int) -> float:
    if len(close) <= sessions:
        return math.nan
    return float(close.iloc[-1] / close.iloc[-1 - sessions] - 1)


def _rsi(close: pd.Series, window: int) -> float:
    """Wilder's RSI, the same 14-session reading the analyst tools report."""
    delta = close.diff().dropna()
    if len(delta) < window:
        return math.nan
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False).mean()
    if avg_loss.iloc[-1] == 0:
        return 100.0
    rs = avg_gain.iloc[-1] / avg_loss.iloc[-1]
    return float(100 - 100 / (1 + rs))


def _yearly_figures() -> dict[str, dict]:
    """Latest audited EPS/BVPS per symbol from the hand-maintained table.

    Audited annual figures are used, never an annualised quarter: NEPSE quarter
    reports are noisy and recoveries distort them.
    """
    table = fundamentals.load_table()
    figures: dict[str, dict] = {}
    if table.empty:
        return figures
    table = table.copy()
    table["symbol"] = table["symbol"].astype(str).str.upper()
    table["period_end"] = pd.to_datetime(table["period_end"], errors="coerce")
    table = table.dropna(subset=["period_end"]).sort_values("period_end")
    for symbol, rows in table.groupby("symbol"):
        figures[symbol] = _figures_for(rows)
    return figures


def _figures_for(rows: pd.DataFrame) -> dict:
    """One symbol's EPS and book value: audited year first, quarter second.

    A Q4 row holds the audited full year. Its ``eps`` cell is left blank
    upstream because the quarterly vendor multiplies whatever it finds there by
    four; the audited figure is therefore derived from net profit and paid-up
    capital (both in NPR millions, face value NPR 100 a share).
    """
    latest = rows.iloc[-1]
    bvps = _float(latest.get("book_value_per_share"))
    annual = rows[rows["quarter"].astype(str).str.upper() == "Q4"]
    if not annual.empty:
        audited = annual.iloc[-1]
        eps = _float(audited.get("eps"))
        if eps is None:
            profit = _float(audited.get("net_profit_mn"))
            paid_up = _float(audited.get("paid_up_capital_mn"))
            eps = profit / paid_up * 100 if profit and paid_up else math.nan
        return {"eps": eps, "bvps": bvps}

    quarter_eps = _float(latest.get("eps"))
    return {
        "eps": quarter_eps * 4 if quarter_eps else math.nan,
        "bvps": bvps,
    }


def _valuation(symbol: str, close: float, yearly: dict[str, dict]) -> dict:
    figures = yearly.get(symbol, {})
    eps = figures.get("eps")
    bvps = figures.get("bvps")
    pe = close / eps if eps and eps > 0 else math.nan
    pb = close / bvps if bvps and bvps > 0 else math.nan
    return {"pe": pe, "pb": pb}


def _score(frame: pd.DataFrame) -> pd.DataFrame:
    """Blend percentile ranks; NaN metrics contribute nothing rather than zero."""
    frame = frame.copy()
    frame["liquidity"] = frame["turnover_20d"]
    frame["calm"] = -frame["vol_20d"]
    frame["value"] = _valuation_rank(frame)

    total = pd.Series(0.0, index=frame.index)
    available = pd.Series(0.0, index=frame.index)
    for metric, weight in WEIGHTS.items():
        ranks = frame[metric].rank(pct=True)
        total += ranks.fillna(0.0) * weight
        available += ranks.notna().astype(float) * weight
    frame["score"] = (total / available.replace(0.0, math.nan)).fillna(0.0) * 100
    return frame


def _valuation_rank(frame: pd.DataFrame) -> pd.Series:
    """Cheapness percentile, or nothing at all when too few peers have figures.

    Only a handful of NEPSE scrips have audited figures on file, and a
    percentile over one or two observations is noise. Below the peer floor the
    metric is dropped and its weight is redistributed, rather than paying the
    one known scrip a fake "worst in pool" rank.
    """
    peers = int(frame[["pe", "pb"]].notna().sum().min())
    if peers < MIN_VALUATION_PEERS:
        return pd.Series(math.nan, index=frame.index)
    ranks = pd.concat(
        [frame["pe"].rank(pct=True), frame["pb"].rank(pct=True)], axis=1
    ).mean(axis=1, skipna=True)
    return 1 - ranks


def _print(frame: pd.DataFrame, as_of: str, pool_size: int) -> None:
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    print(f"# NEPSE shortlist for {as_of}")
    print(f"# pool: {pool_size} most-traded scrips above the turnover floor; {len(frame)} shown")
    print(f"# generated {generated}; scores are relative to the pool, not a recommendation")
    print()
    display = frame.copy()
    display["close"] = display["close"].map(lambda v: f"{v:,.2f}")
    display["turnover_20d"] = display["turnover_20d"].map(lambda v: "" if v != v else f"{v / 1e6:,.1f}M")
    for column in ("ret_1m", "ret_3m", "trend", "off_high"):
        if column in display:
            display[column] = display[column].map(lambda v: "" if v != v else f"{v * 100:+.1f}%")
    display["rsi14"] = display["rsi14"].map(lambda v: "" if v != v else f"{v:.0f}")
    display["vol_20d"] = display["vol_20d"].map(lambda v: "" if v != v else f"{v:.0f}%")
    display["pe"] = display["pe"].map(lambda v: "" if v != v else f"{v:.1f}")
    display["pb"] = display["pb"].map(lambda v: "" if v != v else f"{v:.2f}")
    display["score"] = display["score"].map(lambda v: f"{v:.0f}")
    display["name"] = display["name"].str.slice(0, 28)
    print(display.to_string(index=False))
    print()
    print("Vol is annualised 20-session close-to-close. Turnover is the 20-session")
    print("median in NPR. P/E and P/B use audited annual EPS/BVPS where the table")
    print("has them; blanks mean no audited figures on file.")


def _float(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if number != number else number


if __name__ == "__main__":
    raise SystemExit(main())
