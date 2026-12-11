"""Vendor-neutral verified market snapshot.

The market analyst is an LLM that can confabulate exact numbers — citing a
price, a Bollinger band or a "historically validated bounce" that the
underlying data doesn't support (#830). Each vendor supplies the raw daily
rows; the deterministic table is rendered here so every market's snapshot
reads the same and the analyst is told to treat it as the source of truth.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import pandas as pd
from stockstats import wrap

from tradingagents.dataflows.closes import configured_core_vendor
from tradingagents.dataflows.indicator_window import required_sessions
from tradingagents.dataflows.prices import price_text

# A fixed, common indicator set so the snapshot is the same shape every run.
DEFAULT_SNAPSHOT_INDICATORS: tuple[str, ...] = (
    "close_10_ema", "close_50_sma", "close_200_sma",
    "rsi", "boll", "boll_ub", "boll_lb",
    "macd", "macds", "macdh", "atr",
)

DEFAULT_FIELDS: tuple[str, ...] = ("Open", "High", "Low", "Close", "Volume")


def _fmt(value) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int,)):
        return str(value)
    if isinstance(value, float):
        return price_text(value)
    return str(value)


def render_market_snapshot(
    symbol: str,
    as_of_date: str,
    frame: pd.DataFrame,
    look_back_days: int = 30,
    indicators: Iterable[str] | None = None,
    fields: Sequence[str] = DEFAULT_FIELDS,
    notes: Sequence[str] = (),
) -> str:
    """Render a ground-truth snapshot: latest row, indicators, recent closes.

    ``frame`` holds date-sorted daily rows with the columns named in
    ``fields`` plus ``Close``; it must already be cut at ``as_of_date``.
    """
    df = frame.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date")
    if df.empty:
        raise ValueError(f"no rows to render a snapshot for {symbol}")

    # stockstats `wrap()` lowercases columns and adds indicator columns; read
    # raw prices from `df`, indicators from `stock_df`.
    stock_df = wrap(df.copy())
    selected = tuple(indicators or DEFAULT_SNAPSHOT_INDICATORS)
    available = len(df)
    indicator_values: dict[str, str] = {}
    for name in selected:
        required = required_sessions(name)
        if available < required:
            indicator_values[name] = f"N/A (needs {required} sessions, {available} available)"
            continue
        try:
            stock_df[name]  # triggers stockstats calculation
            indicator_values[name] = _fmt(stock_df.iloc[-1][name])
        except Exception as exc:  # noqa: BLE001 — one bad indicator shouldn't sink the snapshot
            indicator_values[name] = f"N/A ({type(exc).__name__})"

    latest = df.iloc[-1]
    window = max(1, min(int(look_back_days), 30))
    recent = df.tail(window)

    lines = [
        f"## Verified market data snapshot for {symbol.upper()}",
        "",
        f"- Requested analysis date: {as_of_date}",
        f"- Latest trading row used: {_fmt(latest['Date'])}",
        "- Rows after the requested analysis date are excluded before verification.",
        "",
        "### Latest verified OHLCV row",
        "",
        "| Field | Value |",
        "|---|---:|",
    ]
    for field in fields:
        lines.append(f"| {field} | {_fmt(latest.get(field))} |")
    if notes:
        lines += ["", *[f"- {note}" for note in notes]]

    lines += ["", "### Verified technical indicators (latest row)", "",
              "| Indicator | Value |", "|---|---:|"]
    for name, value in indicator_values.items():
        lines.append(f"| {name} | {value} |")

    lines += ["", f"### Recent verified closes (last {len(recent)} rows)", "",
              "| Date | Close |", "|---|---:|"]
    for _, row in recent.iterrows():
        lines.append(f"| {_fmt(row['Date'])} | {_fmt(row.get('Close'))} |")

    lines += [
        "",
        "Use this snapshot as the source of truth for exact OHLCV, price-level, "
        "and indicator-value claims. If another tool output conflicts with it, "
        "flag the discrepancy rather than inventing a reconciled number. Do not "
        "claim historical validation, support/resistance bounces, or exact "
        "percentage moves unless directly supported by tool output with concrete "
        "dates and prices.",
    ]
    return "\n".join(lines)


def build_verified_market_snapshot(
    symbol: str,
    as_of_date: str,
    look_back_days: int = 30,
    indicators: Iterable[str] | None = None,
) -> str:
    """The snapshot for the configured price vendor."""
    if configured_core_vendor() == "nepse":
        from tradingagents.dataflows.vendors.nepse.snapshot import (
            build_verified_market_snapshot as nepse_snapshot,
        )

        return nepse_snapshot(symbol, as_of_date, look_back_days, indicators)

    from tradingagents.dataflows.vendors.yahoo.snapshot import (
        build_verified_market_snapshot as yahoo_snapshot,
    )

    return yahoo_snapshot(symbol, as_of_date, look_back_days, indicators)


__all__ = [
    "DEFAULT_FIELDS",
    "DEFAULT_SNAPSHOT_INDICATORS",
    "build_verified_market_snapshot",
    "render_market_snapshot",
]
