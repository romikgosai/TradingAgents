"""Technical indicators over NEPSE price history."""

from __future__ import annotations

from datetime import datetime, timedelta

from tradingagents.dataflows.indicator_window import (
    INDICATOR_DESCRIPTIONS,
    InsufficientHistory,
    format_indicator_window,
    indicator_values,
    require_indicator,
)
from tradingagents.dataflows.vendors.nepse.client import get_client
from tradingagents.dataflows.vendors.nepse.ohlcv import load_ohlcv


def get_stock_stats_indicators_window(
    symbol: str,
    indicator: str,
    as_of_date: str,
    look_back_days: int,
) -> str:
    """One indicator over a look-back window, in the shared agent-facing format.

    A fresh install holds about twelve months of sessions, so long averages
    (the 200-day SMA especially) are only defined near the end of the window;
    earlier days read as non-trading days until the cache has accumulated.
    """
    key = require_indicator(indicator)
    frame = load_ohlcv(symbol, as_of_date)

    as_of = datetime.strptime(as_of_date, "%Y-%m-%d")
    before = as_of - timedelta(days=look_back_days)
    try:
        values = indicator_values(frame, key)
    except InsufficientHistory as exc:
        return (
            f"## {key} values from {before:%Y-%m-%d} to {as_of:%Y-%m-%d}:\n\n"
            f"N/A: {exc}. The exchange serves roughly one year of daily history, so this "
            "average only becomes available once enough sessions have accumulated.\n\n"
            f"{INDICATOR_DESCRIPTIONS[key]}"
        )
    return format_indicator_window(key, before, as_of, values)


def turnover_leaders(limit: int | None = None) -> list[dict]:
    """The session's scrips ranked by turnover, straight from the exchange.

    Despite the endpoint name this is the whole ranked list (about 350 rows),
    not a top ten. Each row is ``{"symbol", "security_id", "name", "turnover",
    "close"}``; turnover is in NPR.
    """
    rows = get_client().request_json("/api/nots/top-ten/turnover") or []
    leaders = []
    for row in rows:
        symbol = str(row.get("symbol") or "").strip().upper()
        turnover = _number(row.get("turnover"))
        if not symbol or turnover is None:
            continue
        leaders.append(
            {
                "symbol": symbol,
                "security_id": _integer(row.get("securityId")),
                "name": str(row.get("securityName") or "").strip(),
                "turnover": turnover,
                "close": _number(row.get("closingPrice")),
            }
        )
    leaders.sort(key=lambda item: item["turnover"], reverse=True)
    return leaders if limit is None else leaders[:limit]


def _number(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if number != number else number  # NaN


def _integer(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


__all__ = ["get_stock_stats_indicators_window", "turnover_leaders"]
