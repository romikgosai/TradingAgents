"""Vendor-neutral daily closing prices.

The memory log settles a decision by comparing the stock's return with a
benchmark, and it used to import the Yahoo implementation directly. That made
the settlement maths vendor-specific in a way the rest of the data layer is not.
Callers now ask here and get whichever vendor produced the rest of the analysis,
so a NEPSE run settles against the NEPSE Index rather than a US ETF.
"""

from __future__ import annotations

import pandas as pd

from tradingagents.dataflows.config import get_config


def configured_core_vendor() -> str:
    """The first vendor configured for price data, e.g. ``nepse``."""
    vendors = get_config()["data_vendors"]["core_stock_apis"]
    return str(vendors).split(",")[0].strip().lower()


def get_closes(symbol: str, start_date: str, end_date: str) -> pd.Series:
    """Daily closes from ``start_date`` up to (not including) ``end_date``."""
    if configured_core_vendor() == "nepse":
        from tradingagents.dataflows.vendors.nepse.index import (
            get_closes as index_closes,
            is_benchmark_symbol,
        )
        from tradingagents.dataflows.vendors.nepse.ohlcv import get_closes as nepse_closes

        if is_benchmark_symbol(symbol):
            return index_closes(symbol, start_date, end_date)
        return nepse_closes(symbol, start_date, end_date)

    from tradingagents.dataflows.vendors.yahoo.market import get_closes as yahoo_closes

    return yahoo_closes(symbol, start_date, end_date)


__all__ = ["get_closes", "configured_core_vendor"]
