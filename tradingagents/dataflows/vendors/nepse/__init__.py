"""NEPSE (Nepal Stock Exchange) data vendor.

Implements the vendor contract in ``tradingagents/dataflows/router.py`` against
the exchange's own JSON API (nepalstock.com.np), plus the extras that only make
sense here: index levels, floorsheet flow and a maintained fundamentals table.

Service shape worth knowing before trusting an output:

- Daily prices are unadjusted and have no opening price; the exchange serves
  about twelve months of history, which the local cache extends over time.
- Fundamentals come from a hand-maintained CSV of quarterly headline numbers,
  not a filings feed; statement-level tools return explicit sentinels.
- News is Google News RSS filtered to the requested window, so backtests do not
  see articles published after the decision date.
- The benchmark is the NEPSE Index while the daily cache covers the window, and
  an equal-weighted basket proxy before that.
"""

from tradingagents.dataflows.vendors.nepse.catalog import (
    get_profile,
    resolve,
    snapshot as security_snapshot,
)
from tradingagents.dataflows.vendors.nepse.floorsheet import load_floorsheet, summarize_flow
from tradingagents.dataflows.vendors.nepse.fundamentals import (
    get_balance_sheet,
    get_cashflow,
    get_fundamentals,
    get_income_statement,
    get_insider_transactions,
    get_macro_indicators,
    get_prediction_markets,
)
from tradingagents.dataflows.vendors.nepse.index import is_benchmark_symbol, market_summary
from tradingagents.dataflows.vendors.nepse.market import (
    get_stock_stats_indicators_window,
    turnover_leaders,
)
from tradingagents.dataflows.vendors.nepse.news import get_global_news, get_news
from tradingagents.dataflows.vendors.nepse.ohlcv import get_closes, get_stock_data, load_ohlcv
from tradingagents.dataflows.vendors.nepse.snapshot import build_verified_market_snapshot

__all__ = [
    "get_stock_data",
    "get_stock_stats_indicators_window",
    "turnover_leaders",
    "get_fundamentals",
    "get_balance_sheet",
    "get_cashflow",
    "get_income_statement",
    "get_news",
    "get_global_news",
    "get_insider_transactions",
    "get_macro_indicators",
    "get_prediction_markets",
    "get_closes",
    "load_ohlcv",
    "resolve",
    "security_snapshot",
    "build_verified_market_snapshot",
    "get_profile",
    "load_floorsheet",
    "summarize_flow",
    "market_summary",
    "is_benchmark_symbol",
]
