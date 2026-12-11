"""Fundamentals for NEPSE issuers.

Nepal has no free machine-readable financial-statement feed: quarterly reports
are published as PDFs by each issuer. The vendor therefore keeps a small,
hand-maintained table of the numbers that matter for screening - EPS, book
value per share, net profit, revenue and paid-up capital - in a CSV keyed by
``symbol`` and ``period_end``. Analysts get that table plus a live market
snapshot, so valuation ratios are computed against the current price rather
than a stale one.

Statement-level endpoints cannot be served honestly, so they return an explicit
``DATA_UNAVAILABLE`` sentinel naming the report to read instead. Anything else
would be fabricated data in a financial decision.
"""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

import pandas as pd

from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.vendors.nepse.catalog import resolve, snapshot

logger = logging.getLogger(__name__)

DEFAULT_TABLE = Path(__file__).parent / "data" / "quarterly_fundamentals.csv"
TABLE_COLUMNS = [
    "symbol",
    "period_end",
    "fiscal_year",
    "quarter",
    "eps",
    "book_value_per_share",
    "net_profit_mn",
    "revenue_mn",
    "paid_up_capital_mn",
    "notes",
]
MAX_QUARTERS = 8


def table_path() -> Path:
    configured = get_config().get("nepse_fundamentals_csv")
    return Path(configured).expanduser() if configured else DEFAULT_TABLE


def load_table() -> pd.DataFrame:
    path = table_path()
    if not path.exists():
        logger.warning("NEPSE fundamentals table not found at %s", path)
        return pd.DataFrame(columns=TABLE_COLUMNS)
    try:
        frame = pd.read_csv(path)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        logger.warning("Could not read NEPSE fundamentals table %s: %s", path, exc)
        return pd.DataFrame(columns=TABLE_COLUMNS)
    for column in TABLE_COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.NA
    return frame[TABLE_COLUMNS]


def get_fundamentals(ticker: str, curr_date: str) -> str:
    """Quarterly figures on file as of ``curr_date``, plus a price snapshot."""
    security = resolve(ticker)
    as_of = _parse_date(curr_date)
    table = load_table()
    rows = table[table["symbol"].astype(str).str.upper() == security.symbol].copy()

    if not rows.empty:
        rows["period_end"] = pd.to_datetime(rows["period_end"], errors="coerce")
        rows = rows[rows["period_end"] <= pd.Timestamp(as_of)]
        rows = rows.sort_values("period_end", ascending=False).head(MAX_QUARTERS)

    # Ratios price off the live quote, so a run dated before the latest session
    # gets the figures without a market snapshot rather than a future price.
    if _session_is_visible(curr_date):
        quote = _safe_snapshot(security.symbol)
    else:
        quote = {}
    sections = [
        f"# Fundamentals for {security.symbol} ({security.name}) as of {curr_date}"
    ]

    if rows.empty:
        sections.append(
            "DATA_UNAVAILABLE: no quarterly figures are on file for "
            f"{security.symbol} as of {curr_date}. NEPSE does not publish "
            "machine-readable statements; add rows to "
            f"{table_path()} (columns: {', '.join(TABLE_COLUMNS)}) from the "
            "issuer's quarterly report before relying on valuation ratios."
        )
    else:
        sections.append(_quantitative_section(rows, quote))
        sections.append(f"Source: {table_path()} (hand-maintained from issuer quarterly reports).")

    snapshot_text = _snapshot_section(quote)
    if snapshot_text:
        sections.append(snapshot_text)

    return "\n\n".join(sections)


def _session_is_visible(curr_date: str) -> bool:
    """True when the latest published session is not after the run's date."""
    try:
        from tradingagents.dataflows.vendors.nepse.client import session_date

        return session_date() <= str(curr_date)[:10]
    except Exception as exc:  # the table alone is still usable
        logger.warning("NEPSE session date unavailable: %s", exc)
        return False


def get_balance_sheet(ticker: str, freq: str = "quarterly", curr_date: str | None = None) -> str:
    return _statement_unavailable(ticker, "balance sheet")


def get_cashflow(ticker: str, freq: str = "quarterly", curr_date: str | None = None) -> str:
    return _statement_unavailable(ticker, "cash flow statement")


def get_income_statement(ticker: str, freq: str = "quarterly", curr_date: str | None = None) -> str:
    return _statement_unavailable(ticker, "income statement")


def get_insider_transactions(ticker: str, trade_date: str | None = None) -> str:
    resolve(ticker)  # unknown symbols should fail the same way as everywhere else
    return (
        f"DATA_UNAVAILABLE: NEPSE does not publish a structured insider-transaction feed for {ticker}. "
        "Promoter and director trades surface in issuer notices and in the daily floorsheet; "
        "use the floorsheet flow summary for broker-level accumulation instead."
    )


def get_macro_indicators(indicator: str, curr_date: str | None = None, look_back_days: int = 30) -> str:
    return (
        "DATA_UNAVAILABLE: the NEPSE vendor does not serve macroeconomic series. "
        "Nepal Rastra Bank publishes policy rates, inflation and credit growth; "
        "remittance and tourism arrivals come from Nepal Rastra Bank and the Nepal Tourism Board. "
        "Read those releases directly before drawing macro conclusions."
    )


def get_prediction_markets(topic: str, limit: int = 10, trade_date: str | None = None) -> str:
    return (
        "DATA_UNAVAILABLE: prediction markets do not cover NEPSE-listed companies or Nepali macro events. "
        "Treat this input as absent rather than as a neutral signal."
    )


def _quantitative_section(rows: pd.DataFrame, quote: dict) -> str:
    lines = ["## Reported quarterly figures (newest first)", ""]
    lines.append(
        "| Period end | FY | Q | EPS (NPR) | BVPS (NPR) | Net profit (NPR mn) | Revenue (NPR mn) | Paid-up capital (NPR mn) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for row in rows.itertuples(index=False):
        lines.append(
            "| "
            + " | ".join(
                [
                    _date_text(row.period_end),
                    _text(row.fiscal_year),
                    _text(row.quarter),
                    _number(row.eps),
                    _number(row.book_value_per_share),
                    _number(row.net_profit_mn),
                    _number(row.revenue_mn),
                    _number(row.paid_up_capital_mn),
                ]
            )
            + " |"
        )

    notes = [str(row.notes) for row in rows.itertuples(index=False) if _text(row.notes)]
    if notes:
        lines.append("")
        lines.append("Notes: " + "; ".join(dict.fromkeys(notes)))

    price = _to_float(quote.get("lastTradedPrice") or quote.get("closePrice"))
    latest = rows.iloc[0]
    eps = _to_float(latest["eps"])
    bvps = _to_float(latest["book_value_per_share"])
    if price and eps:
        lines.append("")
        lines.append(
            f"- Annualised EPS from the latest quarter: NPR {eps * 4:.2f} "
            f"=> trailing P/E at last close (NPR {price:.2f}) is {price / (eps * 4):.1f}x."
        )
    if price and bvps:
        lines.append(f"- P/B at last close: {price / bvps:.2f}x (book value NPR {bvps:.2f}/share).")
    return "\n".join(lines)


def _snapshot_section(quote: dict) -> str:
    if not quote:
        return ""
    lines = ["## Market snapshot"]
    price = _to_float(quote.get("lastTradedPrice") or quote.get("closePrice"))
    previous = _to_float(quote.get("previousClose"))
    if price is not None:
        change = f" (previous close NPR {previous:.2f})" if previous else ""
        lines.append(f"- Last traded price: NPR {price:.2f}{change}")
    high_52 = _to_float(quote.get("fiftyTwoWeekHigh"))
    low_52 = _to_float(quote.get("fiftyTwoWeekLow"))
    if high_52 and low_52:
        lines.append(f"- 52-week range: NPR {low_52:.2f} - NPR {high_52:.2f}")
    quantity = _to_float(quote.get("totalTradeQuantity"))
    trades = _to_float(quote.get("totalTrades"))
    if quantity and trades:
        lines.append(f"- Session volume: {quantity:,.0f} shares across {trades:,.0f} trades")
    if quote.get("businessDate"):
        lines.append(f"- As of session: {quote['businessDate']}")
    return "\n".join(lines)


def _statement_unavailable(ticker: str, statement: str) -> str:
    resolve(ticker)
    return (
        f"DATA_UNAVAILABLE: no machine-readable {statement} is available for {ticker} from NEPSE. "
        "Issuers publish quarterly reports as PDFs; use get_fundamentals for the maintained "
        "summary and read the report itself for line items."
    )


def _safe_snapshot(symbol: str) -> dict:
    try:
        return snapshot(symbol)
    except Exception as exc:  # price context is optional; figures are the point
        logger.warning("NEPSE snapshot unavailable for %s: %s", symbol, exc)
        return {}


def _parse_date(value: str | None) -> date:
    if not value:
        return date.today()
    return date.fromisoformat(str(value)[:10])


def _to_float(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if pd.notna(number) else None


def _number(value) -> str:
    number = _to_float(value)
    return "" if number is None else f"{number:,.2f}"


def _text(value) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _date_text(value) -> str:
    try:
        return pd.Timestamp(value).strftime("%Y-%m-%d")
    except (TypeError, ValueError):
        return ""


__all__ = [
    "get_fundamentals",
    "get_balance_sheet",
    "get_cashflow",
    "get_income_statement",
    "get_insider_transactions",
    "get_macro_indicators",
    "get_prediction_markets",
    "load_table",
    "table_path",
]
