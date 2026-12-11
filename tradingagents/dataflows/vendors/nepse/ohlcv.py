"""Daily price history for NEPSE securities.

The exchange's price-history endpoint returns one row per *traded* session with
high, low, close, volume, turnover and trade count - but no opening price, so
the frame has no ``Open`` column (the indicators the analysts use need only
high/low/close/volume). Prices are as traded; the frame handed out is then
back-adjusted for bonus and right-share ex-dates (see ``corporate_actions``),
because an unadjusted 30% bonus prints as a 30% overnight collapse and would
teach a backtest the wrong lesson. Cash dividends are not adjusted, so the
series stays a price series rather than a total-return index.

The endpoint only serves roughly the last twelve months, which caps a backtest
at a single market regime. Older sessions are backfilled from Sharesansar's
per-company table (about 2011 onwards), merged *behind* what the exchange gave
us so the authoritative recent rows always win a clash.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta

import pandas as pd

from tradingagents.dataflows.errors import NoMarketDataError
from tradingagents.dataflows.symbols import safe_ticker_component
from tradingagents.dataflows.vendors.nepse import corporate_actions, sharesansar
from tradingagents.dataflows.vendors.nepse.catalog import resolve
from tradingagents.dataflows.vendors.nepse.client import cache_dir, get_client
from tradingagents.dataflows.vendors.nepse.storage import age_seconds, merged, read_frame, write_frame

logger = logging.getLogger(__name__)

HISTORY_PAGE_SIZE = 100
MAX_PAGES = 20
HISTORY_WINDOW_DAYS = 365
MAX_STALE_DAYS = 14
CACHE_TTL_SECONDS = 900

FRAME_COLUMNS = ["Date", "High", "Low", "Close", "Volume", "Turnover", "Trades"]

_API_FIELDS = {
    "businessDate": "Date",
    "highPrice": "High",
    "lowPrice": "Low",
    "closePrice": "Close",
    "totalTradedQuantity": "Volume",
    "totalTradedValue": "Turnover",
    "totalTrades": "Trades",
}


def history_path(symbol: str):
    return cache_dir() / f"{safe_ticker_component(symbol)}-NEPSE.csv"


def _session_bar(symbol: str, as_of: date) -> dict | None:
    """The bar for ``as_of`` taken from the live quote block.

    The price-history endpoint is populated scrip by scrip after the close and
    can lag the quote block by hours, so on the evening of a session one symbol
    may already have its daily row while the next is still a day behind. Rather
    than compute moving averages through yesterday and print them next to
    today's price, fill the missing bar from the exchange's own quote, which
    carries the same close, high, low, volume, turnover and trade count.

    Returns ``None`` unless the quote is for exactly the requested session, so
    a stale quote can never be mistaken for a fresh bar.
    """
    from tradingagents.dataflows.vendors.nepse.catalog import snapshot
    from tradingagents.dataflows.vendors.nepse.client import session_date

    try:
        if session_date() != as_of.isoformat():
            return None
        quote = snapshot(symbol)
    except Exception as exc:  # quote is a convenience, never a hard failure
        logger.debug("no live quote to complete %s %s: %s", symbol, as_of, exc)
        return None

    if str(quote.get("businessDate") or "")[:10] != as_of.isoformat():
        return None
    close = quote.get("closePrice") or quote.get("lastTradedPrice")
    if not close:
        return None
    return {
        "Date": pd.Timestamp(as_of),
        "High": quote.get("highPrice"),
        "Low": quote.get("lowPrice"),
        "Close": close,
        "Volume": quote.get("totalTradeQuantity"),
        "Turnover": quote.get("totalTradedValue"),
        "Trades": quote.get("totalTrades"),
    }


def load_ohlcv(symbol: str, as_of_date: str) -> pd.DataFrame:
    """Daily bars for ``symbol`` up to and including ``as_of_date``.

    Reads the cache first and only hits the API when the cache does not reach
    the requested date, so repeated tool calls inside one analysis are cheap.
    """
    security = resolve(symbol)
    as_of = _parse_date(as_of_date)
    path = history_path(security.symbol)

    cached = _as_frame(read_frame(path))
    refresh = cached is None
    if not refresh:
        latest = cached["Date"].max().date()
        stale_cache = age_seconds(path) is not None and age_seconds(path) > CACHE_TTL_SECONDS
        # Only reach for the network when the cache is behind the request, or
        # when it is today's data and may have moved on since the last call.
        refresh = latest < as_of - timedelta(days=3) or (
            stale_cache and as_of >= date.today() - timedelta(days=3)
        )

    if refresh:
        fetched = _fetch_recent(security.symbol, security.security_id)
        cached = merged(cached, fetched, keys=["Date"])
        if cached is not None and not cached.empty:
            write_frame(path, cached)

    cached = _extend_history(security.symbol, cached, as_of, path)

    if cached is None or cached.empty:
        raise NoMarketDataError(
            symbol,
            detail=f"NEPSE returned no price history for {security.symbol}",
        )

    frame = cached[cached["Date"] <= pd.Timestamp(as_of)].sort_values("Date")
    if frame.empty:
        raise NoMarketDataError(
            symbol,
            detail=(
                f"NEPSE history for {security.symbol} starts at "
                f"{cached['Date'].min().date()}, after the requested {as_of_date}. "
                "The exchange only serves about twelve months of daily prices."
            ),
        )

    if frame["Date"].max().date() < as_of:
        bar = _session_bar(security.symbol, as_of)
        if bar is not None:
            extra = pd.DataFrame([bar])
            frame = pd.concat([frame, extra], ignore_index=True).sort_values("Date")
            cached = merged(cached, extra, keys=["Date"])
            if cached is not None and not cached.empty:
                write_frame(path, cached)

    latest = frame["Date"].max().date()
    if (as_of - latest).days > MAX_STALE_DAYS:
        raise NoMarketDataError(
            symbol,
            detail=(
                f"latest NEPSE session for {security.symbol} is {latest}, "
                f"more than {MAX_STALE_DAYS} days before {as_of_date} "
                "(suspended, delisted, or never traded in this window)"
            ),
        )

    return corporate_actions.adjusted(security.symbol, frame.reset_index(drop=True))


def _extend_history(
    symbol: str, cached: pd.DataFrame | None, as_of: date, path
) -> pd.DataFrame | None:
    """Backfill sessions older than the exchange will serve.

    The exchange keeps about a year, so a backtest that reaches further back
    would otherwise see a frame that starts mid-2025 and silently compute a
    200-session average on whatever it found. Sharesansar mirrors the same
    table from 2011, and its rows are only ever added *before* the exchange's
    earliest date: where the two disagree on a recent session, the exchange is
    the print of record.
    """
    if cached is None or cached.empty:
        return cached

    window_start = sharesansar.default_start(as_of)
    earliest = cached["Date"].min().date()
    if earliest <= window_start + timedelta(days=30):
        return cached

    try:
        fetched = sharesansar.fetch_daily_history(
            symbol, window_start, earliest - timedelta(days=1)
        )
    except Exception as exc:  # the recent year is still a usable frame
        logger.warning("Sharesansar backfill for %s failed: %s", symbol, exc)
        return cached

    if fetched is None or fetched.empty:
        return cached

    combined = merged(fetched, cached, keys=["Date"])
    if combined is not None and not combined.empty:
        write_frame(path, combined)
    return combined


def get_stock_data(symbol: str, start_date: str, end_date: str) -> str:
    """Price history as CSV text, in the shape the market analyst expects."""
    start = _parse_date(start_date)
    end = _parse_date(end_date)
    if start > end:
        raise ValueError(f"start_date {start_date} is after end_date {end_date}")

    security = resolve(symbol)
    frame = load_ohlcv(security.symbol, end_date)
    window = frame[frame["Date"] >= pd.Timestamp(start)]

    if window.empty:
        first = frame["Date"].min().date()
        raise NoMarketDataError(
            symbol,
            detail=(
                f"no NEPSE sessions for {security.symbol} between {start_date} and "
                f"{end_date}; earliest available session is {first}"
            ),
        )

    csv_text = _frame_to_csv(window)
    header = (
        f"# Stock data for {security.symbol} ({security.name}) from {start_date} to {end_date}\n"
        f"# Total records: {len(window)}\n"
        "# NEPSE publishes no opening price; High/Low/Close only.\n"
        "# Prices are back-adjusted for bonus and right-share ex-dates; cash dividends are not adjusted.\n\n"
    )
    return header + csv_text


def get_closes(symbol: str, start_date: str, end_date: str) -> pd.Series:
    """Closing prices from ``start_date`` up to (not including) ``end_date``.

    The index is a naive ``DatetimeIndex`` so the settlement maths can bucket by
    calendar day without timezone surprises.
    """
    start = _parse_date(start_date)
    end = _parse_date(end_date)
    security = resolve(symbol)
    frame = load_ohlcv(security.symbol, (end - timedelta(days=1)).isoformat())
    window = frame[(frame["Date"] >= pd.Timestamp(start)) & (frame["Date"] < pd.Timestamp(end))]
    series = pd.Series(
        window["Close"].to_numpy(dtype=float),
        index=pd.DatetimeIndex(window["Date"]),
        name=security.symbol,
    )
    return series


def _fetch_recent(symbol: str, security_id: int) -> pd.DataFrame:
    today = date.today()
    start = today - timedelta(days=HISTORY_WINDOW_DAYS)
    client = get_client()
    rows: list[dict] = []
    page = 0
    total_pages = 1
    while page < min(total_pages, MAX_PAGES):
        payload = client.request_json(
            f"/api/nots/market/history/security/{security_id}",
            params={
                "size": HISTORY_PAGE_SIZE,
                "page": page,
                "startDate": start.isoformat(),
                "endDate": today.isoformat(),
            },
        )
        if not isinstance(payload, dict):
            break
        content = payload.get("content") or []
        rows.extend(content)
        total_pages = int(payload.get("totalPages") or 1)
        if not content:
            break
        page += 1

    if not rows:
        raise NoMarketDataError(
            symbol,
            detail=f"NEPSE reports no trades for {symbol} in the last {HISTORY_WINDOW_DAYS} days",
        )
    return _rows_to_frame(rows)


def _rows_to_frame(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=FRAME_COLUMNS)
    frame = pd.DataFrame(rows).rename(columns=_API_FIELDS)
    for column in FRAME_COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.NA
    frame = frame[FRAME_COLUMNS].copy()
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    for column in ("High", "Low", "Close", "Volume", "Turnover", "Trades"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["Date", "Close"])
    return frame.drop_duplicates(subset=["Date"]).sort_values("Date").reset_index(drop=True)


def _as_frame(frame: pd.DataFrame | None) -> pd.DataFrame | None:
    if frame is None or frame.empty:
        return None
    frame = frame.copy()
    for column in FRAME_COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.NA
    frame = frame[FRAME_COLUMNS]
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    for column in ("High", "Low", "Close", "Volume", "Turnover", "Trades"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["Date", "Close"])
    return frame.sort_values("Date").reset_index(drop=True)


def _frame_to_csv(frame: pd.DataFrame) -> str:
    export = frame.copy()
    export["Date"] = export["Date"].dt.strftime("%Y-%m-%d")
    for column in ("High", "Low", "Close", "Volume", "Turnover", "Trades"):
        export[column] = export[column].round(4)
    return export.to_csv(index=False)


def _parse_date(value: str) -> date:
    return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()


__all__ = [
    "get_stock_data",
    "get_closes",
    "load_ohlcv",
    "history_path",
    "FRAME_COLUMNS",
]
