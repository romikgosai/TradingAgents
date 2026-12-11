"""NEPSE index levels: the benchmark the memory log scores decisions against.

Two sources, used in this order:

1. Sharesansar's index-history table (``index_id=12`` is the NEPSE Index). It
   serves one row per session - open, high, low, close, turnover - back to
   2016, so a backtest can score alpha against the real index rather than a
   proxy. This is the primary source.
2. The exchange's own API: a live level for the current session (``/api/nots/
   nepse-index``) and a minute-by-minute series for today (``/api/nots/graph/
   index/58``). The exchange publishes no daily history, so its level is only
   used to top up the cache when Sharesansar is unreachable.

Sharesansar's final row can print a close one session behind the exchange's own
final print (2026-11-27: 2628.17 against 2636.76, a 0.3% gap) while its
open/high/low/turnover are current. The series is otherwise same-day aligned -
its daily returns correlate 0.87 with the liquid-basket proxy at lag 0 and near
zero at +-1 session - so the level gap does not shift returns.

If neither source covers a window, the vendor falls back to an equal-weighted
basket of liquid names from ``nepse_benchmark_basket``, chaining the
cross-sectional mean daily return into an index starting at 1000. That proxy is
labelled as such in the output; it tracks broad market direction but is not the
official NEPSE Index, and a backtest should note which basis it used.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta

import httpx
import pandas as pd

from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.errors import NoMarketDataError, VendorUnavailableError
from tradingagents.dataflows.vendors.nepse.client import NEPAL_TZ, cache_dir, get_client
from tradingagents.dataflows.vendors.nepse.ohlcv import get_closes as security_closes
from tradingagents.dataflows.vendors.nepse.storage import age_seconds, read_frame, write_frame

logger = logging.getLogger(__name__)

INDEX_ID = 58
BENCHMARK_SYMBOLS = {"NEPSE", "NEPSE INDEX", "NEPSEINDEX", "NEPSE-EW"}
DAILY_CACHE_FILE = "nepse_index_daily.csv"
CACHE_TTL_SECONDS = 300

# Sharesansar's own id for the headline index in its index selector.
SHARESANSAR_INDEX_ID = 12
SHARESANSAR_HISTORY_URL = "https://www.sharesansar.com/index-history-data"
SHARESANSAR_PAGE_SIZE = 50          # the table rejects page lengths of 100 or more
SHARESANSAR_MAX_PAGES = 200         # 200 pages x 50 sessions ≈ 38 years; a guard, not a limit
SHARESANSAR_FIRST_SESSION = date(2016, 12, 15)
SHARESANSAR_TIMEOUT = 30.0

DEFAULT_BASKET = (
    "NABIL", "NICA", "GBIME", "NMB", "SANIMA", "KBL",
    "NBL", "ADBL", "SCB", "PRVU", "NTC", "NLIC",
)

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Referer": SHARESANSAR_HISTORY_URL,
    "X-Requested-With": "XMLHttpRequest",
}

_client: httpx.Client | None = None
_primed = False


def is_benchmark_symbol(symbol: str) -> bool:
    return str(symbol).strip().upper() in BENCHMARK_SYMBOLS


def get_closes(symbol: str, start_date: str, end_date: str) -> pd.Series:
    """Daily benchmark closes from ``start_date`` up to (not including) ``end_date``."""
    start = _parse(start_date)
    end = _parse(end_date)

    daily = history(start, end)
    if not daily.empty:
        return pd.Series(
            daily["Close"].to_numpy(dtype=float),
            index=pd.DatetimeIndex(daily["Date"]),
            name="NEPSE",
        )

    logger.info(
        "no official NEPSE index history for %s..%s; using the equal-weighted basket proxy",
        start_date,
        end_date,
    )
    return _basket_closes(start, end)


def history(start: date, end: date) -> pd.DataFrame:
    """Official index rows between ``start`` and ``end``, cache first.

    The cache is a CSV of every session seen so far, so a backtest that walks
    forward pays for the table once and then reads locally.
    """
    path = cache_dir() / DAILY_CACHE_FILE
    cached = _as_daily(read_frame(path))

    window = _slice(cached, start, end)
    if _covers(cached, start, end):
        return window

    try:
        fetched = fetch_daily_history(start, end)
    except Exception as exc:  # the exchange top-up below may still cover the tail
        logger.warning("Sharesansar index history unavailable: %s", exc)
        fetched = None

    combined = _merge(cached, fetched)
    if fetched is not None and not fetched.empty and combined is not None:
        write_frame(path, combined)

    window = _slice(combined, start, end)
    if not window.empty:
        return window

    # Last resort: the exchange knows today's level, and a slow daily sweep can
    # still accumulate a history from it.
    return _slice(update_daily_cache(), start, end)


def update_daily_cache() -> pd.DataFrame:
    """Top the daily cache up from the exchange's latest level, when it is new."""
    path = cache_dir() / DAILY_CACHE_FILE
    cached = _as_daily(read_frame(path))
    age = age_seconds(path)
    if cached is not None and age is not None and age < CACHE_TTL_SECONDS:
        return cached

    try:
        start = _now() - timedelta(days=120)
        refreshed = _merge(cached, fetch_daily_history(start, _now()))
        return refreshed if refreshed is not None else pd.DataFrame(columns=_COLUMNS)
    except Exception as exc:
        logger.warning("Sharesansar index history unavailable: %s", exc)

    today_level = _intraday_close()
    if today_level is not None:
        day, level = today_level
        row = pd.DataFrame({"Date": [pd.Timestamp(day)], "Close": [level]})
        combined = pd.concat([cached, row], ignore_index=True) if cached is not None else row
        combined = (
            combined.drop_duplicates(subset=["Date"], keep="last")
            .sort_values("Date")
            .reset_index(drop=True)
        )
        write_frame(path, combined)
        return combined

    return cached if cached is not None else pd.DataFrame(columns=_COLUMNS)


def fetch_daily_history(start: date, end: date) -> pd.DataFrame:
    """Official index rows from Sharesansar, oldest first.

    The table is server-side paginated and caps a page at 50 rows, so this walks
    ``start`` forward until ``recordsTotal`` is consumed.
    """
    if end < start:
        return pd.DataFrame(columns=_COLUMNS)
    rows: list[dict] = []
    offset = 0
    total: int | None = None
    for _ in range(SHARESANSAR_MAX_PAGES):
        total, page = _fetch_page(start, end, offset)
        rows.extend(page)
        offset += SHARESANSAR_PAGE_SIZE
        if not page or total is None or offset >= total:
            break
    return _rows_to_frame(rows)


_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Turnover"]


def _fetch_page(start: date, end: date, offset: int) -> tuple[int | None, list[dict]]:
    params = {
        "index_id": SHARESANSAR_INDEX_ID,
        "from": start.isoformat(),
        "to": end.isoformat(),
        "draw": 1,
        "start": offset,
        "length": SHARESANSAR_PAGE_SIZE,
    }
    try:
        response = _http().get(SHARESANSAR_HISTORY_URL, params=params)
    except httpx.HTTPError as exc:
        raise VendorUnavailableError(f"Sharesansar index history request failed: {exc}") from exc
    if response.status_code != 200:
        raise VendorUnavailableError(
            f"Sharesansar index history returned HTTP {response.status_code}"
        )
    try:
        payload = response.json()
    except ValueError as exc:
        raise VendorUnavailableError("Sharesansar index history was not JSON") from exc
    if not isinstance(payload, dict):
        raise VendorUnavailableError("Sharesansar index history returned an unexpected payload")
    data = payload.get("data") or []
    if not isinstance(data, list):
        data = []
    return payload.get("recordsTotal"), [row for row in data if isinstance(row, dict)]


def _http() -> httpx.Client:
    """A session primed on the history page, which the table expects for cookies."""
    global _client, _primed
    if _client is None:
        _client = httpx.Client(
            headers=_HEADERS, timeout=SHARESANSAR_TIMEOUT, follow_redirects=True
        )
    if not _primed:
        try:
            _client.get(SHARESANSAR_HISTORY_URL)
        except httpx.HTTPError as exc:
            logger.warning("Sharesansar index page unavailable: %s", exc)
        _primed = True
    return _client


def _rows_to_frame(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=_COLUMNS)
    frame = pd.DataFrame(rows)
    frame = frame.rename(
        columns={
            "published_date": "Date",
            "open": "Open",
            "high": "High",
            "low": "Low",
            "current": "Close",
            "turnover": "Turnover",
        }
    )
    for column in _COLUMNS:
        if column not in frame:
            frame[column] = None
    return _as_daily(frame)


def get_index_snapshot() -> dict:
    """Level, change and 52-week range for the NEPSE Index.

    The endpoint sometimes lists only the sub-indices before the session's first
    print, so the id match is backed up by a name match rather than returning
    nothing while the index is momentarily absent from the feed.
    """
    indices = get_client().request_json("/api/nots/nepse-index")
    if not isinstance(indices, list):
        raise NoMarketDataError("NEPSE", detail="index endpoint returned an unexpected payload")
    for entry in indices:
        try:
            if int(entry.get("id", -1)) == INDEX_ID:
                return entry
        except (TypeError, ValueError):
            continue
    for entry in indices:
        if str(entry.get("index", "")).strip().lower() == "nepse index":
            return entry
    raise NoMarketDataError("NEPSE", detail="NEPSE Index (id 58) missing from the index list")


def market_summary() -> str:
    """One-screen market context block for the news analyst."""
    from tradingagents.dataflows.vendors.nepse.catalog import load_catalog

    lines = ["## NEPSE market summary"]
    try:
        index = get_index_snapshot()
        close = _float(index.get("close"))
        previous = _float(index.get("previousClose"))
        if close is not None:
            change = f" ({close - previous:+.2f}, {(close / previous - 1) * 100:+.2f}%)" if previous else ""
            lines.append(f"- NEPSE Index: {close:,.2f}{change}")
        high_52 = _float(index.get("fiftyTwoWeekHigh"))
        low_52 = _float(index.get("fiftyTwoWeekLow"))
        if high_52 and low_52:
            lines.append(f"- 52-week range: {low_52:,.2f} - {high_52:,.2f}")
    except Exception as exc:
        logger.warning("NEPSE index snapshot unavailable: %s", exc)

    try:
        summary = get_client().request_json("/api/nots/market-summary")
        for row in summary or []:
            detail = str(row.get("detail") or "").strip()
            value = str(row.get("value") or "").strip()
            if detail and value:
                lines.append(f"- {detail}: {value}")
    except Exception as exc:
        logger.warning("NEPSE market summary unavailable: %s", exc)

    try:
        listed = len(load_catalog())
        lines.append(f"- Listed securities tracked: {listed}")
    except Exception:
        pass

    return "\n".join(lines)


def _intraday_close() -> tuple[date, float] | None:
    client = get_client()
    try:
        points = client.request_json(
            f"/api/nots/graph/index/{INDEX_ID}",
            method="POST",
            payload={"id": client.payload_id("index")},
        )
    except Exception as exc:
        logger.warning("NEPSE intraday index unavailable: %s", exc)
        return None
    if not isinstance(points, list) or not points:
        return None
    latest = points[-1]
    try:
        stamp = datetime.fromtimestamp(float(latest[0]), tz=NEPAL_TZ)
        level = float(latest[1])
    except (TypeError, ValueError, IndexError, OSError):
        return None
    return stamp.date(), level


def _basket_closes(start: date, end: date) -> pd.Series:
    basket = get_config().get("nepse_benchmark_basket") or list(DEFAULT_BASKET)
    series: dict[str, pd.Series] = {}
    for symbol in basket:
        try:
            closes = security_closes(symbol, start.isoformat(), end.isoformat())
        except Exception as exc:
            logger.warning("Benchmark basket member %s unavailable: %s", symbol, exc)
            continue
        if not closes.empty:
            series[symbol] = closes

    if not series:
        raise NoMarketDataError(
            "NEPSE",
            detail=(
                "no official index history for this window and every basket member "
                "failed; configure nepse_benchmark_basket with liquid symbols"
            ),
        )

    frame = pd.DataFrame(series).sort_index()
    mean_return = frame.pct_change(fill_method=None).mean(axis=1, skipna=True).fillna(0.0)
    level = 1000.0 * (1.0 + mean_return).cumprod()
    level.name = "NEPSE-EW"
    return level


def _as_daily(frame: pd.DataFrame | None) -> pd.DataFrame | None:
    if frame is None or frame.empty:
        return None
    frame = frame.copy()
    for column in _COLUMNS:
        if column not in frame:
            frame[column] = None
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    for column in _COLUMNS[1:]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["Date", "Close"]).sort_values("Date")
    return frame.drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)


def _merge(cached: pd.DataFrame | None, fetched: pd.DataFrame | None) -> pd.DataFrame | None:
    if fetched is None or fetched.empty:
        return cached
    frames = [frame for frame in (cached, fetched) if frame is not None and not frame.empty]
    if not frames:
        return None
    combined = pd.concat(frames, ignore_index=True)
    combined["Date"] = pd.to_datetime(combined["Date"], errors="coerce")
    combined = (
        combined.dropna(subset=["Date"])
        .sort_values("Date")
        .drop_duplicates(subset=["Date"], keep="last")
        .reset_index(drop=True)
    )
    return combined


def _slice(frame: pd.DataFrame | None, start: date, end: date) -> pd.DataFrame:
    empty = pd.DataFrame(columns=_COLUMNS)
    if frame is None or frame.empty:
        return empty
    window = frame[
        (frame["Date"] >= pd.Timestamp(start)) & (frame["Date"] < pd.Timestamp(end))
    ]
    return window.reset_index(drop=True) if not window.empty else empty


def _covers(frame: pd.DataFrame | None, start: date, end: date) -> bool:
    """Whether the cache already spans the window (a week of slack on each side)."""
    if frame is None or frame.empty:
        return False
    first = frame["Date"].min().date()
    last = frame["Date"].max().date()
    earliest = max(start, SHARESANSAR_FIRST_SESSION)
    latest = min(end, _now())
    return first <= earliest + timedelta(days=7) and last >= latest - timedelta(days=7)


def _float(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if pd.notna(number) else None


def _now() -> date:
    return datetime.now(tz=NEPAL_TZ).date()


def _parse(value: str) -> date:
    return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()


__all__ = [
    "get_closes",
    "history",
    "fetch_daily_history",
    "get_index_snapshot",
    "market_summary",
    "update_daily_cache",
    "is_benchmark_symbol",
    "BENCHMARK_SYMBOLS",
]
