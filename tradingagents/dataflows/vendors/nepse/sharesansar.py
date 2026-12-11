"""Sharesansar's per-company daily price history.

The exchange serves about one year of daily rows, which caps any backtest at a
single regime. Sharesansar publishes the same table going back to 2011 for most
listed companies, one paged POST at a time.

Two rules learned the hard way:

* ``length`` must stay at or below 50. Larger pages answer HTTP 202 with an
  empty ``recordsTotal``, exactly like the index-history endpoint.
* the request needs a session cookie, the ``_token`` from the company page and
  ``X-CSRF-Token`` with the same session. A token from another session answers
  ``CSRF token mismatch``.

This is a third-party mirror: its most recent row can lag the exchange's final
print, so it is only ever used to extend history *behind* what the exchange
already gave us.
"""

from __future__ import annotations

import logging
import re
from datetime import date, datetime, timedelta

import httpx
import pandas as pd

from tradingagents.dataflows.vendors.nepse import storage
from tradingagents.dataflows.vendors.nepse.client import cache_dir

logger = logging.getLogger(__name__)

BASE_URL = "https://www.sharesansar.com"
HISTORY_URL = f"{BASE_URL}/company-price-history"
PAGE_SIZE = 50
MAX_PAGES = 400
FIRST_SESSION = date(2011, 3, 20)
COMPANY_CACHE_FILE = "sharesansar_companies.csv"
REQUEST_TIMEOUT_SECONDS = 30.0
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "X-Requested-With": "XMLHttpRequest",
}
_TOKEN = re.compile(r'name="_token"\s+value="([^"]+)"')
_COMPANY_ID = re.compile(r'id="companyid"[^>]*>\s*(\d+)\s*<')

_client: httpx.Client | None = None


def _http() -> httpx.Client:
    global _client
    if _client is None:
        _client = httpx.Client(headers=_HEADERS, timeout=REQUEST_TIMEOUT_SECONDS, follow_redirects=True)
    return _client


def slug(symbol: str) -> str:
    return symbol.strip().lower()


def _company_page(symbol: str) -> tuple[str, str]:
    """The CSRF token and company id from the company's page."""
    response = _http().get(f"{BASE_URL}/company/{slug(symbol)}")
    response.raise_for_status()
    html = response.text
    token = _TOKEN.search(html)
    company = _COMPANY_ID.search(html)
    if not token or not company:
        raise ValueError(f"Sharesansar page for {symbol} carried no CSRF token or company id")
    return token.group(1), company.group(1)


def company_id(symbol: str, force: bool = False) -> str:
    """The numeric id Sharesansar uses for this symbol, cached on disk."""
    path = cache_dir() / COMPANY_CACHE_FILE
    cached = storage.read_frame(path)
    key = slug(symbol)
    if not force and cached is not None and not cached.empty:
        match = cached[cached["symbol"] == key]
        if not match.empty:
            return str(match.iloc[0]["company_id"])

    _, identifier = _company_page(symbol)
    row = pd.DataFrame([{"symbol": key, "company_id": identifier}])
    storage.write_frame(path, storage.merged([cached, row], ["symbol"]) if cached is not None else row)
    return identifier


def post_table(symbol: str, url: str, data: dict) -> dict:
    """POST one page of a Sharesansar table, refreshing the token once on 419.

    The CSRF token is bound to the session cookie *and* to a page load, so a
    token can go stale between two calls in the same session (observed as a
    sporadic 419 while a backfill was paging). One page re-fetch is cheap next to
    a silent data gap.
    """
    token, company = _company_page(symbol)
    payload = {**data, "company": company}
    referer = f"{BASE_URL}/company/{slug(symbol)}"
    for attempt in range(2):
        response = _http().post(url, data=payload, headers={"X-CSRF-Token": token, "Referer": referer})
        if response.status_code == 419 and attempt == 0:
            token, company = _company_page(symbol)
            payload["company"] = company
            continue
        response.raise_for_status()
        return response.json()
    raise ValueError(f"Sharesansar kept rejecting the CSRF token for {url}")


def _page(symbol: str, start: int, length: int) -> dict:
    """One page of the daily price table."""
    return post_table(symbol, HISTORY_URL, {"draw": 1, "start": start, "length": length})


def _rows(payload: dict) -> list[dict]:
    return payload.get("data") or []


def _row_date(row: dict) -> date | None:
    try:
        return datetime.strptime(str(row.get("published_date"))[:10], "%Y-%m-%d").date()
    except (TypeError, ValueError):
        return None


def _number(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(number) else number


def fetch_daily_history(symbol: str, start: date, end: date) -> pd.DataFrame:
    """Daily rows between ``start`` and ``end`` (inclusive), newest first paged.

    Rows are returned oldest-first with the frame columns the NEPSE vendor uses.
    ``Trades`` stays empty: Sharesansar publishes traded quantity and amount but
    not the trade count, and inventing it would fabricate a column.
    """
    rows: list[dict] = []
    offset = 0
    newest_first: bool | None = None
    for _ in range(MAX_PAGES):
        payload = _page(symbol, offset, PAGE_SIZE)
        page = _rows(payload)
        if not page:
            break
        dated = [(day, row) for row in page if (day := _row_date(row)) is not None]
        rows.extend(row for day, row in dated if start <= day <= end)
        days = [day for day, _ in dated]
        if len(days) > 1 and newest_first is None:
            newest_first = days[0] >= days[-1]
        # The table is newest-first in practice, so the window is covered once a
        # page reaches past its start. The ordering is read from the data rather
        # than assumed, so an ascending mirror cannot silently truncate a window.
        if newest_first and days and min(days) < start:
            break
        if newest_first is False and days and max(days) > end:
            break
        offset += len(page)
        total = payload.get("recordsTotal")
        if isinstance(total, int) and offset >= total:
            break

    if not rows:
        return pd.DataFrame(columns=["Date", "High", "Low", "Close", "Volume", "Turnover", "Trades"])

    frame = pd.DataFrame(
        {
            "Date": [pd.Timestamp(day) for day in (_row_date(row) for row in rows)],
            "High": [_number(row.get("high")) for row in rows],
            "Low": [_number(row.get("low")) for row in rows],
            "Close": [_number(row.get("close")) for row in rows],
            "Volume": [_number(row.get("traded_quantity")) for row in rows],
            "Turnover": [_number(row.get("traded_amount")) for row in rows],
            "Trades": [float("nan")] * len(rows),
        }
    )
    frame = frame.dropna(subset=["Date", "Close"]).sort_values("Date").reset_index(drop=True)
    return frame.drop_duplicates(subset=["Date"], keep="last")


def history_start(symbol: str) -> date:
    """The first session Sharesansar holds for ``symbol``."""
    payload = _page(symbol, 0, 1)
    total = payload.get("recordsTotal")
    if not isinstance(total, int) or total <= 0:
        return FIRST_SESSION
    last = _rows(_page(symbol, max(0, total - 1), 1))
    day = _row_date(last[0]) if last else None
    return day or FIRST_SESSION


def default_start(as_of: date, years: int = 5) -> date:
    """How far back to reach when extending history for a backtest."""
    return max(FIRST_SESSION, as_of - timedelta(days=365 * years))


__all__ = [
    "FIRST_SESSION",
    "PAGE_SIZE",
    "company_id",
    "default_start",
    "fetch_daily_history",
    "history_start",
]
