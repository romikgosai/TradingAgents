"""Bonus and right-share adjustments for NEPSE price series.

NEPSE quotes are as traded, never restated. A 30% bonus therefore prints as a
30% overnight fall, and a backtest that straddles the ex-date sees a collapse
that never happened to a holder's wealth. This module rebuilds the ex-dates from
Sharesansar's dividend and right-share tables and scales the history backwards.

What is adjusted, and what is not:

* Bonus shares: the factor is deterministic, ``1 / (1 + bonus)``. Nothing is
  inferred from prices when applying it.
* Right shares: the factor is the theoretical ex-rights price,
  ``(P + r * issue) / ((1 + r) * P)``. The table's ``ratio_value`` string does
  not say which side is which (``1:2`` reads as either "one new for two held" or
  "two new for one held"), so both readings are computed and the one that matches
  the observed gap is used. When neither matches, the action is skipped and
  logged rather than applied on a guess. In practice NEPSE rights are often
  issued at par without resetting the market price — GHL's 1:2 issue in November
  2023 moved the close not at all (128.6 before, 127.4 after) — so skipping is
  the common and correct outcome.
* Cash dividends are *not* price-adjusted. That keeps the series a price series
  (what a NEPSE trader actually sees) instead of a total-return index, and it is
  the convention the analysts' indicator windows already assume.
* ``Turnover`` is left alone: it is already in rupees and does not split.
  ``Volume`` is divided by the price factor so that volume and turnover stay
  consistent with each other.

Ex-date location: NEPSE trades cum-dividend through the book closure date, so
the ex-session is the closure date or the next session. Large actions are located
by matching the biggest fall nearby; small ones (below the 12% threshold) use the
closure date, because a 5% bonus and an ordinary bad day are indistinguishable.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta

import httpx
import pandas as pd

from tradingagents.dataflows.vendors.nepse import sharesansar, storage
from tradingagents.dataflows.vendors.nepse.client import cache_dir

logger = logging.getLogger(__name__)

DIVIDEND_URL = f"{sharesansar.BASE_URL}/company-dividend"
RIGHTS_URL = f"{sharesansar.BASE_URL}/company-rightshare"
LEDGER_CACHE_FILE = "corporate_actions.csv"
CACHE_TTL_DAYS = 7
MATCH_FLOOR = 0.12
MATCH_TOLERANCE = 0.35
SEARCH_SESSIONS = 3

LEDGER_COLUMNS = [
    "symbol",
    "kind",
    "ex_date",
    "factor",
    "volume_factor",
    "detail",
    "source_date",
]

PAGE_SIZE = 50
MAX_PAGES = 20


def _post(symbol: str, url: str) -> list[dict]:
    """Every row of a Sharesansar table, paged at 50.

    ``length`` above 50 answers HTTP 202 with an empty ``recordsTotal`` — the
    same silent cap as the price-history and index tables, so a single large
    request would report "no dividends" for a company with sixteen.
    """
    rows: list[dict] = []
    for page in range(MAX_PAGES):
        payload = sharesansar.post_table(
            symbol, url, {"draw": 1, "start": page * PAGE_SIZE, "length": PAGE_SIZE}
        )
        chunk = payload.get("data") or []
        rows.extend(chunk)
        total = payload.get("recordsTotal")
        if not chunk or not isinstance(total, int) or len(rows) >= total:
            break
    return rows


def _day(value) -> date | None:
    try:
        return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()
    except (TypeError, ValueError):
        return None


def _number(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(number) else number


def fetch_dividends(symbol: str) -> list[dict]:
    """Bonus and cash dividends with their book closure dates."""
    rows: list[dict] = []
    for row in _post(symbol, DIVIDEND_URL):
        closed = _day(row.get("bookclose_date"))
        if closed is None:
            continue
        rows.append(
            {
                "symbol": symbol,
                "kind": "bonus",
                "book_close": closed,
                "bonus_pct": _number(row.get("bonus_share")) or 0.0,
                "cash_pct": _number(row.get("cash_dividend")) or 0.0,
                "fiscal_year": str(row.get("year") or ""),
            }
        )
    return rows


def fetch_rights(symbol: str) -> list[dict]:
    """Right-share issues, keyed by the date the issue opened."""
    rows: list[dict] = []
    for row in _post(symbol, RIGHTS_URL):
        opened = _day(row.get("opening_date"))
        if opened is None:
            continue
        rows.append(
            {
                "symbol": symbol,
                "kind": "right",
                "book_close": opened,
                "ratio": str(row.get("ratio_value") or ""),
                "units": _number(row.get("total_units")),
                "issue_price": _number(row.get("issue_price")),
                "detail": str(row.get("ratio_value") or ""),
            }
        )
    return rows


def _raw_actions(symbol: str, force: bool = False) -> pd.DataFrame:
    """Cached dividend and right-share rows for one symbol."""
    path = cache_dir() / LEDGER_CACHE_FILE
    cached = storage.read_frame(path)
    if cached is not None and not cached.empty:
        cached["symbol"] = cached["symbol"].astype(str).str.upper()
        cached["book_close"] = pd.to_datetime(cached["book_close"], errors="coerce")
        cached = cached.dropna(subset=["book_close"])
    fresh = (
        cached is not None
        and not cached.empty
        and storage.age_seconds(path) < CACHE_TTL_DAYS * 86_400
        and symbol in set(cached["symbol"])
    )
    if fresh and not force:
        return cached[cached["symbol"] == symbol].reset_index(drop=True)

    rows = fetch_dividends(symbol) + fetch_rights(symbol)
    frame = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["symbol", "kind", "book_close"])
    if not frame.empty:
        frame["book_close"] = pd.to_datetime(frame["book_close"])
    kept = cached[~cached["symbol"].isin({symbol})] if cached is not None and not cached.empty else None
    combined = storage.merged(kept, frame, keys=["symbol", "kind", "book_close"])
    if combined is not None and not combined.empty:
        storage.write_frame(path, combined)
    return frame[frame["symbol"] == symbol].reset_index(drop=True) if not frame.empty else frame


def _sessions(frame: pd.DataFrame) -> list[date]:
    return [stamp.date() for stamp in pd.to_datetime(frame["Date"])]


def _pick_ex_session(sessions: list[date], closes: list[float], close: date, factor: float) -> date | None:
    """Where the ex-date actually landed, from the gap near the book closure."""
    expected = factor - 1.0
    window = [day for day in sessions if close - timedelta(days=10) <= day <= close + timedelta(days=14)]
    if len(window) < 2:
        return None
    index = {day: position for position, day in enumerate(sessions)}
    best: tuple[float, date] | None = None
    for day in window:
        position = index[day]
        if position == 0 or day < close - timedelta(days=10):
            continue
        previous = closes[position - 1]
        if not previous:
            continue
        observed = closes[position] / previous - 1.0
        if observed > expected / 2:
            continue
        error = abs(observed - expected)
        if best is None or error < best[0]:
            best = (error, day)
    if best is None:
        return None
    return best[1]


def ledger(symbol: str, frame: pd.DataFrame) -> pd.DataFrame:
    """Ex-dates and price factors for one symbol, latest last.

    ``factor`` multiplies every bar before ``ex_date``; ``volume_factor``
    multiplies volume there (a bonus adds shares, so an old session's quantity
    is worth more shares today). Both are neutral at or after the ex-date.
    """
    if frame is None or frame.empty:
        return pd.DataFrame(columns=LEDGER_COLUMNS)
    actions = _raw_actions(symbol)
    if actions.empty:
        return pd.DataFrame(columns=LEDGER_COLUMNS)

    sessions = _sessions(frame)
    closes = [float(value) for value in pd.to_numeric(frame["Close"], errors="coerce").fillna(0.0)]
    if not sessions:
        return pd.DataFrame(columns=LEDGER_COLUMNS)
    first, last = sessions[0], sessions[-1]

    records: list[dict] = []
    for row in actions.to_dict("records"):
        closed = row["book_close"]
        if pd.isna(closed):
            # A dividend row without a book-closure date cannot be placed on the
            # tape; NaT.date() is a float, and comparing it with a date raised
            # TypeError - which failed every NICA cell of the five-year sweep.
            logger.warning(
                "NEPSE corporate action for %s has no book-closure date: %s",
                symbol,
                row.get("detail") or row.get("kind"),
            )
            continue
        book_close = closed.date()
        if book_close > last or book_close <= first:
            continue  # not yet ex, or entirely before the frame this ledger is for
        kind = str(row.get("kind"))
        factor: float | None = None
        detail = ""

        if kind == "bonus":
            bonus = float(row.get("bonus_pct") or 0.0)
            if bonus <= 0:
                continue
            factor = 1.0 / (1.0 + bonus / 100.0)
            detail = f"{bonus:g}% bonus"
        elif kind == "right":
            parts = str(row.get("ratio") or "").split(":")
            issue = _number(row.get("issue_price"))
            if len(parts) != 2 or not issue:
                logger.warning("%s: unreadable right-share row %s; not adjusted", symbol, row.get("ratio"))
                continue
            try:
                # Not `first`: that name is the frame's first session, and
                # rebinding it here made the next row compare a date with the
                # ratio's numerator - which failed every NICA cell.
                numerator, denominator = float(parts[0]), float(parts[1])
            except ValueError:
                logger.warning("%s: unreadable right-share ratio %s; not adjusted", symbol, row.get("ratio"))
                continue
            candidates = [numerator / denominator, denominator / numerator]
            factor, detail = _match_right(sessions, closes, book_close, issue, candidates, row.get("ratio"))
            if factor is None:
                logger.warning(
                    "%s: right-share %s does not match any reading of the price gap; not adjusted",
                    symbol,
                    row.get("ratio"),
                )
                continue
        if factor is None or factor >= 1.0 or factor <= 0.0:
            continue

        exfold = _pick_ex_session(sessions, closes, book_close, factor) if factor <= 1.0 - MATCH_FLOOR else None
        ex_date = exfold or _first_after(sessions, book_close)
        if ex_date is None or ex_date > last:
            continue
        records.append(
            {
                "symbol": symbol,
                "kind": kind,
                "ex_date": pd.Timestamp(ex_date),
                "factor": factor,
                "volume_factor": 1.0 / factor,
                "detail": detail,
                "source_date": pd.Timestamp(book_close),
            }
        )

    if not records:
        return pd.DataFrame(columns=LEDGER_COLUMNS)
    return pd.DataFrame(records).sort_values("ex_date").reset_index(drop=True)


def _first_after(sessions: list[date], day: date) -> date | None:
    for session in sessions:
        if session >= day:
            return session
    return None


def _match_right(
    sessions: list[date],
    closes: list[float],
    opened: date,
    issue_price: float,
    candidates: list[float],
    label: str,
) -> tuple[float | None, str]:
    """Pick the reading of the ratio string whose factor fits the price gap."""
    index = {day: position for position, day in enumerate(sessions)}
    inside = [day for day in sessions if opened - timedelta(days=5) <= day <= opened + timedelta(days=10)]
    observed: list[tuple[date, float]] = []
    for day in inside:
        position = index[day]
        if position == 0:
            continue
        previous = closes[position - 1]
        if previous:
            observed.append((day, closes[position] / previous - 1.0))

    best: tuple[float, float, date, str] | None = None
    for ratio in candidates:
        for day, change in observed:
            position = index[day]
            cumulative = closes[position - 1]
            factor = (cumulative + ratio * issue_price) / ((1.0 + ratio) * cumulative)
            error = abs((factor - 1.0) - change)
            if best is None or error < best[0]:
                best = (error, factor, day, f"{label} rights @ {issue_price:g}")
    if best is None:
        return None, ""
    error, factor, _, detail = best
    if error > MATCH_TOLERANCE * abs(factor - 1.0):
        return None, ""
    return factor, detail


def apply(frame: pd.DataFrame, actions: pd.DataFrame) -> pd.DataFrame:
    """Back-adjust a price frame for the given ex-dates."""
    if actions is None or actions.empty or frame is None or frame.empty:
        return frame
    adjusted = frame.copy()
    for column in ("High", "Low", "Close", "Volume"):
        if column in adjusted:
            adjusted[column] = pd.to_numeric(adjusted[column], errors="coerce").astype(float)
    dates = pd.to_datetime(adjusted["Date"])
    for row in actions.to_dict("records"):
        before = dates < pd.Timestamp(row["ex_date"])
        if not before.any():
            continue
        factor = float(row["factor"])
        for column in ("High", "Low", "Close"):
            if column in adjusted:
                adjusted.loc[before, column] = adjusted.loc[before, column] * factor
        if "Volume" in adjusted:
            adjusted.loc[before, "Volume"] = adjusted.loc[before, "Volume"] * float(row["volume_factor"])
    return adjusted


def adjusted(symbol: str, frame: pd.DataFrame) -> pd.DataFrame:
    """The price frame a backtest should see: bonus and right actions applied."""
    try:
        actions = ledger(symbol, frame)
    except (httpx.HTTPError, ValueError) as error:
        logger.warning("%s: corporate actions unavailable (%s); prices left unadjusted", symbol, error)
        return frame
    return apply(frame, actions)


__all__ = [
    "LEDGER_COLUMNS",
    "adjusted",
    "apply",
    "fetch_dividends",
    "fetch_rights",
    "ledger",
]
