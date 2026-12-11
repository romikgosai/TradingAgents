"""News for NEPSE-listed companies and the Nepali market.

There is no free news API for Nepal. Google News aggregates the outlets that
matter (Sharesansar, Merolagani, Arthasarokar, ekantipur, The Himalayan Times)
and exposes them as RSS, which is stable, keyed by date and free - so this
vendor queries it per company name and per symbol, then keeps only items that
both name the company and fall inside the requested window.

Two filters matter. The window filter is a backtest guard: an item published
after the decision date must never reach the analyst. The name filter trims the
noise a broad query returns - outlets write "Nabil Bank", not "NABIL", so a
symbol-only query misses most coverage while a name query pulls in unrelated
stories that merely share a word.

Market-wide news adds the outlets' own feeds to the Google queries, because
Google's index lags the daily market wrap and does not carry the Nepali-language
coverage at all. Only two of the mainstream feeds are real RSS: OnlineKhabar in
English and Nepali. Kathmandu Post's ``/rss`` answers with an HTML page,
Sharesansar and Merolagani return stubs, and no Nepali outlet offers a
per-company feed - which is why company news stays on Google.
"""

from __future__ import annotations

import logging
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

import httpx

from tradingagents.dataflows.errors import NoMarketDataError, VendorUnavailableError
from tradingagents.dataflows.vendors.nepse.catalog import resolve

logger = logging.getLogger(__name__)

RSS_ENDPOINT = "https://news.google.com/rss/search"
RSS_TIMEOUT = 20.0
MAX_ITEMS_PER_QUERY = 60
# Google News rate-limits bursts (HTTP 429), and one analysis queries the same
# names several times (sentiment and news analysts, plus retries). A short
# in-process cache keeps a run to one request per query.
FEED_CACHE_TTL_SECONDS = 600.0
SEARCH_ATTEMPTS = 3
SEARCH_BACKOFF_SECONDS = 2.0

_feed_cache: dict[str, tuple[float, str]] = {}

# Outlets whose own RSS still works. Kathmandu Post's /rss serves an HTML
# page, Sharesansar and Merolagani serve stubs, so they are not listed.
LOCAL_FEEDS = {
    "https://english.onlinekhabar.com/feed": "OnlineKhabar (English)",
    "https://www.onlinekhabar.com/feed": "OnlineKhabar (Nepali)",
}

# A market term has to appear in the headline, otherwise a general-news feed
# hands the analyst politics and sport. Nepali headlines are written in the
# Devanagari spelling of the same words, so both scripts are listed.
MARKET_TERMS = (
    "nepse", "stock", "share", "shares", "shareholder", "dividend", "bonus",
    "right share", "auction", "sebon", "nrb", "rastra bank", "monetary policy",
    "market index", "secondary market", "primary market", "listed company",
    "सेयर", "शेयर", "नेप्से", "पुँजीबजार", "पूँजीबजार", "धितोपत्र", "लाभांश",
    "सेयरबजार", "शेयरबजार", "बोनस", "हकप्रद", "नेपाल राष्ट्र बैंक", "मौद्रिक नीति",
    "पुँजी बजार", "पूँजी बजार", "सूचीकृत", "धितोपत्र बोर्ड",
)

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/rss+xml, application/xml;q=0.9, */*;q=0.8",
}


@dataclass(frozen=True)
class Article:
    title: str
    link: str
    published: datetime
    source: str

    def render(self) -> str:
        return f"### {self.title}\n{self.source} - {self.published.strftime('%Y-%m-%d %H:%M')}\n{self.link}"


def get_news(ticker: str, start_date: str, end_date: str) -> str:
    """Headlines mentioning the company, inside the requested window."""
    security = resolve(ticker)
    start = _parse_date(start_date)
    end = _parse_date(end_date)

    articles = _collect(_queries(security))
    window = [
        article
        for article in _filter(articles, start, end)
        if _mentions(article, security)
    ]

    if not window:
        raise NoMarketDataError(
            ticker,
            detail=(
                f"no news mentioning {security.symbol} between {start_date} and {end_date}"
            ),
        )

    header = (
        f"## {security.symbol} ({security.name}) news, from {start_date} to {end_date}:\n"
        f"## {len(window)} items, newest first\n"
    )
    return header + "\n\n".join(article.render() for article in window)


def get_global_news(curr_date: str, look_back_days: int = 7, limit: int = 10) -> str:
    """Market-wide Nepali financial news plus the current index level."""
    end = _parse_date(curr_date)
    start = end - timedelta(days=max(1, int(look_back_days)))

    articles = _filter(
        _collect(
            [
                "NEPSE Nepal stock market",
                "Nepal Stock Exchange index",
                "Nepal Rastra Bank monetary policy",
            ]
        ),
        start,
        end,
    ) + _local_articles(start, end)

    # Google and an outlet's own feed often carry the same wrap under slightly
    # different headlines; keep the first (Google sorts by relevance, the feeds
    # by time) and order the merged set newest first.
    unique: dict[str, Article] = {}
    for article in articles:
        unique.setdefault(article.title.strip().lower(), article)
    articles = sorted(unique.values(), key=lambda item: item.published, reverse=True)
    articles = articles[: max(1, int(limit))]

    parts = [f"## NEPSE market news, from {start.isoformat()} to {end.isoformat()}:"]
    if not articles:
        parts.append(
            "No market-wide items were published in this window. Absence of news is "
            "not a bullish signal; check the market summary below for what actually traded."
        )
    else:
        parts.extend(article.render() for article in articles)

    # The summary is the latest session's. Appending it to a run dated before
    # that session would hand the analyst tomorrow's index level.
    try:
        from tradingagents.dataflows.vendors.nepse.client import session_date
        from tradingagents.dataflows.vendors.nepse.index import market_summary

        session = session_date()
        if session <= end.isoformat():
            parts.append(market_summary())
        else:
            parts.append(
                f"The exchange's market summary covers {session}, after this run's "
                f"date of {end.isoformat()}, so it is withheld."
            )
    except Exception as exc:  # context only; headlines already stand on their own
        logger.warning("NEPSE market summary unavailable: %s", exc)

    return "\n\n".join(parts)


def _queries(security) -> list[str]:
    """Queries that reach the outlets' own wording of the company's name."""
    short_name = _short_name(security.name)
    queries = [f'"{security.name}" Nepal', f'"{short_name}" Nepal', f"{short_name} NEPSE"]
    if security.symbol.lower() not in short_name.lower():
        queries.insert(0, f"{security.symbol} NEPSE")
    seen: set[str] = set()
    unique = []
    for query in queries:
        if query not in seen:
            seen.add(query)
            unique.append(query)
    return unique


def _mentions(article: Article, security) -> bool:
    """True when the headline names the company or its ticker."""
    title = article.title.lower()
    if security.symbol.lower() in title:
        return True
    tokens = [
        word.strip(".,'’\"()").lower()
        for word in security.name.replace(",", " ").split()
        if len(word) > 3
    ]
    legal = {"limited", "ltd", "company", "corporation"}
    return any(token in title for token in tokens if token not in legal)


def _collect(queries: list[str]) -> list[Article]:
    articles: list[Article] = []
    seen: set[str] = set()
    for query in queries:
        for article in _search(query):
            key = article.title.strip().lower()
            if key in seen:
                continue
            seen.add(key)
            articles.append(article)
    articles.sort(key=lambda item: item.published, reverse=True)
    return articles


def _search(query: str) -> list[Article]:
    return _parse_feed(_fetch_feed(query))[:MAX_ITEMS_PER_QUERY]


def _local_articles(start: date, end: date) -> list[Article]:
    """Market headlines from the outlets' own feeds, inside the window."""
    articles: list[Article] = []
    for url, label in LOCAL_FEEDS.items():
        try:
            parsed = _parse_feed(_fetch_local(url))
        except VendorUnavailableError as exc:
            # One outlet being down must not cost the analyst the other one.
            logger.warning("NEPSE market feed %s unavailable: %s", label, exc)
            continue
        articles.extend(
            Article(
                title=article.title,
                link=article.link,
                published=article.published,
                source=label,
            )
            for article in parsed
            if _is_market_headline(article.title)
        )
    return _filter(articles, start, end)


def _is_market_headline(title: str) -> bool:
    lowered = title.lower()
    return any(term in lowered for term in MARKET_TERMS)


def _fetch_local(url: str) -> str:
    """One outlet feed, cached briefly and retried through rate limits."""
    cached = _feed_cache.get(url)
    if cached is not None and time.monotonic() - cached[0] < FEED_CACHE_TTL_SECONDS:
        return cached[1]

    last_error = ""
    for attempt in range(1, SEARCH_ATTEMPTS + 1):
        try:
            response = httpx.get(url, headers=_HEADERS, timeout=RSS_TIMEOUT)
        except httpx.HTTPError as exc:
            last_error = f"request failed: {exc}"
        else:
            if response.status_code == 200:
                _feed_cache[url] = (time.monotonic(), response.text)
                return response.text
            last_error = f"returned HTTP {response.status_code} for {url}"
            if response.status_code not in (429, 500, 502, 503, 504):
                break
        if attempt < SEARCH_ATTEMPTS:
            time.sleep(SEARCH_BACKOFF_SECONDS * attempt)

    raise VendorUnavailableError(f"NEPSE market feed {last_error}")


def _fetch_feed(query: str) -> str:
    """The feed for one query, cached briefly and retried through rate limits."""
    cached = _feed_cache.get(query)
    if cached is not None and time.monotonic() - cached[0] < FEED_CACHE_TTL_SECONDS:
        return cached[1]

    params = {"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"}
    last_error = ""
    for attempt in range(1, SEARCH_ATTEMPTS + 1):
        try:
            response = httpx.get(
                RSS_ENDPOINT, params=params, headers=_HEADERS, timeout=RSS_TIMEOUT
            )
        except httpx.HTTPError as exc:
            last_error = f"request failed: {exc}"
        else:
            if response.status_code == 200:
                _feed_cache[query] = (time.monotonic(), response.text)
                return response.text
            last_error = f"returned HTTP {response.status_code} for '{query}'"
            if response.status_code not in (429, 500, 502, 503, 504):
                break
        if attempt < SEARCH_ATTEMPTS:
            time.sleep(SEARCH_BACKOFF_SECONDS * attempt)

    raise VendorUnavailableError(f"Google News RSS {last_error}")


def _parse_feed(text: str) -> list[Article]:
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise VendorUnavailableError(f"Google News RSS returned malformed XML: {exc}") from exc

    articles: list[Article] = []
    for item in root.iterfind(".//item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        published_text = (item.findtext("pubDate") or "").strip()
        source = (item.findtext("source") or "").strip()
        if not title or not link or not published_text:
            continue
        published = _parse_pubdate(published_text)
        if published is None:
            continue
        articles.append(Article(title=title, link=link, published=published, source=source))
    return articles


def _parse_pubdate(value: str) -> datetime | None:
    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if parsed is None:
        return None
    return parsed.astimezone(timezone.utc) if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _parse_date(value: str) -> date:
    return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()


def _filter(articles: list[Article], start: date, end: date) -> list[Article]:
    lower = datetime.combine(start, datetime.min.time(), tzinfo=timezone.utc)
    upper = datetime.combine(end, datetime.max.time(), tzinfo=timezone.utc)
    return [article for article in articles if lower <= article.published <= upper]


def _short_name(name: str) -> str:
    """Drop the legal suffix so the query matches how outlets write the name."""
    suffixes = (
        "Limited", "Ltd.", "Ltd", "Bank", "Company", "Corporation", "Insurance",
    )
    words = [word for word in name.replace(",", " ").split() if word]
    while len(words) > 1 and words[-1].strip(".") in {suffix.strip(".") for suffix in suffixes}:
        words.pop()
    return " ".join(words)


__all__ = ["get_news", "get_global_news", "Article"]
