"""Google News retrieval: rate-limit retries and the short-lived feed cache.

One analysis queries the same company name from two analysts, so the vendor
must not spend a request per call — and Google answers a burst with HTTP 429.
"""

from __future__ import annotations

import pytest

from tradingagents.dataflows.vendors.nepse import news

_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>NABIL</title>
<item>
  <title>Nabil Bank posts Q1 profit - The Kathmandu Post</title>
  <link>https://example.com/nabil-q1</link>
  <pubDate>Thu, 26 Nov 2026 11:40:00 GMT</pubDate>
  <source url="https://kathmandupost.com">The Kathmandu Post</source>
</item>
</channel></rss>
"""


class _Response:
    def __init__(self, status: int, text: str = ""):
        self.status_code = status
        self.text = text


@pytest.fixture(autouse=True)
def _clean_cache():
    news._feed_cache.clear()
    yield
    news._feed_cache.clear()


def test_a_rate_limited_feed_is_retried_then_served(monkeypatch):
    calls = []

    def fake_get(url, params=None, headers=None, timeout=None):
        calls.append(params["q"])
        return _Response(429) if len(calls) == 1 else _Response(200, _FEED)

    monkeypatch.setattr(news.httpx, "get", fake_get)
    monkeypatch.setattr(news.time, "sleep", lambda seconds: None)

    articles = news._search("NABIL NEPSE")
    assert len(calls) == 2
    assert [a.title for a in articles] == ["Nabil Bank posts Q1 profit - The Kathmandu Post"]


def test_a_repeated_query_is_served_from_the_short_cache(monkeypatch):
    calls = []

    def fake_get(url, params=None, headers=None, timeout=None):
        calls.append(params["q"])
        return _Response(200, _FEED)

    monkeypatch.setattr(news.httpx, "get", fake_get)

    news._search("NABIL NEPSE")
    news._search("NABIL NEPSE")
    assert len(calls) == 1


def test_a_client_error_is_not_retried(monkeypatch):
    calls = []

    def fake_get(url, params=None, headers=None, timeout=None):
        calls.append(params["q"])
        return _Response(404)

    monkeypatch.setattr(news.httpx, "get", fake_get)

    with pytest.raises(Exception, match="404"):
        news._search("NABIL NEPSE")
    assert len(calls) == 1


_LOCAL_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>OnlineKhabar</title>
<item>
  <title>NEPSE gains 3.14 points as trading volume rises</title>
  <link>https://english.onlinekhabar.com/nepse-gains.html</link>
  <pubDate>Wed, 26 Nov 2026 09:37:00 GMT</pubDate>
</item>
<item>
  <title>Prime minister inaugurates a new highway</title>
  <link>https://english.onlinekhabar.com/highway.html</link>
  <pubDate>Wed, 26 Nov 2026 08:00:00 GMT</pubDate>
</item>
</channel></rss>
"""


def _offline(*_args, **_kwargs):
    raise RuntimeError("offline test")


def test_the_outlets_own_market_wrap_is_merged_with_google(monkeypatch):
    def fake_get(url, params=None, headers=None, timeout=None):
        if url in news.LOCAL_FEEDS:
            return _Response(200, _LOCAL_FEED)
        return _Response(200, _FEED)

    monkeypatch.setattr(news.httpx, "get", fake_get)
    monkeypatch.setattr(
        "tradingagents.dataflows.vendors.nepse.client.session_date", _offline
    )

    text = news.get_global_news("2026-11-27", 7, 10)
    assert "NEPSE gains 3.14 points as trading volume rises" in text
    assert "OnlineKhabar (English)" in text
    # A general-news headline from the same feed is not a market item.
    assert "Prime minister inaugurates" not in text


def test_a_broken_outlet_feed_costs_only_that_outlet(monkeypatch):
    def fake_get(url, params=None, headers=None, timeout=None):
        if url in news.LOCAL_FEEDS:
            return _Response(503)
        return _Response(200, _FEED)

    monkeypatch.setattr(news.httpx, "get", fake_get)
    monkeypatch.setattr(news.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(
        "tradingagents.dataflows.vendors.nepse.client.session_date", _offline
    )

    text = news.get_global_news("2026-11-27", 7, 10)
    assert "Nabil Bank posts Q1 profit" in text
