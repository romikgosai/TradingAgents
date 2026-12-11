"""Authenticated HTTP client for the NEPSE JSON API.

Everything the NEPSE vendor does goes through one ``NepseClient``: it holds the
session token, re-proves when the token expires or the server rejects it,
retries transport failures, and produces the anti-bot payload id that the
handful of POST endpoints require.

The API is undocumented and rate-sensitive, so calls are serialized behind a
lock and repeated conservatively. Failures surface as ``VendorUnavailableError``
so the router can tell "upstream is down" from "this symbol has no data".
"""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.errors import VendorError, VendorUnavailableError
from tradingagents.dataflows.vendors.nepse.auth import (
    PROVE_PATH,
    Credentials,
    authorization_header,
    credentials_from_prove,
)

logger = logging.getLogger(__name__)

BASE_URL = "https://www.nepalstock.com.np"
NEPAL_TZ = ZoneInfo("Asia/Kathmandu")

# Proved tokens are rejected after ~45 seconds; refresh a little before that.
TOKEN_TTL_SECONDS = 35.0
REQUEST_TIMEOUT = 30.0
MAX_ATTEMPTS = 3
RETRY_BASE_DELAY = 0.6

# The market-open endpoint returns an index into this table; the server checks
# that the derived payload id matches the current day, so it cannot be guessed.
_DUMMY_IDS = (
    147, 117, 239, 143, 157, 312, 161, 612, 512, 804, 411, 527, 170, 511, 421,
    667, 764, 621, 301, 106, 133, 793, 411, 511, 312, 423, 344, 346, 653, 758,
    342, 222, 236, 811, 711, 611, 122, 447, 128, 199, 183, 135, 489, 703, 800,
    745, 152, 863, 134, 211, 142, 564, 375, 793, 212, 153, 138, 153, 648, 611,
    151, 649, 318, 143, 117, 756, 119, 141, 717, 113, 112, 146, 162, 660, 693,
    261, 362, 354, 251, 641, 157, 178, 631, 192, 734, 445, 192, 883, 187, 122,
    591, 731, 852, 384, 565, 596, 451, 772, 624, 691,
)

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": f"{BASE_URL}/",
    "Origin": BASE_URL,
    "Connection": "close",
}


class NepseApiError(VendorError):
    """The API answered, but not with usable data."""

    def __init__(self, path: str, status: int, detail: str = ""):
        self.path = path
        self.status = status
        message = f"NEPSE API {path} returned HTTP {status}"
        if detail:
            message = f"{message}: {detail}"
        super().__init__(message)


class NepseClient:
    def __init__(self, base_url: str = BASE_URL, timeout: float = REQUEST_TIMEOUT):
        self.base_url = base_url.rstrip("/")
        # NEPSE's TLS terminator resets HTTP/2 streams, so force HTTP/1.1.
        self._http = httpx.Client(
            http2=False, headers=_HEADERS, timeout=timeout, follow_redirects=True
        )
        self._lock = threading.Lock()
        self._credentials: Credentials | None = None
        self._market_open: tuple[float, dict] | None = None

    # ------------------------------------------------------------------ token
    def _prove(self) -> Credentials:
        try:
            response = self._http.get(f"{self.base_url}{PROVE_PATH}")
        except httpx.HTTPError as exc:
            raise VendorUnavailableError(
                f"NEPSE token endpoint unreachable: {exc}"
            ) from exc
        if response.status_code != 200:
            raise NepseApiError(PROVE_PATH, response.status_code, _snippet(response))
        try:
            payload = response.json()
        except json.JSONDecodeError as exc:
            raise NepseApiError(PROVE_PATH, response.status_code, "response was not JSON") from exc
        return credentials_from_prove(payload)

    def _token(self, force: bool = False) -> Credentials:
        with self._lock:
            if force or self._credentials is None or self._credentials.age() > TOKEN_TTL_SECONDS:
                self._credentials = self._prove()
            return self._credentials

    def invalidate_token(self) -> None:
        with self._lock:
            self._credentials = None

    # ---------------------------------------------------------------- request
    def _send(
        self,
        method: str,
        path: str,
        *,
        params: dict | None = None,
        payload: dict | None = None,
        authenticated: bool = True,
    ) -> httpx.Response:
        url = f"{self.base_url}{path}"
        for attempt in range(1, MAX_ATTEMPTS + 1):
            headers = authorization_header(self._token()) if authenticated else {}
            try:
                return self._http.request(
                    method, url, params=params, json=payload, headers=headers
                )
            except httpx.HTTPError as exc:
                if attempt == MAX_ATTEMPTS:
                    raise VendorUnavailableError(
                        f"NEPSE request {method} {path} failed after {MAX_ATTEMPTS} attempts: {exc}"
                    ) from exc
                logger.warning("NEPSE %s %s attempt %d failed: %s", method, path, attempt, exc)
                time.sleep(RETRY_BASE_DELAY * (2 ** (attempt - 1)))
        raise AssertionError("unreachable")

    def request_json(
        self,
        path: str,
        *,
        method: str = "GET",
        params: dict | None = None,
        payload: dict | None = None,
    ) -> Any:
        response = self._send(method, path, params=params, payload=payload)
        if response.status_code == 401:
            # The token expired mid-flight (or was rejected). Prove once more.
            self.invalidate_token()
            response = self._send(method, path, params=params, payload=payload)
        if response.status_code != 200:
            raise NepseApiError(path, response.status_code, _snippet(response))
        try:
            return response.json()
        except json.JSONDecodeError as exc:
            raise NepseApiError(path, response.status_code, "response was not JSON") from exc

    # ------------------------------------------------------------ POST ids
    def market_open(self) -> dict:
        cached = self._market_open
        if cached is not None and time.monotonic() - cached[0] < 300:
            return cached[1]
        data = self.request_json("/api/nots/nepse-data/market-open")
        if not isinstance(data, dict):
            raise NepseApiError("/api/nots/nepse-data/market-open", 200, "unexpected payload")
        self._market_open = (time.monotonic(), data)
        return data

    def session_date(self) -> str:
        """The latest session the exchange has published, as ``YYYY-MM-DD``.

        The market is closed a good part of the day, so "today" and "the last
        trading day" are often different dates; anything point-in-time keys off
        this rather than the wall clock.
        """
        as_of = str(self.market_open().get("asOf") or "")
        return as_of[:10]

    def payload_id(self, kind: str) -> int:
        """The ``id`` body value the graph/floorsheet endpoints validate.

        ``kind`` is ``"index"`` or ``"floorsheet"``; the two use different salt
        slots and a different residue test.
        """
        if kind not in ("index", "floorsheet"):
            raise ValueError(f"Unknown NEPSE payload kind: {kind}")
        market = self.market_open()
        dummy_index = int(market["id"]) % len(_DUMMY_IDS)
        day = datetime.now(NEPAL_TZ).day
        seed = _DUMMY_IDS[dummy_index] + dummy_index + 2 * day
        if kind == "index":
            slot = 3 if seed % 10 < 5 else 1
        else:
            slot = 1 if seed % 10 < 4 else 3
        credentials = self._token()
        salts = credentials.salts
        return seed + salts[slot] * day - salts[slot - 1]

    # ------------------------------------------------------------- caching
    def close(self) -> None:
        self._http.close()


def _snippet(response: httpx.Response, limit: int = 160) -> str:
    text = response.text.strip().replace("\n", " ")
    return text[:limit]


_client: NepseClient | None = None
_client_lock = threading.Lock()


def get_client() -> NepseClient:
    """One shared client per process, so the token is proved once."""
    global _client
    with _client_lock:
        if _client is None:
            _client = NepseClient()
        return _client


def session_date() -> str:
    """The latest published session date, from the shared client."""
    return get_client().session_date()


def close_client() -> None:
    global _client
    with _client_lock:
        if _client is not None:
            _client.close()
            _client = None


def cache_dir():
    """Where NEPSE frames and catalogues are cached, beside the other vendors'."""
    from pathlib import Path

    path = Path(get_config()["data_cache_dir"]) / "nepse"
    path.mkdir(parents=True, exist_ok=True)
    return path
