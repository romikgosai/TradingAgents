"""NEPSE instrument catalogue: symbol -> security id, sector and instrument type.

The exchange exposes two overlapping lists - ``/api/nots/security`` (tradeable
ids) and ``/api/nots/company/list`` (issuer metadata with sector). They are
merged once a day into a CSV cache, because analysis resolves the same handful
of symbols many times per run and each upstream call costs a token refresh.

Unknown symbols raise ``NoMarketDataError`` with close matches instead of
falling through to another vendor: a Nepali ticker must never be answered by a
US data source.
"""

from __future__ import annotations

import difflib
import logging
import threading
import time
from dataclasses import asdict, dataclass

import pandas as pd

from tradingagents.dataflows.errors import NoMarketDataError
from tradingagents.dataflows.vendors.nepse.client import cache_dir, get_client
from tradingagents.dataflows.vendors.nepse.storage import age_seconds, read_frame, write_frame

logger = logging.getLogger(__name__)

CATALOG_TTL_SECONDS = 24 * 3600
SNAPSHOT_TTL_SECONDS = 60
CATALOG_FILE = "securities.csv"
CATALOG_COLUMNS = [
    "symbol",
    "security_id",
    "name",
    "sector",
    "instrument_type",
    "active",
]


@dataclass(frozen=True)
class Security:
    symbol: str
    security_id: int
    name: str
    sector: str
    instrument_type: str
    active: bool

    def summary(self) -> str:
        parts = [self.name]
        if self.sector:
            parts.append(self.sector)
        if self.instrument_type:
            parts.append(self.instrument_type)
        return f"{self.symbol} ({' - '.join(parts)})"


_catalog: dict[str, Security] | None = None
_catalog_loaded_at = 0.0
_catalog_lock = threading.Lock()

_snapshots: dict[str, tuple[float, dict]] = {}
_snapshot_lock = threading.Lock()


def normalize_nepse_symbol(raw: str) -> str:
    """Uppercase, and drop the ``.NEPSE`` / ``.NEP`` suffix a user may paste."""
    symbol = str(raw).strip().upper()
    for suffix in (".NEPSE", ".NEP"):
        if symbol.endswith(suffix):
            return symbol[: -len(suffix)]
    return symbol


def load_catalog(force: bool = False) -> dict[str, Security]:
    """All listed securities, refreshed at most once a day."""
    global _catalog, _catalog_loaded_at

    with _catalog_lock:
        fresh = _catalog is not None and time.monotonic() - _catalog_loaded_at < CATALOG_TTL_SECONDS
        if fresh and not force:
            return _catalog

        path = cache_dir() / CATALOG_FILE
        on_disk_age = age_seconds(path)
        if not force and on_disk_age is not None and on_disk_age < CATALOG_TTL_SECONDS:
            frame = read_frame(path)
            if frame is not None:
                _catalog = _frame_to_catalog(frame)
                _catalog_loaded_at = time.monotonic()
                return _catalog

        _catalog = _download_catalog()
        _catalog_loaded_at = time.monotonic()
        frame_rows = [asdict(security) for security in _catalog.values()]
        write_frame(path, pd.DataFrame(frame_rows, columns=CATALOG_COLUMNS))
        return _catalog


def _download_catalog() -> dict[str, Security]:
    client = get_client()
    securities = client.request_json(
        "/api/nots/security", params={"nonDelisted": "true"}
    )
    companies = client.request_json("/api/nots/company/list")
    if not isinstance(securities, list) or not isinstance(companies, list):
        raise NoMarketDataError(
            "NEPSE", detail="security catalogue endpoint returned an unexpected payload"
        )

    issuers: dict[str, dict] = {}
    for company in companies:
        symbol = normalize_nepse_symbol(company.get("symbol") or "")
        if symbol and symbol not in issuers:
            issuers[symbol] = company

    catalogue: dict[str, Security] = {}
    for row in securities:
        symbol = normalize_nepse_symbol(row.get("symbol") or "")
        if not symbol:
            continue
        issuer = issuers.get(symbol, {})
        catalogue[symbol] = Security(
            symbol=symbol,
            security_id=int(row.get("id")),
            name=str(row.get("securityName") or issuer.get("companyName") or symbol),
            sector=str(issuer.get("sectorName") or ""),
            instrument_type=str(issuer.get("instrumentType") or ""),
            active=str(row.get("activeStatus") or "").upper().startswith("A"),
        )

    # Debentures and closed-end funds are listed but absent from the issuer list;
    # keep them, they are still valid - just without sector metadata.
    logger.info("Loaded NEPSE catalogue: %d securities", len(catalogue))
    return catalogue


def _frame_to_catalog(frame) -> dict[str, Security]:
    catalogue: dict[str, Security] = {}
    for row in frame.to_dict("records"):
        symbol = normalize_nepse_symbol(row.get("symbol") or "")
        if not symbol:
            continue
        catalogue[symbol] = Security(
            symbol=symbol,
            security_id=int(row["security_id"]),
            name=str(row.get("name") or symbol),
            sector=str(row.get("sector") or ""),
            instrument_type=str(row.get("instrument_type") or ""),
            active=str(row.get("active")).lower() == "true",
        )
    return catalogue


def resolve(symbol: str) -> Security:
    """The security behind ``symbol``, or a helpful ``NoMarketDataError``."""
    key = normalize_nepse_symbol(symbol)
    catalogue = load_catalog()
    security = catalogue.get(key)
    if security is not None:
        return security

    suggestions = difflib.get_close_matches(key, catalogue.keys(), n=3, cutoff=0.6)
    hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
    raise NoMarketDataError(
        symbol,
        detail=f"'{key}' is not a listed NEPSE security.{hint}",
    )


def get_profile(symbol: str) -> dict:
    """Issuer identity in the shape the rest of the graph expects."""
    security = resolve(symbol)
    return {
        "company_name": security.name,
        "sector": security.sector or "Unclassified",
        "industry": security.instrument_type or "Equity",
        "exchange": "NEPSE",
        "quote_type": security.instrument_type.upper() or "EQUITY",
        "symbol": security.symbol,
    }


def snapshot(symbol: str) -> dict:
    """Latest quote block for a security (close, 52-week range, volume)."""
    security = resolve(symbol)
    cached = _snapshots.get(security.symbol)
    if cached is not None and time.monotonic() - cached[0] < SNAPSHOT_TTL_SECONDS:
        return cached[1]

    payload = get_client().request_json(f"/api/nots/security/{security.security_id}")
    quote = dict(payload.get("securityMcsData") or {})
    quote["symbol"] = security.symbol
    quote["securityName"] = security.name
    quote["sector"] = security.sector
    quote["instrumentType"] = security.instrument_type
    with _snapshot_lock:
        _snapshots[security.symbol] = (time.monotonic(), quote)
    return quote


__all__ = [
    "Security",
    "normalize_nepse_symbol",
    "load_catalog",
    "resolve",
    "get_profile",
    "snapshot",
]
