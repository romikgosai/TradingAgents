"""Vendor-neutral company identity.

The analysts' context block needs a company name, sector and instrument type.
That used to come from Yahoo's ``Ticker.info`` even when another vendor supplied
the prices, which is how a Nepali symbol could end up described by a US listing.
Identity now follows the configured price vendor.
"""

from __future__ import annotations

from tradingagents.dataflows.closes import configured_core_vendor


# Yahoo returns its own key names; the rest of the graph reads these.
_YAHOO_IDENTITY_KEYS = {
    "longName": "company_name",
    "shortName": "company_name",
    "sector": "sector",
    "industry": "industry",
    "exchange": "exchange",
    "quoteType": "quote_type",
}


def get_company_profile(ticker: str) -> dict:
    """Issuer identity: ``company_name``, ``sector``, ``industry``, ``exchange``, ``quote_type``.

    Both vendors answer in this shape, so the caller never has to know which one
    supplied the prices (or ask a second vendor that does not know the ticker).
    """
    if configured_core_vendor() == "nepse":
        from tradingagents.dataflows.vendors.nepse.catalog import get_profile

        return get_profile(ticker)

    from tradingagents.dataflows.vendors.yahoo.fundamentals import (
        get_company_profile as yahoo_profile,
    )

    info = yahoo_profile(ticker) or {}
    identity: dict[str, str] = {}
    for source_key, target_key in _YAHOO_IDENTITY_KEYS.items():
        value = info.get(source_key)
        if value and target_key not in identity:
            identity[target_key] = str(value)
    return identity


__all__ = ["get_company_profile"]
