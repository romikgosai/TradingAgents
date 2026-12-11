"""Floorsheet flow: who is actually buying and selling a NEPSE security.

Nepal has no options market, no meaningful short interest and no social-media
coverage of individual tickers, so the classic sentiment inputs are empty. What
does exist is the floorsheet: every contract of the session with buyer and
seller broker ids, quantity and amount. Aggregating that per broker shows
whether a move is broad-based or one desk accumulating, which is the closest
thing NEPSE offers to positioning data.

The endpoint serves only the latest session, so the cache file is per day.
"""

from __future__ import annotations

import logging
from datetime import date

import pandas as pd

from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.errors import NoMarketDataError
from tradingagents.dataflows.vendors.nepse.catalog import resolve
from tradingagents.dataflows.vendors.nepse.client import cache_dir, get_client
from tradingagents.dataflows.vendors.nepse.storage import age_seconds, read_frame, write_frame

logger = logging.getLogger(__name__)

PAGE_SIZE = 500
DEFAULT_MAX_PAGES = 120
CACHE_TTL_SECONDS = 600

COLUMNS = [
    "stockSymbol",
    "buyerMemberId",
    "sellerMemberId",
    "contractQuantity",
    "contractRate",
    "contractAmount",
    "businessDate",
]


def load_floorsheet(force: bool = False) -> pd.DataFrame:
    """Every contract of the latest session, cached for a few minutes."""
    day = date.today().isoformat()
    path = cache_dir() / f"floorsheet-{day}.csv"
    age = age_seconds(path)
    if not force and age is not None and age < CACHE_TTL_SECONDS:
        cached = read_frame(path)
        if cached is not None:
            return _as_frame(cached)

    frame = _download()
    if not frame.empty:
        write_frame(path, frame)
    return frame


def summarize_flow(ticker: str, max_pages: int | None = None) -> str:
    """Broker-level buy/sell concentration for one security, latest session."""
    security = resolve(ticker)
    frame = load_floorsheet() if max_pages is None else _download(max_pages)

    trades = frame[frame["stockSymbol"].astype(str).str.upper() == security.symbol]
    if trades.empty:
        raise NoMarketDataError(
            ticker,
            detail=f"{security.symbol} did not trade on the latest NEPSE session",
        )

    total_amount = float(trades["contractAmount"].sum())
    total_quantity = float(trades["contractQuantity"].sum())
    session = str(trades["businessDate"].iloc[0])

    buyers = _by_broker(trades, "buyerMemberId", "buyAmount", "buyContracts")
    sellers = _by_broker(trades, "sellerMemberId", "sellAmount", "sellContracts")
    flow = buyers.join(sellers, how="outer").fillna(0.0)
    flow["netAmount"] = flow["buyAmount"] - flow["sellAmount"]

    top_buyers = buyers.nlargest(5, "buyAmount")
    top_sellers = sellers.nlargest(5, "sellAmount")
    biggest_net_buyers = flow.nlargest(3, "netAmount")
    biggest_net_sellers = flow.nsmallest(3, "netAmount")

    buy_concentration = top_buyers["buyAmount"].sum() / total_amount if total_amount else 0.0
    sell_concentration = top_sellers["sellAmount"].sum() / total_amount if total_amount else 0.0

    lines = [
        f"## Floorsheet flow for {security.symbol} ({session})",
        f"- Contracts: {len(trades):,} | Quantity: {total_quantity:,.0f} shares | "
        f"Amount: NPR {total_amount:,.0f}",
        f"- Top-5 buyers took {buy_concentration:.1%} of the traded value; "
        f"top-5 sellers supplied {sell_concentration:.1%}.",
    ]

    lines.append("")
    lines.append("Largest buyers (broker id, bought, net of their own sells):")
    for broker, row in top_buyers.iterrows():
        net = float(flow.loc[broker, "netAmount"]) if broker in flow.index else 0.0
        lines.append(f"- Broker {broker}: NPR {row['buyAmount']:,.0f} (net NPR {net:+,.0f})")

    lines.append("")
    lines.append("Largest sellers:")
    for broker, row in top_sellers.iterrows():
        net = float(flow.loc[broker, "netAmount"]) if broker in flow.index else 0.0
        lines.append(f"- Broker {broker}: NPR {row['sellAmount']:,.0f} (net NPR {net:+,.0f})")

    lines.append("")
    lines.append("Net accumulation:")
    for broker, row in biggest_net_buyers.iterrows():
        lines.append(f"- Broker {broker} net bought NPR {row['netAmount']:,.0f}")
    for broker, row in biggest_net_sellers.iterrows():
        lines.append(f"- Broker {broker} net sold NPR {abs(row['netAmount']):,.0f}")

    lines.append("")
    lines.append(
        "Broker ids are NEPSE member numbers; a single desk dominating one side of a "
        "thin name is a concentration signal, not proof of informed flow."
    )
    return "\n".join(lines)


def _download(max_pages: int | None = None) -> pd.DataFrame:
    cap = int(max_pages or get_config().get("nepse_floorsheet_max_pages") or DEFAULT_MAX_PAGES)
    client = get_client()
    payload_id = client.payload_id("floorsheet")

    rows: list[dict] = []
    page = 0
    total_pages = 1
    while page < min(total_pages, cap):
        payload = client.request_json(
            "/api/nots/nepse-data/floorsheet",
            method="POST",
            params={"page": page, "size": PAGE_SIZE},
            payload={"id": payload_id},
        )
        if not isinstance(payload, dict):
            break
        block = payload.get("floorsheets") or {}
        content = block.get("content") or []
        rows.extend(content)
        total_pages = int(block.get("totalPages") or 1)
        if not content:
            break
        page += 1

    if page >= cap and cap < total_pages:
        logger.warning(
            "NEPSE floorsheet truncated at %d of %d pages; flow figures cover part of the session",
            cap,
            total_pages,
        )
    if not rows:
        raise NoMarketDataError("NEPSE", detail="floorsheet returned no contracts")
    return _as_frame(pd.DataFrame(rows))


def _by_broker(
    trades: pd.DataFrame, member_column: str, amount_column: str, count_column: str
) -> pd.DataFrame:
    grouped = (
        trades.groupby(member_column)
        .agg(**{amount_column: ("contractAmount", "sum"), count_column: ("contractAmount", "size")})
        .astype(float)
    )
    grouped.index = grouped.index.astype(str)
    grouped.index.name = "broker"
    return grouped


def _as_frame(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for column in COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.NA
    frame = frame[COLUMNS]
    for column in ("contractQuantity", "contractRate", "contractAmount"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
    frame["stockSymbol"] = frame["stockSymbol"].astype(str).str.upper()
    return frame


__all__ = ["load_floorsheet", "summarize_flow"]
