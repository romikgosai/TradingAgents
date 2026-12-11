"""Analyse the session's open NEPSE positions and print the order tickets.

This is the live-driver companion to ``nepse_backtest.py``: same graph, same
NEPSE vendor, but one date (the last published session by default) and one
holding at a time. ``--holdings`` and ``--cash`` build a ``PortfolioContext``
so the portfolio manager sizes its call for the book that actually exists
rather than a hypothetical one.

Usage::

    python scripts/nepse_holdings.py --holdings NABIL=100,ADBL=50,HBL=20
    python scripts/nepse_holdings.py --holdings ... --as-of 2026-11-27 --run-id live-1130

Orders are never placed here. The output is the ticket a human reviews in the
broker's TMS before submitting.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
from pathlib import Path

from tradingagents.dataflows.config import set_config
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.portfolio import PortfolioContext, Position
from tradingagents.dataflows.vendors.nepse.client import session_date


def parse_holdings(raw: str) -> dict[str, int]:
    """Parse ``SYMBOL=QTY,SYMBOL=QTY`` into ``{symbol: qty}``."""
    holdings: dict[str, int] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        symbol, _, qty = item.partition("=")
        symbol = symbol.strip().upper()
        if not symbol or not qty.strip().isdigit():
            raise SystemExit(f"Bad holding {item!r}; expected SYMBOL=QTY")
        holdings[symbol] = int(qty)
    if not holdings:
        raise SystemExit("No holdings given")
    return holdings


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    set_config({})

    as_of = args.as_of or session_date()
    if not as_of:
        print("No published NEPSE session; pass --as-of.", file=sys.stderr)
        return 1

    holdings = parse_holdings(args.holdings)
    config = copy.deepcopy(DEFAULT_CONFIG)
    config.update(
        {
            "llm_provider": args.provider,
            "deep_think_llm": args.deep_think,
            "quick_think_llm": args.quick_think,
            "max_debate_rounds": args.debate_rounds,
            "max_risk_discuss_rounds": args.risk_rounds,
        }
    )
    if args.results_dir:
        config["results_dir"] = args.results_dir

    run_dir = Path(config["results_dir"]) / "holdings" / (args.run_id or as_of)
    run_dir.mkdir(parents=True, exist_ok=True)

    portfolio = PortfolioContext(
        cash=args.cash,
        currency="NPR",
        positions=[Position(ticker=symbol, quantity=qty) for symbol, qty in holdings.items()],
    )

    tickets = []
    for symbol, qty in holdings.items():
        title = f"{symbol} ({qty} shares, as of {as_of})"
        print(f"[{len(tickets) + 1}/{len(holdings)}] {title}", flush=True)
        try:
            graph = TradingAgentsGraph(debug=False, config=config)
            state, decision = graph.propagate(symbol, as_of, portfolio=portfolio)
        except Exception as exc:  # noqa: BLE001 - one failed name must not stop the book
            print(f"  failed: {type(exc).__name__}: {exc}", flush=True)
            tickets.append({"symbol": symbol, "qty": qty, "error": str(exc)})
            continue

        entry = {
            "symbol": symbol,
            "qty": qty,
            "as_of": as_of,
            "rating": decision,
            "trader_plan": state.get("trader_investment_plan", ""),
            "final_decision": state.get("final_trade_decision", ""),
        }
        (run_dir / f"{symbol}.json").write_text(json.dumps(entry, indent=2), encoding="utf-8")
        tickets.append(entry)
        print(f"  {decision}: {_first_line(entry['trader_plan'])}", flush=True)

    summary = run_dir / "summary.md"
    summary.write_text(_render(tickets, as_of), encoding="utf-8")
    print(f"\n{_render(tickets, as_of)}")
    print(f"\nWritten to {summary}")
    return 0


def _first_line(text: str) -> str:
    for line in (text or "").splitlines():
        line = line.replace("**", "").strip(" *#")
        if line:
            return line[:160]
    return "(no trader plan)"


def _render(tickets: list[dict], as_of: str) -> str:
    lines = [f"# Holdings review, {as_of}", "", "| Symbol | Shares | Rating | Ticket |", "| --- | --- | --- | --- |"]
    for ticket in tickets:
        if "error" in ticket:
            lines.append(f"| {ticket['symbol']} | {ticket['qty']} | ERROR | {ticket['error'][:80]} |")
            continue
        lines.append(
            f"| {ticket['symbol']} | {ticket['qty']} | {ticket['rating']} | {_first_line(ticket['trader_plan'])} |"
        )
    return "\n".join(lines)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdings", required=True, help="SYMBOL=QTY,SYMBOL=QTY")
    parser.add_argument(
        "--cash",
        type=float,
        default=None,
        help="free buying power to show the agents; omit when unknown",
    )
    parser.add_argument("--as-of", default=None, help="analysis date; defaults to the last session")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--provider", default="opencode")
    parser.add_argument("--deep-think", default="deepseek-v4.1-flash")
    parser.add_argument("--quick-think", default="deepseek-v4.1-flash")
    parser.add_argument("--debate-rounds", type=int, default=1)
    parser.add_argument("--risk-rounds", type=int, default=1)
    parser.add_argument("--results-dir", default=None)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
