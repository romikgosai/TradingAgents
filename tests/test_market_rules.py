"""The NEPSE constraint block must reach the prompts, and only on NEPSE.

A plan the exchange cannot execute is not a plan: no shorts, a 15% daily band,
ten-share lots, T+2 settlement, limit/market orders only, and no margin. These
assert the block is gated on the configured market and that the rules a broker
would enforce are actually present in the rendered prompt.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

import tradingagents.agents.market_rules as rules
from tradingagents.agents.schemas import TraderAction, TraderProposal
from tradingagents.agents.trader.trader import create_trader


def _capturing_llm(captured: dict, result):
    structured = MagicMock()
    structured.invoke.side_effect = lambda prompt: (captured.__setitem__("prompt", prompt) or result)
    llm = MagicMock()
    llm.with_structured_output.return_value = structured
    return llm


def _prompt_text(prompt) -> str:
    if isinstance(prompt, str):
        return prompt
    parts = []
    for message in prompt:
        parts.append(message.get("content", "") if isinstance(message, dict) else getattr(message, "content", ""))
    return "\n".join(str(part) for part in parts)


@pytest.mark.unit
def test_the_rules_are_absent_for_a_market_they_do_not_describe(monkeypatch):
    monkeypatch.setattr(rules, "configured_core_vendor", lambda: "yfinance")

    assert rules.market_rules() == ""


@pytest.mark.unit
def test_the_rules_name_the_constraints_a_broker_enforces(monkeypatch):
    monkeypatch.setattr(rules, "configured_core_vendor", lambda: "nepse")

    block = rules.market_rules()

    for phrase in ("Long only.", "±15%", "10 shares", "T+2", "limit and market", "must be funded"):
        assert phrase in block, phrase


@pytest.mark.unit
def test_the_trader_is_told_not_to_buy_what_the_cash_cannot_fund(monkeypatch):
    monkeypatch.setattr(rules, "configured_core_vendor", lambda: "nepse")
    captured = {}
    llm = _capturing_llm(captured, TraderProposal(action=TraderAction.HOLD, reasoning="x"))

    create_trader(llm)(
        {
            "company_of_interest": "NABIL",
            "investment_plan": "**Recommendation**: Overweight",
            "market_report": "Close 557.00.",
            "portfolio_context": "Cash available: 2,867.52 NPR",
        }
    )

    prompt = _prompt_text(captured["prompt"])
    assert "Never propose a purchase larger than the cash shown" in prompt
