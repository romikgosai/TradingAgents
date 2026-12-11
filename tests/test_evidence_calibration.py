"""The rating agents must hear the same evidence discipline (#NEPSE calibration).

The Aug-Oct 2026 NEPSE backtest rated 21 of 25 cells bearish and never said
Overweight, while the same scrips beat the index by 1.9% over the next five
sessions. The reports attributed it to missing fundamentals being read as a
bearish finding. These tests pin the correction to the rendered prompts, so a
later prompt edit cannot quietly drop it.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from tradingagents.agents.evidence import CALIBRATION, DATA_GAP_RULE
from tradingagents.agents.managers.portfolio_manager import create_portfolio_manager
from tradingagents.agents.managers.research_manager import create_research_manager
from tradingagents.agents.researchers.bear_researcher import create_bear_researcher
from tradingagents.agents.researchers.bull_researcher import create_bull_researcher
from tradingagents.agents.risk_mgmt.conservative_debator import create_conservative_debator


def _capturing_llm(captured: dict, result="analysis"):
    structured = MagicMock()
    structured.invoke.side_effect = lambda prompt: (
        captured.__setitem__("prompt", prompt) or result
    )
    llm = MagicMock()
    llm.with_structured_output.return_value = structured
    llm.invoke.side_effect = lambda prompt: (
        captured.__setitem__("prompt", prompt) or MagicMock(content=result)
    )
    return llm


def _prompt_text(prompt) -> str:
    if isinstance(prompt, str):
        return prompt
    parts = []
    for m in prompt:
        parts.append(m.get("content", "") if isinstance(m, dict) else getattr(m, "content", ""))
    return "\n".join(str(p) for p in parts)


def _debate_state():
    return {
        "history": "h",
        "bull_history": "b",
        "bear_history": "r",
        "current_response": "prior",
        "count": 1,
    }


def _report_state():
    return {
        "company_of_interest": "NABIL",
        "market_report": "Close 557.",
        "sentiment_report": "No sources.",
        "news_report": "None.",
        "fundamentals_report": "DATA_UNAVAILABLE",
        "investment_debate_state": _debate_state(),
    }


def test_the_bear_must_not_use_a_data_gap_as_evidence():
    captured = {}
    create_bear_researcher(_capturing_llm(captured))(_report_state())
    assert DATA_GAP_RULE in _prompt_text(captured["prompt"])


def test_the_bull_hears_the_same_rule():
    captured = {}
    create_bull_researcher(_capturing_llm(captured))(_report_state())
    assert DATA_GAP_RULE in _prompt_text(captured["prompt"])


def test_the_research_manager_is_told_to_calibrate():
    from tradingagents.agents.schemas import PortfolioRating, ResearchPlan

    captured = {}
    llm = _capturing_llm(
        captured,
        ResearchPlan(recommendation=PortfolioRating.HOLD, rationale="x", strategic_actions="y"),
    )
    create_research_manager(llm)(_report_state())
    text = _prompt_text(captured["prompt"])
    assert CALIBRATION in text
    assert DATA_GAP_RULE in text


def test_the_portfolio_manager_is_told_to_calibrate():
    from tradingagents.agents.schemas import PortfolioDecision, PortfolioRating

    captured = {}
    llm = _capturing_llm(
        captured,
        PortfolioDecision(
            rating=PortfolioRating.HOLD, executive_summary="x", investment_thesis="y"
        ),
    )
    state = _report_state()
    state.update(
        {
            "investment_plan": "plan",
            "trader_investment_plan": "trader plan",
            "risk_debate_state": {
                "history": "h",
                "aggressive_history": "a",
                "conservative_history": "c",
                "neutral_history": "n",
                "current_aggressive_response": "",
                "current_conservative_response": "",
                "current_neutral_response": "",
                "latest_speaker": "Neutral",
                "count": 1,
            },
        }
    )
    create_portfolio_manager(llm)(state)
    assert CALIBRATION in _prompt_text(captured["prompt"])


def test_the_conservative_seat_also_hears_the_rule():
    captured = {}
    state = _report_state()
    state.update(
        {
            "trader_investment_plan": "trader plan",
            "risk_debate_state": {
                "history": "h",
                "aggressive_history": "a",
                "conservative_history": "c",
                "neutral_history": "n",
                "current_aggressive_response": "agg",
                "current_conservative_response": "",
                "current_neutral_response": "neu",
                "latest_speaker": "Neutral",
                "count": 1,
            },
        }
    )
    create_conservative_debator(_capturing_llm(captured))(state)
    assert DATA_GAP_RULE in _prompt_text(captured["prompt"])


@pytest.mark.parametrize("block", [CALIBRATION, DATA_GAP_RULE])
def test_the_blocks_survive_f_string_braces(block):
    """Both blocks are interpolated into f-strings; a stray brace breaks the run."""
    rendered = f"{block}"
    assert rendered == block
