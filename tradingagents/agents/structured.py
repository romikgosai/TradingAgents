"""Shared helpers for invoking an agent with structured output and a graceful fallback.

The Portfolio Manager, Trader, and Research Manager all follow the same
canonical pattern:

1. At agent creation, wrap the LLM with ``with_structured_output(Schema)``
   so the model returns a typed Pydantic instance. If the provider does
   not support structured output (rare; mostly older Ollama models), the
   wrap is skipped and the agent uses free-text generation instead.
2. At invocation, run the structured call and render the result back to
   markdown. If the structured call itself fails for any reason
   (malformed JSON from a weak model, transient provider issue), fall
   back to a plain ``llm.invoke`` so the pipeline never blocks.

Centralising the pattern here keeps the agent factories small and ensures
all three agents log the same warnings when fallback fires.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, TypeVar

from pydantic import BaseModel

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# Schema-only structured output binds exactly one tool (the schema itself), so a
# model that reaches for a search tool emits an unknown tool call and the whole
# structured attempt is discarded for a free-text retry. Agents on this path
# state the constraint explicitly rather than relying on the binding alone
# (#1130).
NO_EXTERNAL_TOOLS = (
    "Use only the evidence provided in this prompt. Do not call external tools "
    "or search the web; if something is missing, say so explicitly."
)


def bind_structured(llm: Any, schema: type[T], agent_name: str) -> Any | None:
    """Return ``llm.with_structured_output(schema)`` or ``None`` if unsupported.

    Logs a warning when the binding fails so the user understands the agent
    will use free-text generation for every call instead of one-shot fallback.
    """
    try:
        return llm.with_structured_output(schema)
    except (NotImplementedError, AttributeError) as exc:
        logger.warning(
            "%s: provider does not support with_structured_output (%s); "
            "falling back to free-text generation",
            agent_name, exc,
        )
        return None


# Thinking models (DeepSeek V4.x, MiniMax M2.x) often reason their way to a
# correct answer and then write it as prose instead of calling the schema tool,
# which loses the typed result. Repeating the request with an explicit
# instruction recovers most of those turns without paying for a free-text
# answer that no downstream agent can parse.
TOOL_USE_NUDGE = (
    "Respond only by calling the provided tool with every required field "
    "filled in. Do not answer in prose."
)


def _nudged(prompt: Any) -> Any:
    """Return ``prompt`` with the tool-use instruction appended."""
    if isinstance(prompt, str):
        return f"{prompt}\n\n{TOOL_USE_NUDGE}"
    if isinstance(prompt, list):
        return [*prompt, {"role": "user", "content": TOOL_USE_NUDGE}]
    return prompt


def invoke_structured(structured_llm: Any | None, prompt: Any, agent_name: str) -> T | None:
    """Run the structured call; ``None`` when there is none or it fails.

    ``prompt`` is whatever the underlying LLM accepts (a string for chat
    invocations, a list of message dicts for chat models that take that
    shape), so a caller can forward the same value to its free-text fallback.
    A miss is retried once as a structured call with ``TOOL_USE_NUDGE`` before
    giving up, because a prose answer is a lost typed result -- not a bad one.
    """
    if structured_llm is None:
        return None
    last_error: Exception | None = None
    for attempt, candidate in enumerate((prompt, _nudged(prompt))):
        try:
            result = structured_llm.invoke(candidate)
            if result is None:
                # A thinking model can answer in plain text instead of calling
                # the tool, leaving the parser with nothing to return.
                raise ValueError("structured output returned no parsed result")
            return result
        except Exception as exc:
            last_error = exc
            logger.debug(
                "%s: structured-output attempt %d failed (%s)", agent_name, attempt + 1, exc
            )
    logger.warning(
        "%s: structured-output invocation failed (%s); falling back to free text",
        agent_name, last_error,
    )
    return None


def invoke_structured_or_freetext(
    structured_llm: Any | None,
    plain_llm: Any,
    prompt: Any,
    render: Callable[[T], str],
    agent_name: str,
) -> str:
    """Run the structured call and render to markdown; fall back to free-text on any failure."""
    result = invoke_structured(structured_llm, prompt, agent_name)
    if result is not None:
        return render(result)
    return plain_llm.invoke(prompt).content
