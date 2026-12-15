"""Token usage and tool-call counting via LangChain callbacks, plus a rough cost estimate."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

# USD per million tokens (input, output), Anthropic first-party list prices as of 2026-11
# (claude-api skill). Only for an *estimate* in the report: prompt caching, long-context tiers and
# batch discounts are ignored. Models not listed here get no cost estimate.
PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}

UNKNOWN_MODEL = "unknown"
TOKEN_FIELDS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_creation_tokens")


def _model_name(message: Any, llm_output: Mapping[str, Any] | None) -> str:
    metadata = getattr(message, "response_metadata", None) or {}
    name = metadata.get("model_name") or metadata.get("model")
    if not name and llm_output:
        name = llm_output.get("model_name") or llm_output.get("model")
    return str(name) if name else UNKNOWN_MODEL


class UsageTracker(BaseCallbackHandler):
    """Collects token usage per model and the tool calls of one graph run.

    Pass it in `config["callbacks"]`; LangGraph propagates it to every model and tool call inside
    the nodes. Usage comes from `AIMessage.usage_metadata` (set by langchain-anthropic).
    """

    run_inline = True  # called on the event loop, not in an executor thread (no races)

    def __init__(self) -> None:
        self.usage: dict[str, dict[str, int]] = defaultdict(lambda: dict.fromkeys(TOKEN_FIELDS, 0))
        self.llm_calls = 0
        self.tool_calls: list[dict[str, Any]] = []

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        for generations in response.generations:
            for generation in generations:
                message = getattr(generation, "message", None)
                usage = getattr(message, "usage_metadata", None)
                self.llm_calls += 1
                if not usage:
                    continue
                bucket = self.usage[_model_name(message, response.llm_output)]
                bucket["input_tokens"] += int(usage.get("input_tokens") or 0)
                bucket["output_tokens"] += int(usage.get("output_tokens") or 0)
                details = usage.get("input_token_details") or {}
                bucket["cache_read_tokens"] += int(details.get("cache_read") or 0)
                bucket["cache_creation_tokens"] += int(details.get("cache_creation") or 0)

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        name = (serialized or {}).get("name") or kwargs.get("name") or "tool"
        args = inputs if isinstance(inputs, dict) else {"input": input_str}
        # Tool calls from the graph carry the full ToolCall dict; keep only the arguments.
        if "args" in args and "name" in args:
            args = args["args"]
        self.tool_calls.append({"name": name, "args": dict(args)})

    def as_dict(self) -> dict[str, dict[str, int]]:
        return {model: dict(counts) for model, counts in self.usage.items()}


def merge_usage(*usages: Mapping[str, Mapping[str, int]]) -> dict[str, dict[str, int]]:
    """Sum several `{model: {field: tokens}}` mappings."""
    total: dict[str, dict[str, int]] = {}
    for usage in usages:
        for model, counts in usage.items():
            bucket = total.setdefault(model, dict.fromkeys(TOKEN_FIELDS, 0))
            for name in TOKEN_FIELDS:
                bucket[name] += int(counts.get(name, 0))
    return total


def estimate_cost(usage: Mapping[str, Mapping[str, int]]) -> float | None:
    """Rough USD cost of the usage; None if any model with tokens has no known price."""
    cost = 0.0
    for model, counts in usage.items():
        tokens = int(counts.get("input_tokens", 0)) + int(counts.get("output_tokens", 0))
        if tokens == 0:
            continue
        prices = PRICES_PER_MTOK.get(model)
        if prices is None:
            return None
        cost += counts.get("input_tokens", 0) * prices[0] / 1e6
        cost += counts.get("output_tokens", 0) * prices[1] / 1e6
    return round(cost, 4)
