"""Factories for the Claude chat models (main and fast).

Nothing is constructed at import time; the graph receives the models via injection.
"""

from langchain_anthropic import ChatAnthropic

from assistant.config import Settings

# Output caps per request. The main model writes answers and tool calls; the fast model only
# produces small structured outputs (route, grade). Kept below the size where the SDK
# requires streaming for non-streaming calls.
MAIN_MAX_TOKENS = 16_000
FAST_MAX_TOKENS = 4_096


class MissingApiKeyError(RuntimeError):
    """Raised when a chat model is requested but no Anthropic API key is configured."""


def _require_api_key(settings: Settings) -> str:
    if settings.anthropic_api_key is None:
        raise MissingApiKeyError(
            "ANTHROPIC_API_KEY is not set. Add it to your .env file or environment "
            "to use the Claude models."
        )
    return settings.anthropic_api_key.get_secret_value()


def _build(settings: Settings, model: str, max_tokens: int) -> ChatAnthropic:
    # Sampling parameters (temperature etc.) are intentionally left at their defaults:
    # current Claude models reject non-default values.
    return ChatAnthropic(
        model=model,
        api_key=_require_api_key(settings),
        max_tokens=max_tokens,
    )


def get_chat_model(settings: Settings) -> ChatAnthropic:
    """Main model (`CLAUDE_MODEL`) for the research and answer nodes."""
    return _build(settings, settings.claude_model, MAIN_MAX_TOKENS)


def get_fast_chat_model(settings: Settings) -> ChatAnthropic:
    """Fast model (`CLAUDE_FAST_MODEL`) for the router and grader nodes."""
    return _build(settings, settings.claude_fast_model, FAST_MAX_TOKENS)
