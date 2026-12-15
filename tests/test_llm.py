import pytest
from langchain_anthropic import ChatAnthropic

from assistant.llm import (
    FAST_MAX_TOKENS,
    MAIN_MAX_TOKENS,
    MissingApiKeyError,
    get_chat_model,
    get_fast_chat_model,
)


def test_main_model_uses_configured_name_and_key(make_settings):
    settings = make_settings(anthropic_api_key="sk-ant-fake", claude_model="claude-test-main")

    model = get_chat_model(settings)

    assert isinstance(model, ChatAnthropic)
    assert model.model == "claude-test-main"
    assert model.anthropic_api_key.get_secret_value() == "sk-ant-fake"
    assert model.max_tokens == MAIN_MAX_TOKENS


def test_fast_model_uses_configured_name(make_settings):
    settings = make_settings(anthropic_api_key="sk-ant-fake", claude_fast_model="claude-test-fast")

    model = get_fast_chat_model(settings)

    assert isinstance(model, ChatAnthropic)
    assert model.model == "claude-test-fast"
    assert model.max_tokens == FAST_MAX_TOKENS


def test_default_model_names(make_settings):
    settings = make_settings(anthropic_api_key="sk-ant-fake")

    assert get_chat_model(settings).model == "claude-sonnet-5-5"
    assert get_fast_chat_model(settings).model == "claude-haiku-5-5"


@pytest.mark.parametrize("factory", [get_chat_model, get_fast_chat_model])
def test_missing_api_key_raises_clear_error(make_settings, factory):
    settings = make_settings()

    with pytest.raises(MissingApiKeyError, match="ANTHROPIC_API_KEY"):
        factory(settings)
