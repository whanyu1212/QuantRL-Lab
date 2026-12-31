"""Exercise LiteLLM response handling without contacting a provider."""

from unittest.mock import patch

import pytest


def test_function_and_custom_tool_responses(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    litellm = pytest.importorskip("litellm")
    from quantrl_lab.screening import LLMStockScreener

    calls = [
        {"id": "a", "type": "function", "function": {"name": "price", "arguments": "{}"}},
        {"id": "b", "type": "custom", "custom": {"name": "lookup", "input": "AAPL"}},
    ]
    response = litellm.ModelResponse(choices=[{"message": {"role": "assistant", "tool_calls": calls}}])
    screener = LLMStockScreener("test", validate_on_init=False)
    with patch("quantrl_lab.screening.llm_hedge_screener.completion", return_value=response):
        summary = screener.run("test")
    assert "Tool: price, Args: {}" in summary
    assert "Tool: lookup, Input: AAPL" in summary
