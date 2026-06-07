"""Tests for llm-cost-py."""

from __future__ import annotations

import pytest

from llm_cost import Provider, all_known_models, cost_for, provider_for, unknown_models

# ---------------------------------------------------------------------------
# provider_for
# ---------------------------------------------------------------------------


def test_provider_claude():
    assert provider_for("claude-sonnet-4-6") == Provider.ANTHROPIC


def test_provider_claude_opus():
    assert provider_for("claude-opus-4-5") == Provider.ANTHROPIC


def test_provider_gpt4o():
    assert provider_for("gpt-4o") == Provider.OPENAI


def test_provider_gpt41():
    assert provider_for("gpt-4.1") == Provider.OPENAI


def test_provider_o1():
    assert provider_for("o1") == Provider.OPENAI


def test_provider_o3():
    assert provider_for("o3-mini") == Provider.OPENAI


def test_provider_o4():
    assert provider_for("o4-mini") == Provider.OPENAI


def test_provider_chatgpt_alias():
    assert provider_for("chatgpt-4o-latest") == Provider.OPENAI


def test_provider_embedding():
    assert provider_for("text-embedding-3-small") == Provider.OPENAI


def test_provider_gemini_flash():
    assert provider_for("gemini-2.0-flash") == Provider.GOOGLE


def test_provider_gemini_pro():
    assert provider_for("gemini-1.5-pro") == Provider.GOOGLE


def test_provider_gemma():
    assert provider_for("gemma-3-27b-it") == Provider.GOOGLE


def test_provider_unknown():
    assert provider_for("my-custom-model") == Provider.UNKNOWN


def test_provider_strips_whitespace():
    assert provider_for("  claude-sonnet-4-6  ") == Provider.ANTHROPIC


def test_provider_claude_bedrock_prefixed():
    # "anthropic." prefixed Bedrock id should still route to Anthropic
    assert provider_for("anthropic.claude-sonnet-4-5-v1:0") == Provider.ANTHROPIC


def test_provider_claude_bedrock_inference_profile():
    # Cross-region inference-profile prefixes (us./eu./apac./global.)
    assert provider_for("us.anthropic.claude-sonnet-4-5") == Provider.ANTHROPIC


def test_provider_claude_bedrock_arn():
    arn = "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-sonnet-4-5-v1:0"
    assert provider_for(arn) == Provider.ANTHROPIC


def test_provider_anthropic_hyphen_not_misrouted():
    # "anthropic-" (hyphen, not the "anthropic." Bedrock prefix) is not a Claude id
    assert provider_for("anthropic-but-not-claude") == Provider.UNKNOWN


# ---------------------------------------------------------------------------
# all_known_models
# ---------------------------------------------------------------------------


def test_known_models_is_dict():
    models = all_known_models()
    assert isinstance(models, dict)


def test_known_models_has_all_providers():
    models = all_known_models()
    providers = set(models.values())
    assert Provider.ANTHROPIC in providers
    assert Provider.OPENAI in providers
    assert Provider.GOOGLE in providers


def test_known_models_sorted():
    models = all_known_models()
    keys = list(models.keys())
    assert keys == sorted(keys)


def test_unknown_models_empty():
    """All price-table entries should be reachable by prefix routing."""
    mismatches = unknown_models()
    assert mismatches == [], f"Dispatch gaps: {mismatches}"


# ---------------------------------------------------------------------------
# cost_for — Claude
# ---------------------------------------------------------------------------


def test_cost_for_claude_basic():
    # claude-sonnet-4-6: $3.00/M prompt, $15.00/M completion
    # 1000 + 500 = 0.003 + 0.0075 = 0.0105
    usd = cost_for("claude-sonnet-4-6", prompt_tokens=1000, completion_tokens=500)
    assert usd == pytest.approx(0.0105)


def test_cost_for_claude_bedrock_matches_canonical():
    # A Bedrock-form id must price identically to its canonical name.
    canonical = cost_for("claude-sonnet-4-5", prompt_tokens=1000, completion_tokens=500)
    bedrock = cost_for(
        "anthropic.claude-sonnet-4-5-v1:0",
        prompt_tokens=1000,
        completion_tokens=500,
    )
    assert bedrock == pytest.approx(canonical)


def test_cost_for_claude_bedrock_arn():
    arn = "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-sonnet-4-5-v1:0"
    usd = cost_for(arn, prompt_tokens=1000, completion_tokens=500)
    assert usd == pytest.approx(0.0105)


def test_cost_for_claude_via_haiku():
    # claude-haiku-4-5 is cheap; just verify it dispatches without error
    usd = cost_for("claude-haiku-4-5", prompt_tokens=1000, completion_tokens=200)
    assert usd > 0


def test_cost_for_claude_cache_write():
    # cache_write_tokens billed at a premium
    no_cache = cost_for("claude-sonnet-4-6", prompt_tokens=1000, completion_tokens=0)
    with_write = cost_for(
        "claude-sonnet-4-6",
        prompt_tokens=1000,
        completion_tokens=0,
        cache_write_tokens=500,
    )
    assert with_write > no_cache


def test_cost_for_claude_cache_read():
    # cache_read_tokens are cheap
    no_cache = cost_for("claude-sonnet-4-6", prompt_tokens=1000, completion_tokens=0)
    with_read = cost_for(
        "claude-sonnet-4-6",
        prompt_tokens=1000,
        completion_tokens=0,
        cache_read_tokens=800,
    )
    assert with_read < no_cache


# ---------------------------------------------------------------------------
# cost_for — OpenAI
# ---------------------------------------------------------------------------


def test_cost_for_openai_gpt4o():
    # gpt-4o: $2.50/M + $10.00/M
    usd = cost_for("gpt-4o", prompt_tokens=1000, completion_tokens=500)
    assert usd == pytest.approx(0.0075)


def test_cost_for_openai_gpt4o_batch():
    normal = cost_for("gpt-4o", prompt_tokens=1000, completion_tokens=500)
    batched = cost_for("gpt-4o", prompt_tokens=1000, completion_tokens=500, batch=True)
    assert batched == pytest.approx(normal * 0.5)


def test_cost_for_openai_cached_tokens():
    full = cost_for("gpt-4o", prompt_tokens=1000, completion_tokens=500)
    cached = cost_for("gpt-4o", prompt_tokens=1000, completion_tokens=500, cached_tokens=1000)
    assert cached < full


def test_cost_for_openai_o1():
    usd = cost_for("o1", prompt_tokens=500, completion_tokens=100)
    assert usd == pytest.approx(0.0135)


def test_cost_for_openai_embedding():
    usd = cost_for(
        "text-embedding-3-small",
        prompt_tokens=1_000_000,
        completion_tokens=0,
    )
    assert usd == pytest.approx(0.02)


# ---------------------------------------------------------------------------
# cost_for — Gemini
# ---------------------------------------------------------------------------


def test_cost_for_gemini_flash():
    usd = cost_for("gemini-2.0-flash", prompt_tokens=1000, completion_tokens=200)
    assert usd == pytest.approx(0.00018)


def test_cost_for_gemini_long_context():
    short = cost_for("gemini-1.5-flash", prompt_tokens=200_000, completion_tokens=1000)
    long = cost_for(
        "gemini-1.5-flash",
        prompt_tokens=200_000,
        completion_tokens=1000,
        long_context=True,
    )
    assert long > short


def test_cost_for_gemini_thinking():
    no_think = cost_for("gemini-2.5-flash", prompt_tokens=1000, completion_tokens=500)
    with_think = cost_for(
        "gemini-2.5-flash",
        prompt_tokens=1000,
        completion_tokens=500,
        thinking_tokens=1500,
    )
    assert with_think > no_think


# ---------------------------------------------------------------------------
# cost_for — dispatch errors
# ---------------------------------------------------------------------------


def test_cost_for_unknown_model_raises_value_error():
    with pytest.raises(ValueError, match="Cannot determine provider"):
        cost_for("my-unknown-model-xyz", prompt_tokens=100, completion_tokens=50)


def test_cost_for_known_model_bad_id_raises_key_error():
    # Model id detected as Claude prefix but not in Claude's price table
    with pytest.raises(KeyError):
        cost_for("claude-does-not-exist-model", prompt_tokens=100, completion_tokens=50)


# ---------------------------------------------------------------------------
# cost_for — alias resolution end-to-end
# ---------------------------------------------------------------------------


def test_cost_for_claude_via_alias():
    # No Claude aliases in this test since claude-cost-py doesn't define many
    # Just verify canonical ids work
    usd = cost_for("claude-haiku-4-5", prompt_tokens=100, completion_tokens=50)
    assert usd > 0


def test_cost_for_openai_via_alias():
    alias = cost_for("gpt-4o-latest", prompt_tokens=1000, completion_tokens=500)
    canonical = cost_for("gpt-4o", prompt_tokens=1000, completion_tokens=500)
    assert alias == pytest.approx(canonical)


def test_cost_for_gemini_via_alias():
    alias = cost_for("gemini-pro", prompt_tokens=1000, completion_tokens=500)
    canonical = cost_for("gemini-1.0-pro", prompt_tokens=1000, completion_tokens=500)
    assert alias == pytest.approx(canonical)


# ---------------------------------------------------------------------------
# Provider sub-modules importable directly
# ---------------------------------------------------------------------------


def test_claude_submodule_importable():
    from llm_cost.claude import cost as c  # noqa: F401

    usd = c(model="claude-sonnet-4-6", prompt_tokens=100, completion_tokens=50)
    assert usd > 0


def test_openai_submodule_importable():
    from llm_cost.openai import cost as c  # noqa: F401

    usd = c(model="gpt-4o-mini", prompt_tokens=100, completion_tokens=50)
    assert usd > 0


def test_gemini_submodule_importable():
    from llm_cost.gemini import cost as c  # noqa: F401

    usd = c(model="gemini-2.0-flash", prompt_tokens=100, completion_tokens=50)
    assert usd > 0
