"""Provider dispatch: route a model id to the right cost calculator."""

from __future__ import annotations

from enum import Enum
from typing import Any

from .claude import DEFAULT_PRICING_TABLE as _CLAUDE_TABLE
from .claude import cost as _claude_cost
from .claude import normalize_model_id as _claude_normalize
from .gemini import DEFAULT_PRICING_TABLE as _GEMINI_TABLE
from .gemini import cost as _gemini_cost
from .openai import DEFAULT_PRICING_TABLE as _OPENAI_TABLE
from .openai import cost as _openai_cost


class Provider(Enum):
    """LLM provider enum."""

    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    GOOGLE = "google"
    UNKNOWN = "unknown"


# ---------------------------------------------------------------------------
# Model-id prefix routing
# ---------------------------------------------------------------------------

_CLAUDE_PREFIXES = ("claude-",)

_OPENAI_PREFIXES = (
    "gpt-",
    "o1",
    "o3",
    "o4",
    "chatgpt-",
    "text-embedding-",
    "text-davinci-",
)

_GEMINI_PREFIXES = (
    "gemini-",
    "gemma-",
)


def provider_for(model: str) -> Provider:
    """Return the :class:`Provider` enum for *model*.

    Determines the provider by checking the canonical model id against
    known prefixes.  Returns :attr:`Provider.UNKNOWN` when no prefix
    matches.

    Args:
        model: Raw or canonical model id.

    Returns:
        :class:`Provider` enum member.

    Example::

        >>> provider_for("claude-sonnet-4-6")
        <Provider.ANTHROPIC: 'anthropic'>
        >>> provider_for("gpt-4o")
        <Provider.OPENAI: 'openai'>
        >>> provider_for("gemini-2.0-flash")
        <Provider.GOOGLE: 'google'>
    """
    m = model.strip().lower()
    # Anthropic ids may arrive in Bedrock form (e.g. "anthropic.claude-...",
    # "us.anthropic.claude-...", or a full Bedrock ARN).  Canonicalise through
    # the Claude normaliser so cost_for() can price those forms instead of
    # rejecting them as UNKNOWN.
    canonical = _claude_normalize(m)
    for prefix in _CLAUDE_PREFIXES:
        if m.startswith(prefix) or canonical.startswith(prefix):
            return Provider.ANTHROPIC
    for prefix in _OPENAI_PREFIXES:
        if m.startswith(prefix):
            return Provider.OPENAI
    for prefix in _GEMINI_PREFIXES:
        if m.startswith(prefix):
            return Provider.GOOGLE
    return Provider.UNKNOWN


def known_models() -> dict[str, Provider]:
    """Return all canonical model ids across all providers (sorted)."""
    result: dict[str, Provider] = {}
    for m in sorted(_CLAUDE_TABLE):
        result[m] = Provider.ANTHROPIC
    for m in sorted(_OPENAI_TABLE):
        result[m] = Provider.OPENAI
    for m in sorted(_GEMINI_TABLE):
        result[m] = Provider.GOOGLE
    return dict(sorted(result.items()))


def unknown_models() -> list[str]:
    """Models in the price tables that no prefix rule maps to.

    Should be empty for a well-maintained dispatch table.  Exposed so the
    test suite can assert the lists stay in sync.
    """
    mismatches = []
    for m in _CLAUDE_TABLE:
        if provider_for(m) is not Provider.ANTHROPIC:
            mismatches.append(f"claude:{m}")
    for m in _OPENAI_TABLE:
        if provider_for(m) is not Provider.OPENAI:
            mismatches.append(f"openai:{m}")
    for m in _GEMINI_TABLE:
        if provider_for(m) is not Provider.GOOGLE:
            mismatches.append(f"gemini:{m}")
    return mismatches


# ---------------------------------------------------------------------------
# Unified cost_for
# ---------------------------------------------------------------------------


def cost_for(
    model: str,
    *,
    prompt_tokens: int,
    completion_tokens: int,
    # Claude-specific
    cache_write_tokens: int = 0,
    cache_read_tokens: int = 0,
    # OpenAI-specific
    cached_tokens: int = 0,
    batch: bool = False,
    # Gemini-specific
    thinking_tokens: int = 0,
    grounding_requests: int = 0,
    long_context: bool = False,
    # Shared
    pricing_table: dict[str, Any] | None = None,
) -> float:
    """Calculate the USD cost of an LLM call, auto-dispatching by provider.

    Accepts provider-specific keyword arguments; irrelevant ones are ignored
    for the dispatched provider.

    Args:
        model: Model id (aliases resolved automatically).
        prompt_tokens: Total prompt (input) token count.
        completion_tokens: Completion (output) token count.
        cache_write_tokens: (Claude) Tokens written to the prompt cache.
        cache_read_tokens: (Claude) Tokens read from the prompt cache.
        cached_tokens: (OpenAI) Prompt tokens served from cache.
        batch: (OpenAI) Whether the Batch API was used (50 % discount).
        thinking_tokens: (Gemini) Chain-of-thought token count.
        grounding_requests: (Gemini) Number of Google Search grounding calls.
        long_context: (Gemini) Whether to use the >128 k pricing tier.
        pricing_table: Optional dict override passed to the underlying
            provider calculator.

    Returns:
        Cost in USD as a ``float``.

    Raises:
        ValueError: If the provider cannot be determined from the model id.
        KeyError: If the model is not in the price table.

    Example::

        >>> from llm_cost import cost_for
        >>> round(cost_for("gpt-4o-mini", prompt_tokens=1000, completion_tokens=200), 8)
        0.00027
    """
    prov = provider_for(model)

    if prov is Provider.ANTHROPIC:
        return _claude_cost(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cache_write_tokens=cache_write_tokens,
            cache_read_tokens=cache_read_tokens,
            pricing_table=pricing_table,
        )

    if prov is Provider.OPENAI:
        return _openai_cost(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            batch=batch,
            pricing_table=pricing_table,
        )

    if prov is Provider.GOOGLE:
        return _gemini_cost(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            thinking_tokens=thinking_tokens,
            grounding_requests=grounding_requests,
            long_context=long_context,
            pricing_table=pricing_table,
        )

    raise ValueError(
        f"Cannot determine provider for model {model!r}. "
        "Pass a pricing_table and use the provider-specific cost() directly."
    )
