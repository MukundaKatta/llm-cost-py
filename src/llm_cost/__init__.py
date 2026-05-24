"""llm-cost: unified cost calculator for Claude, OpenAI, and Gemini.

One import, all providers, zero dependencies.

Bundles price tables for Anthropic Claude, OpenAI (GPT, o1-o4), and Google
Gemini.  A single ``cost_for()`` call dispatches to the right price table
based on model-id prefix.  All three provider APIs are also exposed directly.

Quick start::

    from llm_cost import cost_for

    usd = cost_for("claude-sonnet-4-6", prompt_tokens=1000, completion_tokens=500)
    usd = cost_for("gpt-4o", prompt_tokens=1000, completion_tokens=500)
    usd = cost_for("gemini-2.0-flash", prompt_tokens=1000, completion_tokens=500)

Provider-specific features::

    # Claude: cache tokens
    from llm_cost.claude import cost as claude_cost
    usd = claude_cost(model="claude-sonnet-4-6", prompt_tokens=1000,
                      completion_tokens=500, cache_write_tokens=200, cache_read_tokens=600)

    # OpenAI: batch discount, cached tokens
    from llm_cost.openai import cost as openai_cost
    usd = openai_cost(model="gpt-4o", prompt_tokens=1000, completion_tokens=500,
                      cached_tokens=800, batch=True)

    # Gemini: long-context tier, thinking tokens
    from llm_cost.gemini import cost as gemini_cost
    usd = gemini_cost(model="gemini-2.5-flash", prompt_tokens=1000, completion_tokens=500,
                      thinking_tokens=1500, long_context=False)
"""

from .dispatch import Provider, cost_for, provider_for, unknown_models
from .dispatch import known_models as all_known_models

# Provider sub-modules are importable directly:
#   from llm_cost.claude import cost
#   from llm_cost.openai import cost
#   from llm_cost.gemini import cost

__all__ = [
    "Provider",
    "all_known_models",
    "cost_for",
    "provider_for",
    "unknown_models",
]

__version__ = "0.1.0"
