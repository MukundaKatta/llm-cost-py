# llm-cost-py

Unified USD cost calculator for Claude, OpenAI GPT/o-series, and Google Gemini. One import, all providers, zero dependencies.

```python
from llm_cost import cost_for

cost_for("claude-sonnet-4-6", prompt_tokens=1000, completion_tokens=500)
cost_for("gpt-4o",            prompt_tokens=1000, completion_tokens=500)
cost_for("gemini-2.0-flash",  prompt_tokens=1000, completion_tokens=500)
```

## Install

```bash
pip install llm-cost
```

## Provider-specific args

```python
# Claude: cache pricing
cost_for("claude-sonnet-4-6", prompt_tokens=1000, completion_tokens=500,
         cache_write_tokens=200, cache_read_tokens=600)

# OpenAI: batch discount, cached tokens
cost_for("gpt-4o", prompt_tokens=1000, completion_tokens=500,
         cached_tokens=800, batch=True)

# Gemini: long-context tier, thinking tokens
cost_for("gemini-2.5-flash", prompt_tokens=1000, completion_tokens=500,
         thinking_tokens=1500, long_context=False)
```

## Direct provider access

```python
from llm_cost.claude import cost
from llm_cost.openai import cost
from llm_cost.gemini import cost
```

## Provider detection

```python
from llm_cost import provider_for, Provider

provider_for("claude-sonnet-4-6")  # Provider.ANTHROPIC
provider_for("gpt-4o")             # Provider.OPENAI
provider_for("gemini-2.0-flash")   # Provider.GOOGLE
```

## All known models

```python
from llm_cost import all_known_models
models = all_known_models()  # {model_id: Provider}
```

## Tests

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

## License

MIT.
