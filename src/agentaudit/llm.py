"""Model factory.

Haiku 4.5 for development iteration and the bulk of trace runs; Sonnet 4.6 for
the final scored evaluation pass. Same primary/fallback discipline as Sage's
ClaudeAdapter — kept minimal here until real trace runs need it.
"""

from langchain_anthropic import ChatAnthropic
from langchain_core.callbacks import BaseCallbackHandler

DEV_MODEL = "claude-haiku-4-5"
EVAL_MODEL = "claude-sonnet-4-6"


def make_model(
    model: str = DEV_MODEL,
    *,
    max_tokens: int = 2048,
    temperature: float | None = None,
    callbacks: list[BaseCallbackHandler] | None = None,
) -> ChatAnthropic:
    # Agents run at default temperature (variance is part of what the harness
    # studies); the judge pins temperature=0 for reproducible scoring.
    # `callbacks` goes through the constructor, not `.with_config()` — the
    # latter returns a `RunnableBinding`, which fails `isinstance(...,
    # BaseChatModel)` checks some consumers (e.g. agentevals) require.
    kwargs: dict = {"model": model, "max_tokens": max_tokens}
    if temperature is not None:
        kwargs["temperature"] = temperature
    if callbacks is not None:
        kwargs["callbacks"] = callbacks
    return ChatAnthropic(**kwargs)
