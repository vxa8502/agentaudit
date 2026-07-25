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
    # Agents run at the default temperature (their variance is part of what
    # the harness studies); the judge pins temperature=0 so scoring passes
    # are reproducible.
    #
    # `callbacks` is set via the constructor, not `.with_config(callbacks=)`
    # — the latter returns a `RunnableBinding`, which fails `isinstance(x,
    # BaseChatModel)` checks some consumers do (agentevals' judge param
    # among them), even though it behaves like the wrapped model at runtime.
    kwargs: dict = {"model": model, "max_tokens": max_tokens}
    if temperature is not None:
        kwargs["temperature"] = temperature
    if callbacks is not None:
        kwargs["callbacks"] = callbacks
    return ChatAnthropic(**kwargs)
