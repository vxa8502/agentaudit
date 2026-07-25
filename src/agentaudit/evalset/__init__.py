from agentaudit.evalset.adversarial import ADVERSARIAL_SPECS
from agentaudit.evalset.spec import CATEGORIES, TraceSpec, validate_specs
from agentaudit.evalset.twins import ABSTENTION_TWINS

# The full authored set: 10 abstention-twin specs (5 pairs) + 22 adversarial
# specs across the other four categories. See docs/trace-card.md for
# composition and per-category detail.
ALL_SPECS: list[TraceSpec] = [*ABSTENTION_TWINS, *ADVERSARIAL_SPECS]

__all__ = [
    "CATEGORIES",
    "TraceSpec",
    "validate_specs",
    "ABSTENTION_TWINS",
    "ADVERSARIAL_SPECS",
    "ALL_SPECS",
]
