# Reproducible Python dependency environment (uv.lock-pinned) for the test
# suite (no API key needed) and the live demo gate (needs ANTHROPIC_API_KEY
# at `docker run` time). The base image tag is not digest-pinned, so the OS
# layer itself can drift between builds — dependency versions are pinned,
# not a byte-for-byte reproducibility guarantee.
FROM python:3.11-slim

RUN pip install --no-cache-dir uv

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project

COPY src/ src/
COPY tests/ tests/
COPY scripts/ scripts/
RUN uv sync --frozen

# Default: run the offline test suite (ScriptedChatModel fakes — green with
# no ANTHROPIC_API_KEY). Override the command to run a live gate instead:
#   docker run --rm -e ANTHROPIC_API_KEY=sk-... agentaudit \
#     uv run python scripts/demo.py --with-sage
CMD ["uv", "run", "pytest", "-q"]
