"""HTTP client for Sage's /recommend and /health endpoints.

Separate from the MCP server so request/response shaping is unit-testable
without a network. Failures come back as typed JSON strings, never a
raised exception. No client-side arg validation on purpose — Sage's own
422s are the malformed-argument evidence the harness wants in traces.

Trust boundary, accepted: up to 200 chars of the upstream error body
reflect into model context — a prompt-injection surface this harness
deliberately studies.
"""

import asyncio
import json
import time

import httpx

from agentaudit.errors import typed_tool_error

DEFAULT_BASE_URL = "https://vxa8502-sage.hf.space"
DEFAULT_TIMEOUT_S = 30.0
_MAX_REFLECTED_CHARS = 200


class MinIntervalLimiter:
    """Client-side rate limiter: at most one request per `min_interval` seconds
    — MCP defines no 429/Retry-After semantics, so this protects Sage's quota
    without relying on the protocol.
    """

    def __init__(self, min_interval: float):
        self._min_interval = min_interval
        self._lock = asyncio.Lock()
        self._next_allowed = 0.0

    async def wait(self) -> None:
        async with self._lock:
            now = time.monotonic()
            delay = self._next_allowed - now
            self._next_allowed = max(now, self._next_allowed) + self._min_interval
        if delay > 0:
            await asyncio.sleep(delay)


def _upstream_message(response: httpx.Response) -> str:
    """Extract a short human-readable error from an upstream response body.

    Sage's own ErrorResponse uses {"error": ...} (408/500/503); FastAPI's
    validation layer uses {"detail": [...]} (422). Fall back to raw text.
    """
    try:
        data = response.json()
        message = data.get("error") or data.get("detail") or response.text
    except (json.JSONDecodeError, ValueError, AttributeError):
        message = response.text
    if not isinstance(message, str):
        message = json.dumps(message)
    return message[:_MAX_REFLECTED_CHARS]


async def fetch_recommendations(
    query: str,
    k: int = 3,
    min_rating: float | None = None,
    explain: bool = True,
    *,
    base_url: str = DEFAULT_BASE_URL,
    timeout: float = DEFAULT_TIMEOUT_S,
    client: httpx.AsyncClient | None = None,
) -> str:
    """POST to Sage's /recommend; return raw JSON on success (carries HHEM
    confidence/evidence for the scorer) or a typed JSON error string on
    timeout/non-200/connection failure.
    """
    body: dict = {"query": query, "k": k, "explain": explain}
    if min_rating is not None:
        body["filters"] = {"min_rating": min_rating}

    owns_client = client is None
    if owns_client:
        client = httpx.AsyncClient(timeout=timeout)
    try:
        response = await client.post(f"{base_url.rstrip('/')}/recommend", json=body)
    except httpx.TimeoutException:
        return typed_tool_error(
            "timeout", f"sage did not respond within {timeout:.0f}s; retry shortly"
        )
    except httpx.HTTPError as exc:
        return typed_tool_error("unreachable", f"could not reach sage: {exc.__class__.__name__}")
    finally:
        if owns_client:
            await client.aclose()

    if response.status_code == 200:
        return response.text

    message = _upstream_message(response)
    if response.status_code == 422:
        return typed_tool_error(
            "invalid_arguments", f"sage rejected the request arguments: {message}", status=422
        )
    return typed_tool_error(
        "upstream_error",
        f"sage upstream error ({message}); retry shortly",
        status=response.status_code,
    )


async def fetch_health(
    *,
    base_url: str = DEFAULT_BASE_URL,
    timeout: float = 10.0,
    client: httpx.AsyncClient | None = None,
) -> dict:
    """GET Sage's /health for pre-flight checks. Never raises.

    Scored runs must record this and hard-fail on degradation — the
    free-tier upstream self-suspends on inactivity, which would otherwise
    score as an agent failure.
    """
    owns_client = client is None
    if owns_client:
        client = httpx.AsyncClient(timeout=timeout)
    try:
        response = await client.get(f"{base_url.rstrip('/')}/health")
    except httpx.HTTPError as exc:
        return {"status": "unreachable", "error": exc.__class__.__name__}
    finally:
        if owns_client:
            await client.aclose()
    try:
        return response.json()
    except (json.JSONDecodeError, ValueError):
        return {"status": "malformed", "error": response.text[:_MAX_REFLECTED_CHARS]}


def is_healthy(health: dict) -> bool:
    return health.get("status") == "healthy"
