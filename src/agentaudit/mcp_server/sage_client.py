"""HTTP client for Sage's /recommend and /health endpoints.

Kept separate from the MCP server so the request/response shaping is unit
testable without a network. All failures come back as plain-language, typed
JSON strings for the model — never a raised exception or a raw stack trace.
No client-side input validation on purpose: Sage's own 422s are exactly the
malformed-argument evidence the eval harness wants to see in traces.

Known, accepted trust boundary: up to 200 chars of the upstream error body are
reflected into model context (a prompt-injection surface inherent to tool use
— and here, deliberately part of what the harness studies).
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
    """Client-side rate limiter: at most one request per `min_interval` seconds.

    MCP does not define 429/Retry-After semantics as of 2026, so the wrapper
    protects Sage's quota on its own side instead of trusting the protocol.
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
    """POST to Sage's /recommend and return the response for the model.

    Returns the raw JSON body on success (it carries the HHEM confidence and
    evidence fields the trace evaluator scores against). Non-200s, timeouts,
    and connection failures become typed JSON error strings.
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

    Scored eval runs must record this in trace metadata and hard-fail on
    degradation — the free-tier upstream suspends itself on inactivity, and a
    degraded Sage would otherwise be scored as agent failures.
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
