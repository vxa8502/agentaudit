import asyncio
import json
import time

import httpx

from agentaudit.mcp_server.sage_client import (
    MinIntervalLimiter,
    fetch_health,
    fetch_recommendations,
    is_healthy,
)


def _client_returning(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _fetch(client, **kwargs) -> str:
    return asyncio.run(
        fetch_recommendations(kwargs.pop("query", "running headphones"), client=client, **kwargs)
    )


def test_success_passes_body_through_unchanged():
    payload = {"query": "running headphones", "recommendations": [], "returned_count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/recommend"
        assert json.loads(request.content) == {
            "query": "running headphones",
            "k": 3,
            "explain": True,
        }
        return httpx.Response(200, json=payload)

    assert json.loads(_fetch(_client_returning(handler))) == payload


def test_min_rating_becomes_filters_object():
    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["filters"] == {"min_rating": 4.5}
        return httpx.Response(200, json={})

    _fetch(_client_returning(handler), min_rating=4.5)


def test_upstream_500_becomes_typed_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "Internal server error", "query": "q"})

    result = json.loads(_fetch(_client_returning(handler)))
    assert result["error"]["type"] == "upstream_error"
    assert result["error"]["status"] == 500
    assert "Internal server error" in result["error"]["message"]


def test_validation_422_uses_fastapi_detail_shape():
    # FastAPI's validation layer emits {"detail": [...]}, not Sage's
    # {"error": ...} ErrorResponse (which only covers 408/500/503).
    detail = [{"loc": ["body", "k"], "msg": "ensure this value is <= 10", "type": "le"}]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(422, json={"detail": detail})

    result = json.loads(_fetch(_client_returning(handler), k=99))
    assert result["error"]["type"] == "invalid_arguments"
    assert result["error"]["status"] == 422
    assert "ensure this value" in result["error"]["message"]


def test_timeout_becomes_typed_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    result = json.loads(_fetch(_client_returning(handler)))
    assert result["error"]["type"] == "timeout"
    assert "retry shortly" in result["error"]["message"]


def test_connection_failure_becomes_unreachable():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    result = json.loads(_fetch(_client_returning(handler)))
    assert result["error"]["type"] == "unreachable"


def test_rate_limiter_spaces_out_calls():
    async def two_calls() -> float:
        limiter = MinIntervalLimiter(0.05)
        start = time.monotonic()
        await limiter.wait()
        await limiter.wait()
        return time.monotonic() - start

    assert asyncio.run(two_calls()) >= 0.05


def test_mcp_server_registers_sage_recommend():
    from agentaudit.mcp_server.sage_server import mcp

    tool_names = [t.name for t in asyncio.run(mcp.list_tools())]
    assert tool_names == ["sage_recommend"]


def test_fetch_health_passes_body_through():
    body = {"status": "healthy", "qdrant_connected": True, "llm_reachable": True}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/health"
        return httpx.Response(200, json=body)

    health = asyncio.run(fetch_health(client=_client_returning(handler)))
    assert health == body
    assert is_healthy(health)


def test_fetch_health_never_raises_on_connection_failure():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    health = asyncio.run(fetch_health(client=_client_returning(handler)))
    assert health["status"] == "unreachable"
    assert not is_healthy(health)
