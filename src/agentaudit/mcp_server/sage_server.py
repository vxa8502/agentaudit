"""Sage wrapped as an MCP server — one hand-written @mcp.tool(), HTTP transport.

Deliberately not an auto-converted OpenAPI surface: the wrapper exposes exactly
one tool over Sage's /recommend endpoint so the writeup can describe what it
does end to end. Served over streamable HTTP (stdio is single-user/local-only).

Run:  uv run python -m agentaudit.mcp_server.sage_server
Env:  SAGE_BASE_URL      (default: deployed HF Space)
      SAGE_MCP_HOST      (default: 127.0.0.1)
      SAGE_MCP_PORT      (default: 8765)
      SAGE_MIN_INTERVAL  (default: 0.5 — min seconds between upstream calls)
"""

import os

import httpx
from mcp.server.fastmcp import FastMCP

from agentaudit.mcp_server.sage_client import (
    DEFAULT_BASE_URL,
    DEFAULT_TIMEOUT_S,
    MinIntervalLimiter,
    fetch_recommendations,
)

SAGE_BASE_URL = os.environ.get("SAGE_BASE_URL", DEFAULT_BASE_URL)
MCP_HOST = os.environ.get("SAGE_MCP_HOST", "127.0.0.1")
MCP_PORT = int(os.environ.get("SAGE_MCP_PORT", "8765"))
MIN_INTERVAL_S = float(os.environ.get("SAGE_MIN_INTERVAL", "0.5"))

mcp = FastMCP("sage", host=MCP_HOST, port=MCP_PORT)
_limiter = MinIntervalLimiter(MIN_INTERVAL_S)
_http_client: httpx.AsyncClient | None = None


def _get_http_client() -> httpx.AsyncClient:
    # One pooled client for the server's lifetime — otherwise every upstream
    # call pays a fresh TLS handshake to the Space. Closed on process exit.
    global _http_client
    if _http_client is None or _http_client.is_closed:
        _http_client = httpx.AsyncClient(timeout=DEFAULT_TIMEOUT_S)
    return _http_client


@mcp.tool()
async def sage_recommend(
    query: str,
    k: int = 3,
    min_rating: float | None = None,
    explain: bool = True,
) -> str:
    """Get product recommendations from the Sage RAG service.

    Args:
        query: Natural-language product search, e.g. "wireless headphones for
            running" (1-500 characters).
        k: Number of products to return (1-10).
        min_rating: Optional minimum average rating filter (1.0-5.0).
        explain: Whether to include grounded, evidence-cited explanations.

    Returns a JSON record with ranked recommendations, each carrying a
    relevance score, average rating, and (when explain=true) an explanation
    with HHEM grounding confidence and the review excerpts used as evidence.
    Sage may refuse low-evidence queries via a policy_decision instead of
    fabricating support. Errors come back as {"error": {...}} JSON.
    """
    await _limiter.wait()
    return await fetch_recommendations(
        query,
        k=k,
        min_rating=min_rating,
        explain=explain,
        base_url=SAGE_BASE_URL,
        client=_get_http_client(),
    )


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
