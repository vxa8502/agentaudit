"""Load Sage's MCP tools into LangChain tool objects for the graph."""

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

DEFAULT_SAGE_MCP_URL = "http://127.0.0.1:8765/mcp"


async def load_sage_tools(url: str = DEFAULT_SAGE_MCP_URL) -> list[BaseTool]:
    client = MultiServerMCPClient(
        {"sage": {"transport": "streamable_http", "url": url}}
    )
    return await client.get_tools()
