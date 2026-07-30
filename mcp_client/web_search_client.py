"""
MCP client wrapper for the web search tool. Mirrors mcp_client/client.py's
pattern for the code executor - launches mcp_server/web_search.py as a
subprocess and talks to it over stdio.
"""

import os
import sys
from contextlib import asynccontextmanager

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

_SERVER_SCRIPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "mcp_server",
    "web_search.py",
)


@asynccontextmanager
async def web_search_session():
    server_params = StdioServerParameters(
        command=sys.executable,  # see mcp_client/client.py for why not "python"
        args=[_SERVER_SCRIPT],
        env=os.environ.copy(),
    )
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


async def _call_search(session: ClientSession, query: str, max_results: int) -> dict:
    result = await session.call_tool("search_web", {"query": query, "max_results": max_results})
    if result.isError:
        return {"query": query, "provider": "unknown", "results": [], "found_results": False,
                "error": f"MCP tool call failed: {result.content}"}
    if result.structuredContent is not None:
        return result.structuredContent
    import json
    return json.loads(result.content[0].text)


async def search_web(query: str, max_results: int = 3) -> dict:
    """Convenience one-shot: opens a session, runs one search, closes it."""
    async with web_search_session() as session:
        return await _call_search(session, query, max_results)
