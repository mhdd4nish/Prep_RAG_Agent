"""
MCP client wrapper for the code-execution tool.

Launches mcp_server/code_executor.py as a subprocess and talks to it over
stdio using the MCP protocol - this is local process communication, not a
network call, so it works entirely offline once the mcp package and its
dependencies are installed.

This is intentionally a thin wrapper with one function, not a general
MCP client abstraction - the point right now is giving the graph one real
dynamic tool call to reason about (and, later, to govern), not building a
generic multi-server MCP integration layer.
"""

import os
import sys
from contextlib import asynccontextmanager

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

_SERVER_SCRIPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "mcp_server",
    "code_executor.py",
)


@asynccontextmanager
async def code_executor_session():
    """Async context manager yielding a live MCP ClientSession connected
    to the code-executor server. Usage:

        async with code_executor_session() as session:
            result = await run_code(session, "print(1+1)")
    """
    server_params = StdioServerParameters(
  
        command=sys.executable,
        args=[_SERVER_SCRIPT],

        env=os.environ.copy(),
    )
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


async def run_code(session: ClientSession, code: str) -> dict:
    """Calls the run_python_code tool on an already-open session and
    returns the parsed result dict (success, stdout, stderr, timed_out,
    returncode)."""
    result = await session.call_tool("run_python_code", {"code": code})

    if result.isError:
        return {
            "success": False,
            "stdout": "",
            "stderr": f"MCP tool call failed: {result.content}",
            "timed_out": False,
            "returncode": None,
        }

    if result.structuredContent is not None:
        return result.structuredContent
    import json
    return json.loads(result.content[0].text)


async def execute_candidate_code(code: str) -> dict:
    """Convenience one-shot: opens a session, runs one snippet, closes it.
    Fine for the "verify one code answer per turn" use case here; a
    higher-throughput caller should reuse code_executor_session() across
    multiple calls instead of paying subprocess-startup cost every time."""
    async with code_executor_session() as session:
        return await run_code(session, code)
