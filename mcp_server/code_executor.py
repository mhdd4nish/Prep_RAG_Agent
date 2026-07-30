"""
MCP server: code execution tool.

Exposes a single tool, run_python_code, that actually executes a candidate's
Python answer and reports what really happened - stdout, stderr, whether it
raised, whether it timed out - instead of the judge only ever reading code
as text and guessing whether it's correct.

SECURITY NOTE, stated plainly rather than glossed over: this is process
isolation (subprocess + timeout + resource limits where the platform
supports them), NOT a real sandbox. It does not stop a determined
malicious payload from touching the filesystem or network from within the
subprocess - a real deployment would need a proper sandbox (gVisor,
Firecracker, a container with dropped capabilities and no network, etc).
This is adequate for "verify a candidate's own interview answer" in a
personal project, and is exactly the kind of tool an access-governance
layer (see the Saviynt ISAA-inspired design discussed earlier) should
treat as high-privilege and gate carefully, not something to expose to
arbitrary/untrusted input.

Run standalone for local testing:
    python mcp_server/code_executor.py

The agent talks to this over stdio via mcp_client/client.py - it launches
this script as a subprocess and communicates over stdin/stdout using the
MCP protocol, not a network port. No network access is required for the
MCP transport itself.
"""

import subprocess
import sys
import tempfile
import os

# `resource` is POSIX-only and does not exist on Windows at all - importing
# it unconditionally at module level crashes this script the instant it
# starts as a subprocess on Windows, before it can even respond to the MCP
# handshake. That crash closes the stdio pipe, which the client sees as a
# generic "Connection closed" error with no indication of the real cause.
if os.name == "posix":
    import resource
else:
    resource = None

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("code-executor")

EXECUTION_TIMEOUT_SECONDS = 8
MAX_OUTPUT_CHARS = 4000
MAX_MEMORY_BYTES = 256 * 1024 * 1024  # 256MB, best-effort (POSIX only)


def _limit_resources():
    """Applied in the child process before exec, via subprocess's
    preexec_fn. POSIX-only - see the is_posix check in run_python_code(),
    which ensures this is never even passed as preexec_fn on Windows."""
    if resource is None:
        return
    try:
        resource.setrlimit(resource.RLIMIT_AS, (MAX_MEMORY_BYTES, MAX_MEMORY_BYTES))
        resource.setrlimit(resource.RLIMIT_CPU, (EXECUTION_TIMEOUT_SECONDS, EXECUTION_TIMEOUT_SECONDS))
    except (ValueError, resource.error):
        pass  # best-effort; some limits aren't settable in every environment


@mcp.tool()
def run_python_code(code: str) -> dict:
    """Executes a Python code snippet in an isolated subprocess and
    returns what actually happened - stdout, stderr, exit status, and
    whether it timed out. Use this to verify a candidate's code answer
    actually runs and produces the output they claim, instead of judging
    code purely by reading it.

    Args:
        code: The Python source to execute.

    Returns:
        A dict with keys: success (bool), stdout (str), stderr (str),
        timed_out (bool), returncode (int | None).
    """
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(code)
        script_path = f.name

    is_posix = os.name == "posix"

    try:
        result = subprocess.run(
            [sys.executable, script_path],
            capture_output=True,
            text=True,
            timeout=EXECUTION_TIMEOUT_SECONDS,
            preexec_fn=_limit_resources if is_posix else None,
            stdin=subprocess.DEVNULL,  
        )
        return {
            "success": result.returncode == 0,
            "stdout": result.stdout[:MAX_OUTPUT_CHARS],
            "stderr": result.stderr[:MAX_OUTPUT_CHARS],
            "timed_out": False,
            "returncode": result.returncode,
        }
    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "stdout": "",
            "stderr": f"Execution exceeded {EXECUTION_TIMEOUT_SECONDS}s timeout.",
            "timed_out": True,
            "returncode": None,
        }
    finally:
        try:
            os.unlink(script_path)
        except OSError:
            pass


if __name__ == "__main__":
    mcp.run(transport="stdio")
