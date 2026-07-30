"""
Access governance for the agent's own MCP tool privileges.

Applies IGA (identity governance and administration) concepts - studied
through Saviynt's ISAA coursework - to a concrete, real privilege boundary
this project actually has: which MCP tools a graph node is allowed to
invoke, and how often, within a session.

Four concepts, each with a real, checkable implementation here, not just
a naming exercise:

- BIRTHRIGHT ACCESS: retrieval (the hybrid FAISS+BM25 lookup) is granted
  to every session by default, no request needed - it's read-only,
  low-risk, and the core function of the app.
- ELEVATED ACCESS: code_execution and web_search are NOT granted by
  default. Every single invocation must pass check_access() first, which
  enforces a per-session usage cap (see .env: MAX_CODE_EXECUTIONS_PER_SESSION,
  MAX_WEB_SEARCHES_PER_SESSION).

  What these caps are actually for, stated honestly: this is a single-user
  local tool, not a multi-tenant service - there's no other tenant's
  budget being protected here. The real purpose is a circuit breaker
  against a RUNAWAY BUG (e.g. an infinite retry loop accidentally calling
  a tool hundreds of times), not a security boundary against an
  adversarial user. Because of that, the defaults are set comfortably
  ABOVE the legitimate ceiling for a full session, not tight against it:
  with `all` 8 topics and up to MAX_RETRIES=3 attempts per topic, a
  genuinely legitimate session could need up to ~9 code executions (3
  code-native topics x 3 attempts) and ~15 web searches (5 conceptual
  topics x 3 attempts). Defaults of 20 and 30 leave real headroom above
  that so the limits never interfere with normal use, while still
  existing as a backstop against something clearly broken (e.g. 100+
  calls in one session).
- ZERO-TRUST RE-VALIDATION: check_access() re-queries the audit log fresh
  on every call. There is no in-memory "already approved this session"
  flag that a later call could reuse - each request is evaluated against
  current real usage, read from disk, every time.
- ACCESS CERTIFICATION: every grant AND denial is logged to
  access_log.db, queryable for a full audit trail (see
  certification_report() and evaluation/dashboard.py's display of it).

SEGREGATION OF DUTIES: the node that can request/receive elevated tool
access (execute_candidate_code, verify_technical_claim) is architecturally
separate from the node that decides whether the candidate's session
passes or fails (decide_next, evaluate_answer). decide_next never imports
or calls anything in this module - it has no path to grant itself tool
access, and nothing in this module can influence pass/fail scoring
directly. This isn't enforced by a runtime check (there's nothing to
check - it's a structural property of which modules import which), so
it's stated here explicitly as a design invariant: if you ever add a call
from decide_next or evaluate_answer into this module, you've broken SoD.
"""

import os
import sqlite3
import time

DB_PATH = os.path.join(os.path.dirname(__file__), "access_log.db")

BIRTHRIGHT_TOOLS = {"retrieval"}
ELEVATED_TOOLS = {"code_execution", "web_search"}

MAX_CODE_EXECUTIONS_PER_SESSION = int(os.getenv("MAX_CODE_EXECUTIONS_PER_SESSION", 20))
MAX_WEB_SEARCHES_PER_SESSION = int(os.getenv("MAX_WEB_SEARCHES_PER_SESSION", 30))

_LIMITS = {
    "code_execution": MAX_CODE_EXECUTIONS_PER_SESSION,
    "web_search": MAX_WEB_SEARCHES_PER_SESSION,
}


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS access_log (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp       TEXT NOT NULL,
            session_id      TEXT NOT NULL,
            tool_name       TEXT NOT NULL,
            requesting_node TEXT NOT NULL,
            decision        TEXT NOT NULL,
            reason          TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def _current_usage(session_id: str, tool_name: str) -> int:
    """Re-queries actual granted usage from disk - the zero-trust part.
    No in-memory counter that could go stale or be bypassed by a second
    code path; this is the one source of truth for 'how many times has
    this session already used this tool'."""
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute(
        "SELECT COUNT(*) FROM access_log WHERE session_id = ? AND tool_name = ? AND decision = 'GRANTED'",
        (session_id, tool_name),
    ).fetchone()
    conn.close()
    return row[0] if row else 0


def check_access(session_id: str, tool_name: str, requesting_node: str) -> tuple[bool, str]:
    """The policy enforcement point. Every elevated-tool call in nodes.py
    must go through this before actually invoking the MCP client. Returns
    (granted: bool, reason: str) and logs the decision either way -
    denials are logged too, since a certification report that only shows
    grants can't answer 'was anything ever denied, and why'."""
    init_db()

    if tool_name in BIRTHRIGHT_TOOLS:
        granted, reason = True, "birthright access - no request needed"
    elif tool_name not in ELEVATED_TOOLS:
        granted, reason = False, f"unknown tool '{tool_name}' - not in any defined privilege tier"
    else:
        used = _current_usage(session_id, tool_name)
        limit = _LIMITS[tool_name]
        if used < limit:
            granted, reason = True, f"within session limit ({used + 1}/{limit})"
        else:
            granted, reason = False, f"session limit reached ({used}/{limit})"

    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO access_log (timestamp, session_id, tool_name, requesting_node, decision, reason) VALUES (?, ?, ?, ?, ?, ?)",
        (
            time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            session_id,
            tool_name,
            requesting_node,
            "GRANTED" if granted else "DENIED",
            reason,
        ),
    )
    conn.commit()
    conn.close()

    return granted, reason


def certification_report(session_id: str | None = None) -> dict:
    """Access certification: a reviewable summary of every grant/denial,
    matching the ISAA concept of periodic access review - who requested
    what, how often, and whether it was allowed. Filterable to one
    session or across all of them."""
    init_db()
    conn = sqlite3.connect(DB_PATH)
    query = "SELECT tool_name, requesting_node, decision, COUNT(*) as count FROM access_log"
    params = ()
    if session_id:
        query += " WHERE session_id = ?"
        params = (session_id,)
    query += " GROUP BY tool_name, requesting_node, decision ORDER BY tool_name, decision"
    rows = conn.execute(query, params).fetchall()
    conn.close()

    return {
        "session_id": session_id or "all sessions",
        "breakdown": [
            {"tool": r[0], "node": r[1], "decision": r[2], "count": r[3]}
            for r in rows
        ],
    }
