"""
MCP server: web search tool, for verifying technical claims made in
design/architecture answers against live, current sources - the
complement to code_executor.py's code verification, but for the topics
where writing runnable code was never the point (RAG design, LangGraph
architecture, system design, etc).

Pluggable search backend, same philosophy as LLM_PROVIDER=local vs
gemini elsewhere in this project: default to something that can't
introduce quota/rate-limit fragility (this project already learned that
lesson the hard way with Gemini's free tier), with an optional upgrade
path for better coverage.

SEARCH_PROVIDER=duckduckgo (default): DuckDuckGo's Instant Answer API.
No API key, no quota, no signup. Real, documented, stable JSON schema -
not scraped HTML. The real tradeoff, stated honestly: it's an "instant
answer" API (abstracts, infoboxes, related topics for named
concepts/entities), not a general web search index - it works well for
"what is X" style concept queries, and can come back empty for narrower
or very current queries. Adequate for spot-checking whether a candidate's
named concept/technique is accurately described; not a general web
search replacement.

SEARCH_PROVIDER=tavily (optional): requires TAVILY_API_KEY. Purpose-built
for LLM agents, real web search coverage, generous free tier. Better
results, at the cost of needing a key.

Run standalone for local testing:
    python mcp_server/web_search.py
"""

import os

import httpx
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("web-search")

SEARCH_PROVIDER = os.getenv("SEARCH_PROVIDER", "duckduckgo")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
REQUEST_TIMEOUT_SECONDS = 10
MAX_SNIPPET_CHARS = 500


def _search_duckduckgo(query: str, max_results: int) -> dict:
    resp = httpx.get(
        "https://api.duckduckgo.com/",
        params={"q": query, "format": "json", "no_html": 1, "skip_disambig": 1},
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    resp.raise_for_status()
    data = resp.json()

    results = []
    abstract = data.get("AbstractText", "").strip()
    if abstract:
        results.append({
            "title": data.get("Heading", query),
            "snippet": abstract[:MAX_SNIPPET_CHARS],
            "url": data.get("AbstractURL", ""),
        })

    for topic in data.get("RelatedTopics", []):
        if len(results) >= max_results:
            break
        text = topic.get("Text", "").strip()
        if text:
            results.append({
                "title": text.split(" - ")[0][:80],
                "snippet": text[:MAX_SNIPPET_CHARS],
                "url": topic.get("FirstURL", ""),
            })

    return {
        "query": query,
        "provider": "duckduckgo",
        "results": results[:max_results],
        "found_results": len(results) > 0,
    }


def _search_tavily(query: str, max_results: int) -> dict:
    if not TAVILY_API_KEY:
        return {
            "query": query,
            "provider": "tavily",
            "results": [],
            "found_results": False,
            "error": "TAVILY_API_KEY not set in .env - falling back is not "
                     "automatic, set SEARCH_PROVIDER=duckduckgo or add a key.",
        }

    resp = httpx.post(
        "https://api.tavily.com/search",
        json={"api_key": TAVILY_API_KEY, "query": query, "max_results": max_results},
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    resp.raise_for_status()
    data = resp.json()

    results = [
        {
            "title": r.get("title", ""),
            "snippet": r.get("content", "")[:MAX_SNIPPET_CHARS],
            "url": r.get("url", ""),
        }
        for r in data.get("results", [])[:max_results]
    ]

    return {
        "query": query,
        "provider": "tavily",
        "results": results,
        "found_results": len(results) > 0,
    }


@mcp.tool()
def search_web(query: str, max_results: int = 3) -> dict:
    """Searches the web for current information relevant to a query - use
    this to verify a specific technical claim or concept against live
    sources, rather than relying only on a static knowledge base.

    Args:
        query: The search query - works best as a concise concept/technique
            name or question, not a full paragraph.
        max_results: Maximum number of results to return (default 3).

    Returns:
        A dict with keys: query, provider, results (list of
        {title, snippet, url}), found_results (bool).
    """
    try:
        if SEARCH_PROVIDER == "tavily":
            return _search_tavily(query, max_results)
        return _search_duckduckgo(query, max_results)
    except httpx.HTTPError as e:
        return {
            "query": query,
            "provider": SEARCH_PROVIDER,
            "results": [],
            "found_results": False,
            "error": f"Search request failed: {str(e)[:200]}",
        }


if __name__ == "__main__":
    mcp.run(transport="stdio")
