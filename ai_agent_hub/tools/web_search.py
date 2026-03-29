"""
Web Search / RAG Tool — fetches real-time information from the web.

Pipeline
────────
  1. Search DuckDuckGo for the top 3 results matching the query
  2. Fetch each page's HTML via httpx
  3. Extract readable paragraph text with BeautifulSoup (strip scripts/styles/nav)
  4. Truncate each page's text to 1000 characters (VRAM-safe for RTX 3050)
  5. Return a compiled summary with source URLs

Registered via the @tool decorator so the agent executor can call it automatically.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx
from bs4 import BeautifulSoup
from duckduckgo_search import DDGS

from ai_agent_hub.agent.tool_registry import tool

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────
_MAX_RESULTS = 3                 # top N search results to fetch
_MAX_CHARS_PER_PAGE = 1_000      # truncated text per site (VRAM budget)
_FETCH_TIMEOUT = httpx.Timeout(connect=5.0, read=10.0, write=5.0, pool=5.0)

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/125.0.0.0 Safari/537.36"
    ),
}

# Tags to strip before extracting text
_STRIP_TAGS = [
    "script", "style", "nav", "header", "footer",
    "aside", "form", "noscript", "iframe", "svg",
]


# ── Internal helpers ─────────────────────────────────────────────────────────

def _search_ddg(query: str, max_results: int = _MAX_RESULTS) -> list[dict[str, Any]]:
    """
    Run a DuckDuckGo text search and return the top results.

    Each result dict contains: title, href, body (snippet).
    """
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        logger.info("DDG returned %d results for: %s", len(results), query)
        return results
    except Exception as exc:
        logger.error("DuckDuckGo search failed: %s", exc)
        return []


async def _fetch_page_text(url: str) -> str:
    """
    Fetch a URL and extract clean paragraph text via BeautifulSoup.

    Returns the extracted text truncated to _MAX_CHARS_PER_PAGE characters.
    Returns an empty string on any failure (timeout, HTTP error, etc.).
    """
    try:
        async with httpx.AsyncClient(
            timeout=_FETCH_TIMEOUT,
            headers=_HEADERS,
            follow_redirects=True,
        ) as client:
            resp = await client.get(url)
            resp.raise_for_status()
    except (httpx.ConnectError, httpx.ReadTimeout, httpx.HTTPStatusError) as exc:
        logger.warning("Failed to fetch %s: %s", url, exc)
        return ""
    except Exception as exc:
        logger.warning("Unexpected error fetching %s: %s", url, exc)
        return ""

    # Parse HTML
    soup = BeautifulSoup(resp.text, "html.parser")

    # Strip non-content tags
    for tag_name in _STRIP_TAGS:
        for tag in soup.find_all(tag_name):
            tag.decompose()

    # Extract paragraph text
    paragraphs = soup.find_all("p")
    text_chunks = [p.get_text(separator=" ", strip=True) for p in paragraphs]
    full_text = "\n".join(chunk for chunk in text_chunks if chunk)

    # Truncate for VRAM budget
    if len(full_text) > _MAX_CHARS_PER_PAGE:
        full_text = full_text[:_MAX_CHARS_PER_PAGE] + "…"

    return full_text


def _compile_results(
    query: str,
    results: list[dict[str, Any]],
    page_texts: list[str],
) -> str:
    """
    Build the final string the LLM will read:
    includes the query, source URLs, and extracted text per page.
    """
    sections: list[str] = [f'Web search results for: "{query}"\n']

    for i, (result, text) in enumerate(zip(results, page_texts), start=1):
        title = result.get("title", "No title")
        url = result.get("href", result.get("link", ""))
        snippet = result.get("body", "")

        sections.append(f"── Source {i}: {title}")
        sections.append(f"   URL: {url}")

        if text:
            sections.append(f"   Content:\n{text}")
        elif snippet:
            # Fall back to the DDG snippet if page fetch failed
            sections.append(f"   Snippet: {snippet}")
        else:
            sections.append("   (Could not retrieve content)")

        sections.append("")  # blank line separator

    return "\n".join(sections).strip()


# ── Registered tool ──────────────────────────────────────────────────────────

@tool(
    description=(
        "Search the web using DuckDuckGo. "
        "Use this for current events, news, or real-time information."
    ),
    param_descriptions={
        "query": "The search query",
    },
    param_examples={
        "query": "latest AI news today",
    },
)
async def web_search(query: str) -> str:
    """
    Search the web for a query and return summarised content from the
    top results. Designed for the agent loop — the LLM reads the returned
    string to formulate its answer.
    """
    logger.info("web_search called with query: %s", query)

    # Step 1 — DuckDuckGo search (sync, runs in thread via registry)
    results = _search_ddg(query)

    if not results:
        return f'No web results found for "{query}". Try rephrasing the query.'

    # Step 2 — Fetch and extract text from each result page
    page_texts: list[str] = []
    for result in results:
        url = result.get("href", result.get("link", ""))
        if url:
            text = await _fetch_page_text(url)
            page_texts.append(text)
        else:
            page_texts.append("")

    # Step 3 — Compile into a single string for the LLM
    compiled = _compile_results(query, results, page_texts)

    logger.info(
        "web_search returning %d chars from %d sources",
        len(compiled), len(results),
    )
    return compiled
