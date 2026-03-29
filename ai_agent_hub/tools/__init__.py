# Tools module — pluggable AI tools (Web RAG, scrapers, etc.)
#
# Importing each tool module here ensures the @tool decorators fire
# at startup, automatically registering them with the global registry.

from ai_agent_hub.tools.web_search import web_search  # noqa: F401

__all__ = ["web_search"]
