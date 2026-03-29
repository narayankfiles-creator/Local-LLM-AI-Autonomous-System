"""
Tool Registry — register plain Python functions as agent-callable tools.

Auto-generates the JSON schema that Ollama expects in its `tools` array
by inspecting function signatures and type hints.

Usage
─────
    from ai_agent_hub.agent.tool_registry import registry, tool

    @tool(description="Add two numbers together")
    def add(a: int, b: int) -> int:
        return a + b

    # Or register manually:
    registry.register(my_function, description="Does stuff")

    # Get schemas for LLM:
    schemas = registry.get_tool_schemas()

    # Execute by name:
    result = await registry.execute("add", {"a": 1, "b": 2})
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from typing import Any, Callable, get_type_hints

logger = logging.getLogger(__name__)

# ── Python type → JSON Schema type mapping ───────────────────────────────────
_TYPE_MAP: dict[type, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def _python_type_to_json(py_type: type) -> str:
    """Convert a Python type annotation to a JSON Schema type string."""
    return _TYPE_MAP.get(py_type, "string")


# ─────────────────────────────────────────────────────────────────────────────
# Tool metadata container
# ─────────────────────────────────────────────────────────────────────────────
class ToolSpec:
    """Holds a registered tool's callable + metadata."""

    __slots__ = ("name", "description", "fn", "parameters", "is_async")

    def __init__(
        self,
        name: str,
        description: str,
        fn: Callable,
        parameters: dict[str, Any],
        is_async: bool,
    ) -> None:
        self.name = name
        self.description = description
        self.fn = fn
        self.parameters = parameters
        self.is_async = is_async


# ─────────────────────────────────────────────────────────────────────────────
# Registry
# ─────────────────────────────────────────────────────────────────────────────
class ToolRegistry:
    """
    Central registry of all tools the agent can invoke.

    Inspects function signatures to auto-build JSON schemas that Ollama
    expects inside the ``tools`` array of a ``/api/chat`` request.
    """

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    # ── Registration ─────────────────────────────────────────────────────

    def register(
        self,
        fn: Callable,
        *,
        name: str | None = None,
        description: str = "",
        param_descriptions: dict[str, str] | None = None,
        param_examples: dict[str, str] | None = None,
    ) -> Callable:
        """
        Register a sync or async function as an agent tool.

        Parameters
        ----------
        fn : Callable
            The Python function to expose.
        name : str | None
            Override the tool name (defaults to ``fn.__name__``).
        description : str
            Short description the LLM reads to decide when to call it.
        param_descriptions : dict[str, str] | None
            Optional per-parameter descriptions for richer schema.
            Keep these SHORT — long descriptions confuse small models.
        param_examples : dict[str, str] | None
            Optional per-parameter example values. Helps small models
            understand what a real argument looks like.
        """
        tool_name = name or fn.__name__
        if tool_name in self._tools:
            logger.warning("Overwriting existing tool: %s", tool_name)

        param_descriptions = param_descriptions or {}
        param_examples = param_examples or {}
        sig = inspect.signature(fn)

        # Try to get type hints; fall back to empty dict
        try:
            hints = get_type_hints(fn)
        except Exception:
            hints = {}

        properties: dict[str, Any] = {}
        required: list[str] = []

        for param_name, param in sig.parameters.items():
            # Skip self / cls for methods
            if param_name in ("self", "cls"):
                continue

            py_type = hints.get(param_name, str)
            json_type = _python_type_to_json(py_type)

            prop: dict[str, Any] = {"type": json_type}

            # Keep descriptions short to avoid confusing small models
            if param_name in param_descriptions:
                desc = param_descriptions[param_name]
                # Truncate overly long descriptions (small-model guard)
                if len(desc) > 80:
                    desc = desc[:77] + "..."
                prop["description"] = desc

            # Add example to anchor the model on what a real value looks like
            if param_name in param_examples:
                prop["example"] = param_examples[param_name]

            properties[param_name] = prop

            # If no default → required
            if param.default is inspect.Parameter.empty:
                required.append(param_name)

        parameters_schema = {
            "type": "object",
            "properties": properties,
            "required": required,
        }

        self._tools[tool_name] = ToolSpec(
            name=tool_name,
            description=description,
            fn=fn,
            parameters=parameters_schema,
            is_async=asyncio.iscoroutinefunction(fn),
        )

        logger.info(
            "Registered tool: %s (%d params, async=%s)",
            tool_name,
            len(properties),
            self._tools[tool_name].is_async,
        )
        return fn

    # ── Schema generation (Ollama format) ────────────────────────────────

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        """
        Return the ``tools`` array in the exact format Ollama expects:

        [
          {
            "type": "function",
            "function": {
              "name": "...",
              "description": "...",
              "parameters": { JSON Schema }
            }
          },
          ...
        ]
        """
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters,
                },
            }
            for spec in self._tools.values()
        ]

    # ── Execution ────────────────────────────────────────────────────────

    async def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> Any:
        """
        Call a registered tool by name with the given arguments.

        Works with both sync and async callables — sync functions are
        run in the default executor to avoid blocking the event loop.
        """
        spec = self._tools.get(tool_name)
        if spec is None:
            raise KeyError(f"Tool not found in registry: {tool_name!r}")

        logger.debug("Executing tool %s with args: %s", tool_name, arguments)

        if spec.is_async:
            return await spec.fn(**arguments)

        # Run sync function in a thread to keep the event loop free
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, lambda: spec.fn(**arguments))

    # ── Introspection ────────────────────────────────────────────────────

    def list_tools(self) -> list[str]:
        """Return names of all registered tools."""
        return list(self._tools.keys())

    def has_tool(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def __repr__(self) -> str:
        return f"<ToolRegistry tools={self.list_tools()}>"


# ── Module-level singleton ───────────────────────────────────────────────────
registry = ToolRegistry()


# ── Decorator shorthand ─────────────────────────────────────────────────────
def tool(
    description: str = "",
    *,
    name: str | None = None,
    param_descriptions: dict[str, str] | None = None,
    param_examples: dict[str, str] | None = None,
) -> Callable:
    """
    Decorator to register a function as an agent tool.

    Example
    -------
    @tool(
        description="Search the web",
        param_descriptions={"query": "Search query"},
        param_examples={"query": "latest AI news"},
    )
    async def web_search(query: str) -> str:
        ...
    """

    def decorator(fn: Callable) -> Callable:
        registry.register(
            fn,
            name=name,
            description=description,
            param_descriptions=param_descriptions,
            param_examples=param_examples,
        )
        return fn

    return decorator
