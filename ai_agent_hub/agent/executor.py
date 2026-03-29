"""
Agent Executor — the core reasoning loop.

Orchestrates a multi-turn conversation between the user, the LLM
(Ollama), and any registered tools.

Loop
────
  1. Send user input + tool schemas → Ollama
  2. If Ollama returns tool_calls → execute each tool via the registry
  3. Append tool results back into the conversation and re-send → Ollama
  4. Repeat until the LLM produces a final text response (no more tool calls)
  5. Log every tool invocation into the `tool_logs` SQLite table
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any

from ai_agent_hub.agent.llm_client import OllamaClient, ollama_client
from ai_agent_hub.agent.tool_registry import ToolRegistry, registry
from ai_agent_hub.core.database import async_session
from ai_agent_hub.core.models import ChatHistory, ToolLog

logger = logging.getLogger(__name__)

# Safety valve — max tool-call round-trips to prevent infinite loops
_MAX_TOOL_ROUNDS = 10

# ── Default system prompt ────────────────────────────────────────────────────
# NOTE: This prompt is intentionally rigid and repetitive.
# Llama 3.2 3B on 4 GB VRAM tends to hallucinate fake tools and echo
# JSON schema definitions as argument values unless firmly instructed.
DEFAULT_SYSTEM_PROMPT = """\
You are a helpful AI assistant. You MUST follow these rules strictly:

TOOL RULES:
1. You can ONLY call tools that are explicitly provided to you in this conversation.
2. NEVER invent, guess, or hallucinate tool names. If no suitable tool is provided, say "I don't have a tool for that" and answer from your own knowledge.
3. When calling a tool, pass PLAIN VALUES as arguments — for example: {"query": "latest AI news"}.
4. NEVER pass the schema definition as an argument value. WRONG: {"query": {"type": "string", "description": "..."}}. RIGHT: {"query": "latest AI news"}.
5. After receiving a tool's result, summarize it clearly for the user. Cite the source URLs if available.

RESPONSE RULES:
1. Be concise and helpful.
2. If you used a tool, base your answer on the tool's output — do not make up information.
3. If you did NOT use a tool, answer from your own knowledge and clearly state that.
"""


class AgentExecutor:
    """
    Stateless executor: takes a user message, runs the agentic loop,
    and returns the final assistant response.
    """

    def __init__(
        self,
        client: OllamaClient | None = None,
        tool_registry: ToolRegistry | None = None,
        system_prompt: str | None = None,
        max_tool_rounds: int = _MAX_TOOL_ROUNDS,
    ) -> None:
        self.client = client or ollama_client
        self.tool_registry = tool_registry or registry
        self.system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        self.max_tool_rounds = max_tool_rounds

    # ── Public entry point ───────────────────────────────────────────────

    async def run(
        self,
        user_message: str,
        *,
        session_id: str | None = None,
        source: str = "api",
        history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """
        Execute the full agent loop for a single user turn.

        Parameters
        ----------
        user_message : str
            The user's input text.
        session_id : str | None
            Conversation session ID. Auto-generated if not provided.
        source : str
            Origin connector (``"api"``, ``"telegram"``, etc.).
        history : list[dict] | None
            Optional prior conversation messages (OpenAI format).

        Returns
        -------
        dict with keys:
            - ``response``   : str  — final assistant text
            - ``session_id`` : str
            - ``tool_calls`` : list[dict]  — summary of tools invoked
            - ``model``      : str
        """
        session_id = session_id or uuid.uuid4().hex[:16]
        tool_call_log: list[dict[str, Any]] = []

        # ── Build initial message list ───────────────────────────────────
        messages: list[dict[str, Any]] = []
        messages.append({"role": "system", "content": self.system_prompt})

        # Inject prior history if provided
        if history:
            messages.extend(history)

        messages.append({"role": "user", "content": user_message})

        # ── Persist user message ─────────────────────────────────────────
        await self._save_chat(session_id, "user", user_message, source)

        # ── Gather tool schemas (empty list is fine) ─────────────────────
        tool_schemas = self.tool_registry.get_tool_schemas() or None

        # ── Agent loop ───────────────────────────────────────────────────
        for round_num in range(1, self.max_tool_rounds + 1):
            logger.info(
                "[session=%s] Round %d — sending %d messages to Ollama",
                session_id, round_num, len(messages),
            )

            data = await self.client.chat(messages, tools=tool_schemas)
            assistant_msg = data.get("message", {})
            model_name = data.get("model", self.client.model)

            # ── Case A: LLM wants to call tools ─────────────────────────
            tool_calls = assistant_msg.get("tool_calls")
            if tool_calls:
                # Append the assistant's tool-call message to history
                messages.append(assistant_msg)

                for tc in tool_calls:
                    fn_info = tc.get("function", {})
                    fn_name = fn_info.get("name", "unknown")
                    fn_args = fn_info.get("arguments", {})

                    logger.info(
                        "[session=%s] Tool call: %s(%s)",
                        session_id, fn_name, fn_args,
                    )

                    # Execute + time it
                    result, duration_ms, status = await self._execute_tool(
                        fn_name, fn_args
                    )

                    # Log into DB
                    await self._log_tool(
                        session_id=session_id,
                        tool_name=fn_name,
                        input_data=fn_args,
                        output_data=result,
                        status=status,
                        duration_ms=duration_ms,
                    )

                    tool_call_log.append({
                        "tool": fn_name,
                        "args": fn_args,
                        "result": result,
                        "status": status,
                        "duration_ms": duration_ms,
                    })

                    # Feed result back to the LLM as a "tool" role message
                    messages.append({
                        "role": "tool",
                        "content": self._serialise(result),
                    })

                # Loop again so the LLM can consume the tool results
                continue

            # ── Case B: Final text response (no tool calls) ─────────────
            final_text = assistant_msg.get("content", "")

            # Persist assistant response
            tokens = data.get("eval_count")
            await self._save_chat(
                session_id, "assistant", final_text, source,
                tokens_used=tokens, model_name=model_name,
            )

            logger.info(
                "[session=%s] Done after %d round(s).", session_id, round_num
            )

            return {
                "response": final_text,
                "session_id": session_id,
                "tool_calls": tool_call_log,
                "model": model_name,
            }

        # If we exhaust all rounds, return whatever we have
        logger.warning(
            "[session=%s] Hit max tool rounds (%d)!", session_id, self.max_tool_rounds
        )
        return {
            "response": (
                "I'm sorry, I wasn't able to complete your request within "
                "the allowed number of steps."
            ),
            "session_id": session_id,
            "tool_calls": tool_call_log,
            "model": self.client.model,
        }

    # ── Private helpers ──────────────────────────────────────────────────

    async def _execute_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> tuple[Any, float, str]:
        """
        Run a tool and return (result, duration_ms, status).
        Catches errors so a single broken tool doesn't crash the loop.
        """
        start = time.perf_counter()
        try:
            result = await self.tool_registry.execute(tool_name, arguments)
            duration_ms = (time.perf_counter() - start) * 1000
            return result, duration_ms, "success"
        except KeyError:
            duration_ms = (time.perf_counter() - start) * 1000
            error_msg = f"Tool '{tool_name}' is not registered."
            logger.error(error_msg)
            return error_msg, duration_ms, "error"
        except Exception as exc:
            duration_ms = (time.perf_counter() - start) * 1000
            error_msg = f"Tool '{tool_name}' raised an error: {exc}"
            logger.exception(error_msg)
            return error_msg, duration_ms, "error"

    async def _save_chat(
        self,
        session_id: str,
        role: str,
        content: str,
        source: str,
        *,
        tokens_used: int | None = None,
        model_name: str | None = None,
    ) -> None:
        """Persist a chat message to the chat_history table."""
        try:
            async with async_session() as session:
                record = ChatHistory(
                    session_id=session_id,
                    role=role,
                    content=content,
                    source=source,
                    tokens_used=tokens_used,
                    model_name=model_name,
                )
                session.add(record)
                await session.commit()
        except Exception:
            logger.exception("Failed to save chat message (session=%s)", session_id)

    async def _log_tool(
        self,
        *,
        session_id: str,
        tool_name: str,
        input_data: Any,
        output_data: Any,
        status: str,
        duration_ms: float,
    ) -> None:
        """Persist a tool invocation to the tool_logs table."""
        try:
            async with async_session() as session:
                record = ToolLog(
                    session_id=session_id,
                    tool_name=tool_name,
                    input_data=self._serialise(input_data),
                    output_data=self._serialise(output_data),
                    status=status,
                    duration_ms=duration_ms,
                )
                session.add(record)
                await session.commit()
        except Exception:
            logger.exception("Failed to log tool call (tool=%s)", tool_name)

    @staticmethod
    def _serialise(obj: Any) -> str:
        """Best-effort JSON serialisation; fall back to str()."""
        try:
            return json.dumps(obj, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return str(obj)


# ── Module-level singleton ───────────────────────────────────────────────────
agent_executor = AgentExecutor()
