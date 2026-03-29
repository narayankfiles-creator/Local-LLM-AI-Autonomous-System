"""
Lightweight async wrapper around the local Ollama /api/chat endpoint.

Uses httpx instead of heavy frameworks (LangChain, LlamaIndex) to keep
memory usage minimal — critical for our RTX 3050 (4 GB VRAM) constraint.

Responsibilities
────────────────
• Build the Ollama chat payload (messages + optional tools schema)
• Send a single non-streaming POST and return the parsed response
• Handle connection errors / timeouts gracefully
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from ai_agent_hub.core.config import settings

logger = logging.getLogger(__name__)

# ── Timeout tuning ───────────────────────────────────────────────────────────
# LLM inference on a 4 GB card can be slow for complex prompts.
# connect quickly, but give the model up to 5 minutes to think.
_TIMEOUT = httpx.Timeout(
    connect=10.0,
    read=300.0,
    write=10.0,
    pool=10.0,
)


class OllamaClient:
    """Thin async client for the Ollama /api/chat endpoint."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
    ) -> None:
        self.base_url = (base_url or settings.OLLAMA_BASE_URL).rstrip("/")
        self.model = model or settings.OLLAMA_MODEL
        self._chat_url = f"{self.base_url}/api/chat"

    # ── Public API ───────────────────────────────────────────────────────

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        temperature: float = 0.7,
        stream: bool = False,
    ) -> dict[str, Any]:
        """
        Send a chat completion request to Ollama.

        Parameters
        ----------
        messages : list[dict]
            OpenAI-style message dicts: {"role": ..., "content": ...}
        tools : list[dict] | None
            Tool/function definitions in Ollama's JSON schema format.
        model : str | None
            Override the default model for this call.
        temperature : float
            Sampling temperature (0 = deterministic, 1 = creative).
        stream : bool
            Whether to stream the response. Default False for simplicity.

        Returns
        -------
        dict  — full Ollama response body, including:
            • message.role
            • message.content
            • message.tool_calls  (if the LLM wants to call a tool)
        """
        payload: dict[str, Any] = {
            "model": model or self.model,
            "messages": messages,
            "stream": stream,
            "options": {
                "temperature": temperature,
            },
        }

        # Only attach tools when the registry has some to offer
        if tools:
            payload["tools"] = tools

        logger.debug(
            "Ollama request → model=%s, messages=%d, tools=%d",
            payload["model"],
            len(messages),
            len(tools) if tools else 0,
        )

        try:
            async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
                resp = await client.post(self._chat_url, json=payload)
                resp.raise_for_status()
                data = resp.json()
        except httpx.ConnectError:
            logger.error(
                "Cannot reach Ollama at %s — is it running?", self.base_url
            )
            raise ConnectionError(
                f"Ollama is not reachable at {self.base_url}. "
                "Make sure Ollama is running (`ollama serve`)."
            )
        except httpx.HTTPStatusError as exc:
            logger.error("Ollama HTTP error: %s", exc.response.text)
            raise
        except httpx.ReadTimeout:
            logger.error(
                "Ollama read timeout — the model took too long to respond."
            )
            raise TimeoutError(
                "Ollama timed out. The prompt may be too complex for the "
                "available VRAM, or the model is still loading."
            )

        logger.debug("Ollama response ← role=%s", data.get("message", {}).get("role"))
        return data

    # ── Convenience helpers ──────────────────────────────────────────────

    async def simple_chat(
        self,
        user_message: str,
        system_prompt: str | None = None,
    ) -> str:
        """
        Quick chat without tools — returns the assistant's text directly.

        Useful for one-off prompts where tool calling isn't needed.
        """
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_message})

        data = await self.chat(messages)
        return data.get("message", {}).get("content", "")

    async def is_alive(self) -> bool:
        """Ping the Ollama server to check availability."""
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(5.0)) as client:
                resp = await client.get(self.base_url)
                return resp.status_code == 200
        except (httpx.ConnectError, httpx.ReadTimeout):
            return False


# ── Module-level singleton ───────────────────────────────────────────────────
ollama_client = OllamaClient()
