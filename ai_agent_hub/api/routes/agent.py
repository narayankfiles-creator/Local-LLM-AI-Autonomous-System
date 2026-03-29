"""
/agent routes — invoke the agent loop and inspect registered tools.
"""

from fastapi import APIRouter
from pydantic import BaseModel, Field

from ai_agent_hub.agent.executor import agent_executor
from ai_agent_hub.agent.tool_registry import registry

router = APIRouter(prefix="/agent", tags=["Agent"])


# ── Request / response schemas ───────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str = Field(..., description="User message to send to the agent")
    session_id: str | None = Field(None, description="Conversation session ID (auto-generated if omitted)")
    source: str = Field("api", description="Origin connector: 'api', 'telegram', 'whatsapp'")


class ToolCallSummary(BaseModel):
    tool: str
    args: dict
    result: str | None = None
    status: str
    duration_ms: float


class ChatResponse(BaseModel):
    response: str
    session_id: str
    tool_calls: list[ToolCallSummary] = []
    model: str


# ── Endpoints ────────────────────────────────────────────────────────────────

@router.post("/chat", response_model=ChatResponse, summary="Send a message to the agent")
async def agent_chat(req: ChatRequest):
    """
    Send a user message through the full agent execution loop.

    The agent will:
    1. Forward the message to the local Ollama LLM
    2. Execute any tool calls the LLM requests
    3. Return the final response along with a log of tool invocations
    """
    result = await agent_executor.run(
        user_message=req.message,
        session_id=req.session_id,
        source=req.source,
    )
    return result


@router.get("/tools", summary="List all registered tools")
async def list_tools():
    """Return the names and JSON schemas of every registered tool."""
    return {
        "count": len(registry),
        "tools": registry.get_tool_schemas(),
    }
