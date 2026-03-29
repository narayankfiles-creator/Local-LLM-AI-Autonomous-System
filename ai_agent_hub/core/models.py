"""
SQLAlchemy ORM models for the AI Agent Hub.

Three core tables
─────────────────
• chat_history   – conversation context (user ↔ AI messages)
• tool_logs      – audit trail for every tool the AI agent invokes
• agent_configs  – lightweight key/value settings & feature toggles
"""

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
)

from ai_agent_hub.core.database import Base


def _utcnow() -> datetime:
    """Timezone-aware UTC timestamp helper."""
    return datetime.now(timezone.utc)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Chat History
# ─────────────────────────────────────────────────────────────────────────────
class ChatHistory(Base):
    """Stores every message in a conversation (both user and AI)."""

    __tablename__ = "chat_history"

    id            = Column(Integer, primary_key=True, autoincrement=True)
    session_id    = Column(String(64), nullable=False, index=True,
                           comment="Groups messages into a single conversation session")
    role          = Column(String(16), nullable=False,
                           comment="'user' | 'assistant' | 'system'")
    content       = Column(Text, nullable=False,
                           comment="The message body (plain text or markdown)")
    source        = Column(String(32), nullable=True, default="api",
                           comment="Origin connector: 'telegram', 'whatsapp', 'api', etc.")
    tokens_used   = Column(Integer, nullable=True,
                           comment="Token count returned by the LLM for this turn")
    model_name    = Column(String(64), nullable=True,
                           comment="Which Ollama model handled this turn")
    created_at    = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    def __repr__(self) -> str:
        return (
            f"<ChatHistory id={self.id} session={self.session_id} "
            f"role={self.role}>"
        )


# ─────────────────────────────────────────────────────────────────────────────
# 2. Tool Logs
# ─────────────────────────────────────────────────────────────────────────────
class ToolLog(Base):
    """Audit trail for each tool invocation made by the AI agent."""

    __tablename__ = "tool_logs"

    id            = Column(Integer, primary_key=True, autoincrement=True)
    session_id    = Column(String(64), nullable=True, index=True,
                           comment="Conversation session that triggered this call (if any)")
    tool_name     = Column(String(64), nullable=False, index=True,
                           comment="e.g. 'web_search', 'scrape_url', 'rag_query'")
    input_data    = Column(Text, nullable=True,
                           comment="JSON-serialised input parameters")
    output_data   = Column(Text, nullable=True,
                           comment="JSON-serialised result / error payload")
    status        = Column(String(16), nullable=False, default="pending",
                           comment="'pending' | 'success' | 'error'")
    duration_ms   = Column(Float, nullable=True,
                           comment="Execution wall-time in milliseconds")
    created_at    = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    def __repr__(self) -> str:
        return (
            f"<ToolLog id={self.id} tool={self.tool_name} "
            f"status={self.status}>"
        )


# ─────────────────────────────────────────────────────────────────────────────
# 3. Agent Configs
# ─────────────────────────────────────────────────────────────────────────────
class AgentConfig(Base):
    """Simple key/value store for runtime settings and feature toggles."""

    __tablename__ = "agent_configs"

    id            = Column(Integer, primary_key=True, autoincrement=True)
    key           = Column(String(128), unique=True, nullable=False, index=True,
                           comment="Setting name, e.g. 'default_model'")
    value         = Column(Text, nullable=False,
                           comment="Setting value (stored as text; cast as needed)")
    description   = Column(Text, nullable=True,
                           comment="Human-readable explanation of this setting")
    is_secret     = Column(Boolean, default=False,
                           comment="If True, mask value in API/dashboard responses")
    updated_at    = Column(DateTime(timezone=True), default=_utcnow,
                           onupdate=_utcnow, nullable=False)

    def __repr__(self) -> str:
        return f"<AgentConfig key={self.key!r}>"
