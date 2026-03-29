"""
Telegram Bot Connector — bridges Telegram ↔ AgentExecutor.

Runs as an async polling loop alongside FastAPI.  Every incoming text
message is forwarded to the AgentExecutor, and the final LLM response
is sent back to the user.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from ai_agent_hub.agent.executor import agent_executor
from ai_agent_hub.core.config import settings

logger = logging.getLogger(__name__)

# ── Telegram message cap (4 096 chars) ───────────────────────────────────────
_TG_MAX_LEN = 4096


class TelegramBot:
    """
    Wraps python-telegram-bot's ``Application`` and exposes simple
    ``start()`` / ``stop()`` helpers for integration with FastAPI's lifespan.
    """

    def __init__(self, token: str) -> None:
        self._token = token
        self._app: Optional[Application] = None
        self._task: Optional[asyncio.Task] = None

    # ── Handlers ─────────────────────────────────────────────────────────

    @staticmethod
    async def _start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Respond to /start with a welcome message."""
        await update.message.reply_text(
            "👋 Hello! I'm your AI Agent Hub assistant.\n\n"
            "Send me any message and I'll process it through my local LLM.\n"
            "I can also use tools like web search — just ask!"
        )

    @staticmethod
    async def _help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Respond to /help."""
        await update.message.reply_text(
            "💡 *How to use me*\n\n"
            "• Just type a message — I'll reply with an AI-generated answer.\n"
            "• I can search the web if you ask me to look something up.\n"
            "• Use /start to see the welcome message again.\n",
            parse_mode="Markdown",
        )

    @staticmethod
    async def _handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """
        Core handler — intercepts every text message, delegates to the
        AgentExecutor, and returns the response.
        """
        user_text = update.message.text
        telegram_user_id = str(update.effective_user.id)
        chat_id = update.effective_chat.id

        logger.info(
            "[Telegram] Message from user %s: %s",
            telegram_user_id,
            user_text[:120],
        )

        # ── Show "typing…" while the LLM processes ──────────────────────
        await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)

        try:
            result = await agent_executor.run(
                user_message=user_text,
                session_id=f"tg_{telegram_user_id}",
                source="telegram",
            )

            response_text = result.get("response", "⚠️ No response generated.")

            # Telegram limits messages to 4 096 chars — split if needed
            for i in range(0, len(response_text), _TG_MAX_LEN):
                chunk = response_text[i : i + _TG_MAX_LEN]
                await update.message.reply_text(chunk)

        except Exception as exc:
            logger.exception("[Telegram] Error processing message from %s", telegram_user_id)
            await update.message.reply_text(
                f"❌ Sorry, something went wrong while processing your request.\n\n"
                f"Error: {exc}"
            )

    # ── Lifecycle ────────────────────────────────────────────────────────

    async def start(self) -> None:
        """
        Build the Application, register handlers, and begin polling
        in the background.  Safe to ``await`` — returns immediately
        after the polling task is created.
        """
        logger.info("🤖 Initialising Telegram bot …")

        self._app = (
            Application.builder()
            .token(self._token)
            .build()
        )

        # Register handlers
        self._app.add_handler(CommandHandler("start", self._start_command))
        self._app.add_handler(CommandHandler("help", self._help_command))
        self._app.add_handler(
            MessageHandler(filters.TEXT & ~filters.COMMAND, self._handle_message)
        )

        # Initialize and start polling
        await self._app.initialize()
        await self._app.start()
        self._task = asyncio.create_task(
            self._app.updater.start_polling(drop_pending_updates=True)
        )

        logger.info("✅ Telegram bot is polling for messages.")

    async def stop(self) -> None:
        """Gracefully shut down the updater and the Application."""
        if self._app is None:
            return

        logger.info("🛑 Stopping Telegram bot …")

        if self._app.updater and self._app.updater.running:
            await self._app.updater.stop()

        await self._app.stop()
        await self._app.shutdown()

        if self._task and not self._task.done():
            self._task.cancel()

        logger.info("👋 Telegram bot stopped.")


# ── Module-level singleton (created lazily in main.py) ───────────────────────
telegram_bot: Optional[TelegramBot] = None


def get_telegram_bot() -> Optional[TelegramBot]:
    """
    Return (and lazily create) the TelegramBot singleton.
    Returns ``None`` if no TELEGRAM_BOT_TOKEN is configured.
    """
    global telegram_bot

    if telegram_bot is not None:
        return telegram_bot

    token = settings.TELEGRAM_BOT_TOKEN
    if not token:
        logger.warning(
            "⚠️  TELEGRAM_BOT_TOKEN is not set — Telegram connector disabled."
        )
        return None

    telegram_bot = TelegramBot(token)
    return telegram_bot
