# 🤖 AI Agent Hub

A personal AI automation platform — a modular, plugin-based agent system built with **FastAPI** and **Python**. It lets an AI agent perform real-world tasks (web search, scheduling, messaging) driven by a local or cloud LLM, with a built-in Telegram bot interface and a web dashboard.

---

## ✨ Features

- 🧠 **LLM-powered agent** — plugs into Ollama (local) or OpenRouter (cloud) via an OpenAI-compatible API
- 🔧 **Tool registry** — easily register Python functions as agent tools (web search, etc.)
- 📅 **Task scheduler** — run background jobs via APScheduler
- 💬 **Telegram connector** — chat with your agent through a Telegram bot
- 🌐 **Web dashboard** — browser-based UI served by FastAPI + Jinja2
- 🗃️ **SQLite persistence** — conversation history stored with SQLAlchemy + aiosqlite

---

## 🗂️ Project Structure

```
.
├── main.py                     # FastAPI app entry point
├── requirements.txt
├── .env.example                # Environment variable template
├── ai_agent_hub/
│   ├── core/
│   │   ├── config.py           # Settings (pydantic-settings)
│   │   ├── database.py         # Async SQLAlchemy engine & session
│   │   ├── models.py           # ORM models
│   │   └── scheduler.py        # APScheduler setup
│   ├── agent/
│   │   ├── executor.py         # ReAct-style agent loop
│   │   ├── llm_client.py       # HTTP client for Ollama / OpenRouter
│   │   └── tool_registry.py    # Tool registration & JSON schema gen
│   ├── api/
│   │   └── routes/
│   │       ├── agent.py        # /api/agent endpoints
│   │       ├── health.py       # /health
│   │       └── web.py          # Dashboard route
│   ├── connectors/
│   │   └── telegram_bot.py     # python-telegram-bot async handler
│   └── tools/
│       └── web_search.py       # DuckDuckGo + BeautifulSoup tool
├── templates/
│   └── index.html              # Web dashboard
└── static/                     # Static assets (CSS, JS, images)
```

---

## 🚀 Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/<your-username>/ai-agent-hub.git
cd ai-agent-hub
```

### 2. Create a virtual environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
# Then edit .env with your real values
```

### 5. Run the server

```bash
python main.py
```

The dashboard will be available at **http://127.0.0.1:8000**

---

## ⚙️ Environment Variables

See [`.env.example`](.env.example) for a full list of supported variables.

| Variable | Default | Description |
|---|---|---|
| `DEBUG` | `False` | Enable debug logging |
| `HOST` | `127.0.0.1` | Server bind address |
| `PORT` | `8000` | Server port |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama API base URL |
| `OLLAMA_MODEL` | `llama3.2` | Model to use |
| `OPENROUTER_API_KEY` | _(none)_ | OpenRouter API key (cloud mode) |
| `TELEGRAM_BOT_TOKEN` | _(none)_ | Telegram Bot token from @BotFather |
| `SCHEDULER_ENABLED` | `True` | Enable background scheduler |

---

## 🛠️ Adding a New Tool

1. Create a new file in `ai_agent_hub/tools/`
2. Define a function with a docstring and type hints
3. Register it in `ai_agent_hub/tools/__init__.py`

The tool registry will auto-generate the JSON schema for the LLM.

---

## 📄 License

MIT — feel free to fork and extend.
