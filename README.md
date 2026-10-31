# Zep Memory Assistant (v3)

A chat assistant with long-term memory and a small team of agents.
[Zep](https://www.getzep.com/) stores what it learns about you, [AG2](https://ag2.ai) provides the
memory agent, a local [Ollama](https://ollama.com) model (default `qwen3:4b`) does the thinking,
and Streamlit is the UI.

## How a message is answered

```
You ──► Planner      "does this need tools?"            (skipped if tools are switched off)
        Researcher   web_search / fetch_url / calculator / current_time, in a loop → short notes
        ZEP AGENT    Zep memory + recent chat + research notes → streamed answer
```

Every step is shown live in an **Agent activity** panel above the answer.

## Features

- **Accounts**: register / log in with a password. Each account has its own private Zep memory.
  Passwords are stored as salted scrypt hashes; 5 wrong attempts lock the account for 5 minutes.
- **Tools**: web search (DuckDuckGo, Wikipedia fallback), read a web page, exact calculator, clock.
- **Memory panel**: see every fact Zep holds about you, delete single facts.
- **Forget me**: deletes your Zep memory and your account.
- **Streaming answers**, **model switcher**, **new conversation**, **export chat**.
- Zep / Ollama / tool errors show a message instead of crashing. `<think>` text never reaches Zep.

## Run locally

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen3:4b          # a model that supports tools; larger ones follow tool use better
uv sync
streamlit run app.py
```

Enter your Zep API key in the sidebar (or set `ZEP_API_KEY`), then register an account.

## Run with Docker

```bash
cp .env.example .env            # set ZEP_API_KEY here for a shared server
docker compose up -d ollama
docker compose run --rm model-pull
docker compose up --build app   # http://localhost:8501
```

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `ZEP_API_KEY` | empty | If set, used for all users and the key field is hidden |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Ollama server |
| `OLLAMA_MODEL` | `qwen3:4b` | Default model |
| `MIN_FACT_RATING` | `0.7` | Only facts rated at least this reach the model |
| `HISTORY_TURNS` | `6` | Recent chat turns sent to the model besides Zep memory |
| `MAX_TOOL_STEPS` | `4` | Max tool-calling rounds per message |
| `AUTH_DB` | `data/users.db` | SQLite file with accounts |

## Tests

```bash
uv run --with pytest pytest     # 48 tests, no network or real Zep/Ollama needed
```

## Files

| File | Role |
|---|---|
| `app.py` | Streamlit UI, login, session flow |
| `auth.py` | Accounts: scrypt hashes, lockout |
| `team.py` | Planner → Researcher → answer pipeline |
| `tools.py` | Tools with safety checks (calculator sandbox, SSRF guard) |
| `agent.py` | `ZepConversableAgent`: Zep memory + streaming |
| `memory_ops.py` | Zep helpers: users, sessions, facts, delete |
| `util.py`, `config.py`, `llm_config.py`, `prompt.py` | Helpers, settings, system prompt |

## Security notes

- Streamlit serves plain HTTP. Put the app behind HTTPS (reverse proxy) before exposing it,
  otherwise passwords travel unencrypted.
- Web search sends your query to DuckDuckGo. Turn tools off in the sidebar to avoid that.
- `fetch_url` only opens public http(s) addresses and re-checks every redirect.
- Web content and tool output are treated as untrusted data in the prompts. This reduces, but
  cannot fully remove, prompt-injection risk with small local models.
- Memory from v1/v2 (name-based IDs) is not linked to the new accounts (`user_<username>`).

## Notes

- Pinned to `zep-cloud 2.11` / `ag2 0.9` (see `uv.lock`). Newer Zep SDKs changed their API
  (threads, knowledge graph), so upgrading needs a separate migration.
- Tool calling quality depends on the model. If a model does not support tools, the Researcher
  step reports it and the assistant answers without it.
