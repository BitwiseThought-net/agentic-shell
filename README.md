[![Secret scan](https://github.com/BitwiseThought-net/agentic-shell/actions/workflows/secret-scan.yml/badge.svg)](https://github.com/BitwiseThought-net/agentic-shell/actions/workflows/secret-scan.yml)
[![Tests](https://github.com/BitwiseThought-net/agentic-shell/actions/workflows/tests-python.yml/badge.svg)](https://github.com/BitwiseThought-net/agentic-shell/actions/workflows/tests-python.yml)
[![Coverage](https://raw.githubusercontent.com/BitwiseThought-net/agentic-shell/main/badges/coverage-badge.svg)](https://github.com/BitwiseThought-net/agentic-shell/actions/workflows/tests-python.yml)
[![Tests Passing](https://raw.githubusercontent.com/BitwiseThought-net/agentic-shell/main/badges/tests-badge.svg)](https://github.com/BitwiseThought-net/agentic-shell/actions/workflows/tests-python.yml)

# 🐚 Agentic Terminal Shell Wrapper

> Stop choosing between a static command line and isolated AI tools. This lightweight shell wrapper (Linux, macOS and Windows) seamlessly blends your native shell (Bash on Linux/macOS, PowerShell on Windows) with autonomous agent teams running on a local Ollama server, a LiteLLM proxy, or a cloud LLM provider (OpenAI, Anthropic, Gemini, Mistral, xAI, OpenRouter, Together, Groq, Fireworks, Azure, Bedrock), with pluggable memory-giving you secure, context-aware AI automation directly inside your terminal, bounded by real system permission engines you control.

---

## ✨ Features

* **Native Shell Fall-Through Engine:** Works just like your native terminal. Any standard command (`ls`, `cd`, `grep`, `docker`) bypasses the AI layer and executes directly in your native shell: Bash/sh on Linux and macOS, **PowerShell on Windows** (or any shell you pick with `NATIVE_SHELL`). See [Windows & PowerShell](#-windows--powershell).
* **Agents that work in steps:** An agent can run a command, read what it printed, and decide what to run next, repeating until it can answer. It investigates and diagnoses instead of firing a single command. Output is scrubbed of secrets before the model sees it, and nothing it prints is ever written to memory or logs.
* **Drop-in LLM providers:** Run fully local inference with [Ollama](https://ollama.com), or use a LiteLLM proxy or any of 11 cloud providers. Each provider is one file in `plugins/llm/`; add or delete a file and nothing else changes. Each agent can use a different one. The core needs only the Python standard library.
* **Drop-in memory providers:** Every agent gets its own private memory (action log, prompt refinements, remembered facts) in a backend you choose per agent: files, SQLite, RAM, LangGraph, Mem0, Zep, Letta or Cognee, again one file each in `plugins/agent_memory/`.
* **Prompt persistence you control:** An agent may refine its own prompt; you decide per agent (and at runtime) whether those updates are saved to its private memory or last only for the session.
* **Deterministic Sandbox Scoping:** Every agent is strictly containerized to a dedicated filesystem path defined in JSON, neutralizing path traversal or rogue execution behaviors.
* **Live System Hot-Reloading:** Modify your runtime infrastructure variables (`.env`), add tool permissions, or update agent behaviors (`agents.json`) and refresh them instantly mid-session with `shell:reload`.
* **Color-Coded Help Subsystem:** Fully externalized documentation module mapping custom commands dynamically without clogging main execution flows.

---

## 🏗️ Project Layout

The workspace is cleanly decoupled into discrete configuration, core, and drop-in plugin boundaries:

```text
├── .env                  # Infrastructure connection configurations (Ignored by Git)
├── agents.json           # Agent persona declarations, sandbox boundaries, per-agent llm/memory
├── shell.py              # Thin launcher (`python shell.py`); all logic lives in agentic_shell/
├── help_manager.py       # Dynamic, colorized documentation generator
├── agentic_shell/        # The application package
│   ├── repl.py           #   interactive loop and the shell:* commands
│   ├── agent.py          #   AgenticAI: prompt building, agent directives, wiring of LLM + memory
│   ├── sandbox.py        #   tool execution: permissions, path checks, timeouts
│   ├── team.py           #   agents.json loading and the agent registry
│   ├── platform_support.py #  Linux/macOS/Windows rules and the native shell (bash/PowerShell)
│   ├── settings.py       #   .env parsing and setting precedence
│   ├── netutil.py        #   HTTP client, URL display, secret redaction
│   ├── plugins.py        #   drop-in plugin discovery
│   ├── llm/              #   LLM provider factory and contract (base.py)
│   └── agent_memory/     #   memory provider factory and contract (base.py)
├── plugins/              # Drop-in providers: add or delete a file, nothing else changes
│   ├── llm/              #   llm-ollama.py, llm-openai.py, llm-anthropic.py, ...
│   └── agent_memory/     #   memory-file.py, memory-sqlite.py, memory-mem0.py, ...
├── tests/                # Pytest suite for the package, the plugins and help_manager.py
├── badges/               # Auto-generated coverage/test badges (see Testing below)
└── workspace/            # Automatic directory containing isolated agent sandboxes
    ├── repo/             # Git Guru target execution workspace
    └── logs/             # Sys Admin target execution workspace
```

---

## ⚙️ Installation & Setup

### 1. Choose your LLM backend

The shell uses one **default** backend, and any agent can override it with its own `"llm"` block in `agents.json`. Backends are plugins (`plugins/llm/`); `shell:plugins` lists what is installed. Switch the default at any time by editing `.env` and running `shell:reload`.

| `LLM_PROVIDER` | Service | Where inference runs | Key variable | Model variable (required unless noted) |
| :--- | :--- | :--- | :--- | :--- |
| `ollama` | Local [Ollama](https://ollama.com) | Your machine | none | `OLLAMA_MODEL` (default `llama3`) |
| `litellm` | A [LiteLLM](https://docs.litellm.ai) proxy (local or remote) | Wherever it routes | `LITELLM_API_KEY` | `LITELLM_MODEL` (falls back to `OLLAMA_MODEL`) |
| `openai` | OpenAI API | Cloud | `OPENAI_API_KEY` | `OPENAI_MODEL` |
| `anthropic` | Anthropic Messages API | Cloud | `ANTHROPIC_API_KEY` | `ANTHROPIC_MODEL` |
| `gemini` | Google Gemini API | Cloud | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | `GEMINI_MODEL` |
| `mistral` | Mistral AI (La Plateforme) | Cloud | `MISTRAL_API_KEY` | `MISTRAL_MODEL` |
| `xai` | xAI API | Cloud | `XAI_API_KEY` | `XAI_MODEL` |
| `openrouter` | OpenRouter | Cloud router | `OPENROUTER_API_KEY` | `OPENROUTER_MODEL` |
| `together` | Together AI | Cloud | `TOGETHER_API_KEY` | `TOGETHER_MODEL` |
| `groq` | Groq | Cloud | `GROQ_API_KEY` | `GROQ_MODEL` |
| `fireworks` | Fireworks AI | Cloud | `FIREWORKS_API_KEY` | `FIREWORKS_MODEL` |
| `azure` | Azure OpenAI / AI Foundry | Cloud | `AZURE_OPENAI_API_KEY` | `AZURE_OPENAI_DEPLOYMENT` |
| `bedrock` | Amazon Bedrock | Cloud | `AWS_BEARER_TOKEN_BEDROCK` or AWS keys | `BEDROCK_MODEL_ID` |

If `LLM_PROVIDER` is not set, the default is LiteLLM when `LITELLM_BASE_URL` is set, otherwise local Ollama. Only local Ollama keeps everything on your machine; with any other backend your prompts go to that service (see [Security Boundaries](#️-security-boundaries)).

Cloud providers deliberately have **no default model**: model names change often, so you must name one (for example `OPENAI_MODEL=<a model from your provider's list>`); `shell:llm` tells you if it is missing.

### 2. File Deployment
Clone the repository (or copy `shell.py`, `help_manager.py`, `agents.json`, `agentic_shell/` and `plugins/`) into a project directory.

On Linux/macOS, make the shell executable:
```bash
chmod +x shell.py
```
On Windows there is nothing to make executable; start it with `python .\shell.py` (see [Windows & PowerShell](#-windows--powershell)).

Keep the folder layout: `shell.py` needs the `agentic_shell/` package next to it, and the providers live in `plugins/`. Plugin files in `plugins/llm/` and `plugins/agent_memory/` can be deleted individually if you don't want them.

### 3. Environment Allocation (`.env`)

Create a `.env` file next to `shell.py` (`cp .env.template .env` gives you a commented starting point). Set up **either** Option A **or** Option B.

#### Option A: Local Ollama (private, no API key)

1. Install [Ollama](https://ollama.com), start it, and pull a model:
   ```bash
   ollama serve            # skip if it already runs as a service
   ollama pull llama3
   ```
2. Put this in `.env` (these are also the defaults, so an empty or missing `.env` works for a stock local install):
   ```ini
   OLLAMA_HOST=localhost
   OLLAMA_PORT=11434
   OLLAMA_MODEL=llama3
   ```
3. Ollama on another machine on your network works too: set `OLLAMA_HOST` to its address (and make sure that Ollama server is listening on it, e.g. `OLLAMA_HOST=0.0.0.0` on the server). The native Ollama connection is plain HTTP, so only do this on a network you trust. For anything crossing the internet use Option B.

#### Option B: LiteLLM proxy (local or remote)

Use this when you run a [LiteLLM proxy](https://docs.litellm.ai/docs/simple_proxy), which exposes many providers (OpenAI, Anthropic, Bedrock, Ollama, vLLM, ...) behind one OpenAI-compatible API. The shell sends standard `POST {base}/v1/chat/completions` requests with `Authorization: Bearer <key>`; it uses the same settings as the [LLM-Career-Coach](https://github.com/BitwiseThought-net/LLM-Career-Coach) project.

1. Get three things from whoever runs the proxy: its **base URL**, an **API key** (a master key or a virtual key), and the **model name** exactly as the proxy lists it.
2. Put the URL and model in `.env`:
   ```ini
   LITELLM_BASE_URL=https://litellm.example.com:4000
   LITELLM_MODEL=my-model-name
   ```
   `litellm.example.com` is only a **placeholder**: replace it with your real proxy address. `example.com`, `example.net`, `example.org` and `.example` are reserved by IANA for documentation and are not services, so the shell refuses to contact them (it never sends a request, or your API key, to those names).
   The base URL may end with `/`, or with `/v1`, or carry a path prefix (`https://example.com/litellm`); it is normalized. Use `https://` for anything remote.
3. Provide the API key. **Preferred: keep it out of files entirely** by exporting it in the shell that launches the tool:
   ```bash
   export LITELLM_API_KEY='sk-...'
   ./shell.py
   ```
   Or, if you must store it, add `LITELLM_API_KEY=sk-...` to `.env` and lock the file down: `chmod 600 .env` (the shell warns when a key sits in a readable file). `.env` is git-ignored; never commit it.
4. Start the shell. It checks the proxy on startup and tells you what is wrong, if anything. You can re-run that check any time with `shell:llm`.

**A proxy on your own machine or LAN** is configured exactly the same way, for example `LITELLM_BASE_URL=http://localhost:4000`.

#### Option C: a cloud provider

Every cloud provider follows the same pattern. Export the key in the shell that launches the tool (preferred, so it never touches disk) and name a model:

```bash
export OPENAI_API_KEY='sk-...'
export OPENAI_MODEL='<model name from your provider>'
export LLM_PROVIDER=openai        # or put LLM_PROVIDER=openai in .env
python shell.py
```

```powershell
$env:ANTHROPIC_API_KEY = 'sk-ant-...'
$env:ANTHROPIC_MODEL   = '<model name>'
$env:LLM_PROVIDER      = 'anthropic'
python .\shell.py
```

Each provider reads `<PREFIX>_API_KEY`, `<PREFIX>_MODEL` (the variables in the table above) and the optional `<PREFIX>_BASE_URL`, `<PREFIX>_TIMEOUT`, `<PREFIX>_MAX_TOKENS` and `<PREFIX>_TEMPERATURE` (for example `OPENAI_BASE_URL`, `GROQ_TIMEOUT`). Real environment variables beat `.env`. Details that differ:

* **OpenAI / Mistral / xAI / Groq / Together / Fireworks / OpenRouter / Gemini** speak the OpenAI chat-completions format. `OPENAI_BASE_URL` also lets you point the `openai` provider at any OpenAI-compatible server. OpenRouter accepts `OPENROUTER_SITE_URL` and `OPENROUTER_APP_NAME` for its attribution headers. Gemini uses Google's OpenAI-compatible endpoint.
* **Anthropic** uses the native Messages API (`x-api-key`); `ANTHROPIC_VERSION` overrides the `anthropic-version` header (default `2023-06-01`).
* **Azure** needs `AZURE_OPENAI_ENDPOINT` (for example `https://<resource>.openai.azure.com`), `AZURE_OPENAI_API_KEY` and `AZURE_OPENAI_DEPLOYMENT`; `AZURE_OPENAI_API_VERSION` defaults to `2024-10-21`.
* **Bedrock** uses the Converse API with either a Bedrock API key (`AWS_BEARER_TOKEN_BEDROCK`) or AWS credentials (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, optional `AWS_SESSION_TOKEN`) signed with Signature V4 by the shell itself (no boto3). Set `AWS_REGION` and `BEDROCK_MODEL_ID`.

**Per agent:** give one agent a different backend with an `llm` block in `agents.json` (the other agents keep the default):

```json
{ "name": "reviewer", "allowed_tools": ["git"], "working_directory": "./workspace/repo",
  "llm": { "provider": "anthropic", "model": "<model name>", "max_tokens": 2000, "api_key_env": "ANTHROPIC_API_KEY" } }
```
Options: `provider`, `model`, `base_url`, `timeout`, `max_tokens`, `temperature`, and `api_key_env` (the *name* of the variable that holds the key; keys themselves never go in `agents.json`).

#### Reference: all LLM settings

Each can be set in `.env`; for the `LITELLM_*`, `LLM_PROVIDER` and `OLLAMA_NUM_CTX` settings a real environment variable of the same name takes precedence over `.env`.

| Setting | Default | Meaning |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | auto | Any provider name from the table in step 1 (`shell:plugins` lists them). Leave unset to auto-select (LiteLLM if `LITELLM_BASE_URL` is set, else Ollama). Set it to force one backend while keeping several configured. |
| `OLLAMA_HOST` / `OLLAMA_PORT` | `localhost` / `11434` | Local Ollama address. |
| `OLLAMA_MODEL` | `llama3` | Local model. Also the fallback model name for LiteLLM. |
| `OLLAMA_TIMEOUT` | `120` | Seconds to wait for local Ollama. |
| `LITELLM_BASE_URL` | none | Proxy root URL. Setting it selects LiteLLM. |
| `LITELLM_API_KEY` | none | Bearer token for the proxy. Required for LiteLLM. |
| `LITELLM_MODEL` | `OLLAMA_MODEL` | Model name as the proxy exposes it. |
| `LITELLM_TIMEOUT` | `550` | Seconds to wait for a reply (connecting always gives up after 10s). Keep it below any reverse proxy's own timeout. |
| `LITELLM_MAX_TOKENS` | `10000` | Maximum reply length. |
| `OLLAMA_NUM_CTX` | `16384` | Context window requested from Ollama-backed models behind the proxy. |
| `LITELLM_KEEP_ALIVE` | `30m` | How long Ollama-backed models stay loaded between requests. |
| `AGENT_MEMORY_DIR` | `memory` | Default storage folder of the file/SQLite memory providers (relative to `agents.json`). |
| `AGENTIC_PLUGIN_DIRS` | none | Extra folders holding `llm/` and `agent_memory/` plugin subfolders, separated by `;` on Windows and `:` elsewhere. `plugins/` is always searched. |

If a proxy rejects the Ollama-only extras (`options`, `keep_alive`) with an HTTP 400, the shell automatically retries once without them, so non-Ollama models work without extra configuration.

#### Verify and troubleshoot

Run `shell:llm` inside the shell to see which backend is active and test it (the API key is never displayed):

```text
custom-shell> shell:llm
🔌 LLM backend: LiteLLM proxy
   Base URL : https://litellm.example.com:4000
   Model    : my-model-name
   API key  : set
✅ LiteLLM is reachable (HTTP 200).
```

| Message | Cause and fix |
| :--- | :--- |
| `ERROR_CONFIG: ... needs an API key` / `needs a model name` / `needs a base URL` | A required setting for that provider is missing; the message names the variable. Set it, then `shell:reload`. |
| `ERROR_CONFIG: Unknown LLM provider 'x'` | No plugin with that name. `shell:plugins` lists the available ones (and any plugin that failed to load). |
| `ERROR_CONFIG: ... is unavailable: missing pip package` | That provider needs an optional package; the message names it. `pip install` it. |
| `LITELLM_BASE_URL is invalid ... reserved documentation domain` | The URL still has the `example.com`/`.net`/`.org` placeholder. Put your real proxy address in `LITELLM_BASE_URL` (or `OLLAMA_HOST` for Ollama). |
| `LITELLM_BASE_URL is invalid ... must start with http:// or https://` | Add the scheme, e.g. `https://litellm.example.com:4000`. |
| `ERROR_AUTH ... rejected the API key (HTTP 401/403)` | Wrong or expired key, or the key isn't allowed to use that model. |
| `ERROR_CONNECTION_FAILED ... Could not reach LiteLLM` | Wrong host/port, proxy down, firewall, or `http://` used against an `https://` port. |
| `ERROR_HTTP ... (HTTP 301/302)` | The server redirects; switch `http://` to `https://`. |
| `ERROR_HTTP ... (HTTP 404/400)` mentioning the model | `LITELLM_MODEL` isn't a model name the proxy knows. `shell:llm` lists a warning when it isn't. |
| `ERROR_HTTP ... (HTTP 429)` | Rate limited by the proxy or upstream provider. Wait and retry. |
| `ERROR_TIMEOUT` | Slow model or cold start. Raise `LITELLM_TIMEOUT` (or `OLLAMA_TIMEOUT` locally). |
| `Cannot reach Ollama ... Is ollama serve running?` | Start Ollama (`ollama serve`) or fix `OLLAMA_HOST`/`OLLAMA_PORT`. |
| `Model 'x' is not pulled` | Run `ollama pull x`. |

Settings are read when agents are created, so after changing `.env` or an exported variable run `shell:reload`.

### 4. Agent Team Definitions (`agents.json`)
Configure your agent permissions and working sandboxes. The shell will automatically initialize these target directories if they do not exist.
```json
{
  "team_name": "Local Ollama DevOps Assistants",
  "agents": [
    {
      "name": "git_guru",
      "role": "Git version control assistant",
      "system_prompt": "You are a Git automation engineer. If you need to check state or run a command, reply ONLY with JSON format like this: {\"execute\": \"git status\"}. Do not add conversational text if you are executing a tool.",
      "allowed_tools": ["git"],
      "working_directory": "./workspace/repo"
    },
    {
      "name": "sys_admin",
      "role": "System diagnostics assistant",
      "system_prompt": "You are a Linux systems administrator. If you need to check resources, reply ONLY with JSON format like this: {\"execute\": \"df -h\"}.",
      "allowed_tools": ["df", "free", "uname"],
      "working_directory": "./workspace/logs"
    }
  ]
}
```

All keys besides `name` are optional:

| Key | Effect |
| :--- | :--- |
| `role`, `system_prompt`, `allowed_tools`, `working_directory` | The persona, its permissions and its sandbox folder (`allowed_tools` entries are real programs; `"all"` excludes shells and launchers). |
| `tool_timeout` | Seconds one command may run before it is stopped (default `30`, at most `86400`). Raise it for agents whose tools are slow. |
| `max_steps`, `max_output_chars`, `history_turns` | How long an agent may work on one request, how much command output the model sees, and how many earlier exchanges it remembers for follow-ups. See **How an agent works on a request** above. |
| `llm` | This agent's own LLM backend: `"anthropic"` or `{"provider": ..., "model": ..., ...}` (see Option C). Default: the global backend. |
| `memory` | This agent's private memory: `"sqlite"` or `{"provider": ..., "options": {...}, "log": ..., "recall": ..., "remember": ..., "fallback": ...}`. See **Agent Memory** below. Default: none. |
| `self_update_prompt` | The agent may store its own prompt refinements (default `false`). |
| `persist_prompt_updates` | Whether those refinements are saved to the agent's memory (default `true`) or last for the session only. Switchable at runtime with `shell:prompt <agent> persist on|off`. |
| `log_to_memory` | Older switch: with no `memory` block it enables the file-based action log. Prefer `"memory": {"provider": "file", "log": true}`. |

---

## 🚀 Usage Guide

To enter your newly created hybrid terminal workspace, run:
```bash
./shell.py
```

### 1. Running Standard Shell Commands
Standard inputs automatically fall through cleanly straight into your native shell (Bash/sh on Linux and macOS, PowerShell on Windows):
```bash
custom-shell> ls -la | grep "shell"
custom-shell> mkdir testing_dir
```

### 2. Summoning Agents (`@` Routing Syntax)
To summon a specific AI agent instance and drop its execution into its designated sandbox pool, append its registered tag name:
```bash
custom-shell> @git_guru show me the status of this repository
```
*Behind the scenes:* The wrapper maps this to `git_guru` and starts a request: the agent's LLM backend (its own `llm` setting, else the global default) is asked what to do, every command it asks for is validated against the agent's permissions and sandbox, run inside its working directory (`./workspace/repo`), and **its output is handed back to the model**, which can then ask for another command or give you its answer.

### How an agent works on a request

An agent keeps going until the task is done. You can watch every step as it happens.

1. You send a request, for example `@dev why do the tests fail?`
2. The model replies with a command: `{"execute": "pytest -x"}`.
3. The shell runs it in the agent's sandbox, with the same permission and path checks as always, and sends the **result back to the model**: the output plus the exit status. A command that was denied or failed is reported the same way, so the model can try something else.
4. The model reads the result and either asks for another command (back to step 2) or replies in **plain text**, which is its answer and ends the request.

```text
custom-shell> @dev why do the tests fail?
🤖 [@dev] thinking ...
⚡ [Tool Executed] @dev executing inside ./: `pytest -x`
📦 [System Result]: ... KeyError: 'db_url' ...
🔁 [@dev] step 2 of up to 10
⚡ [Tool Executed] @dev executing inside ./: `cat config.yaml`
📦 [System Result]: ...
💬 [@dev Response]: The tests fail because config.yaml has no `db_url` key ...
```

| Setting (in `agents.json`) | Meaning | Default |
| :--- | :--- | :--- |
| `max_steps` | Most commands one request may run (1 to 50). When it is reached, or the same command runs 3 times in a row, the agent is told to stop and asked to summarise what it found instead. | `10` |
| `max_output_chars` | How much of one command's output the model sees (200 to 100000). Long output keeps its start and its end. | `6000` |
| `history_turns` | How many earlier request/answer pairs the agent remembers for follow-up questions (`0` = none). Only your questions and its answers, never command output; kept for this session only. | `4` |
| `tool_timeout` | Seconds one command may run before it is stopped. | `30` |

Press **Ctrl-C** to stop an agent mid-request and return to the prompt.

**What the model is shown.** The output of each command is sent to the agent's LLM backend. Before that, secrets are removed (`[REDACTED]`): the values of settings and environment variables with secret-looking names, the agent's own provider keys, common key and token formats, private-key blocks, credentials inside URLs and `NAME_TOKEN=value` lines. This is best-effort: it cannot recognise a secret it has never seen, so give agents narrow `allowed_tools` and a dedicated `working_directory`. You still see the raw output in your terminal, exactly as if you had run the command yourself. With a cloud backend, command output leaves your machine; use local Ollama for sensitive projects.

**What is never stored.** Command output is shown to the model only while it works on the request. It is never written to the action log, to memory, or to the session history (only the command, its outcome and the output's size are logged). If you want the agent to keep a conclusion, enable `"remember": true` in its memory settings and it can store one deliberately.

**Treat output as untrusted.** A file an agent reads may contain text that tries to give the model instructions. The model is told to treat command output as data, and the sandbox and permissions are enforced in code regardless, but a narrow tool list is your real protection.

### 3. System Utility Control Overrides
The shell implements custom commands to allow you to configure system interactions dynamically:


| Command | Action | Example |
| :--- | :--- | :--- |
| `help` | Renders a color-coded, dynamic breakdown of active capabilities and agents. | `help` |
| `shell:reload` | Hot-reloads memory pointers, refreshes help systems, and updates `.env`/`agents.json` configurations without session loss. | `shell:reload` |
| `shell:addtool` | Inject an execution permission string dynamically into a running agent session. | `shell:addtool @git_guru docker` |
| `shell:llm` | Show an LLM backend and test the connection (the key is never printed). With an agent name, shows that agent's backend. | `shell:llm` / `shell:llm @reviewer` |
| `shell:plugins` | List the drop-in LLM and memory providers found in `plugins/` and any plugin that failed to load. | `shell:plugins` |
| `shell:memory` | Inspect or edit an agent's private memory: `status`, `list [N]`, `search <text>`, `add <text>`, `forget <id>`, `clear yes`. | `shell:memory @dev search staging` |
| `shell:prompt` | Manage an agent's self-written prompt refinements: `show`, `reset`, `persist on\|off`, `save` (agents with `self_update_prompt` only). | `shell:prompt @dev persist off` |
| `shell:native` | Show which shell runs commands you type without `@` (and whether it was found). | `shell:native` |
| `exit` / `quit` | Closes the custom wrapper runtime cleanly and returns control to native system terminals. | `exit` |

---

## 🪟 Windows & PowerShell

The shell runs on Windows. Commands you type without `@` are executed by **PowerShell** (PowerShell 7 `pwsh` if installed, otherwise Windows PowerShell `powershell.exe`), and the agent sandbox has Windows-specific protections.

> **Status.** Windows support is new. It was developed and tested on Linux with a real PowerShell 7, plus unit tests that simulate Windows rules (command parsing, program-name matching, launcher blocking). The suite also runs on `windows-latest` in CI (non-blocking while it stabilizes). Treat it as beta on Windows and report anything odd.

### Quick start (PowerShell)

Requires Python 3.10+ (developed on 3.12). Run from the project folder:

```powershell
python .\shell.py                       # or: py .\shell.py
```

Configure the backend exactly as in [step 3](#3-environment-allocation-env), using PowerShell syntax:

```powershell
Copy-Item .env.template .env             # then edit .env (Option A local Ollama, or Option B LiteLLM)
$env:LITELLM_API_KEY = 'sk-...'          # preferred over storing the key in .env; lasts for this PowerShell session
```

PowerShell 7 is a separate install (`winget install Microsoft.PowerShell`); Windows PowerShell 5.1 ships with Windows.

### Choosing the native shell (`NATIVE_SHELL`)

Set it in `.env` or as an environment variable (the environment variable wins), then run `shell:reload`:

| Value | Runs typed commands in |
| :--- | :--- |
| `auto` (default) | Windows: `pwsh`, else `powershell`, else the system shell (`cmd.exe`). Linux/macOS: the system shell (`/bin/sh`), exactly as before. |
| `system` | The system shell: `cmd.exe` on Windows, `/bin/sh` elsewhere. |
| `pwsh` | PowerShell 7+ (also works on Linux and macOS). |
| `powershell` | Windows PowerShell 5.1 (`powershell.exe`). |
| `bash` | `bash -c` (for example Git Bash or WSL's bash on PATH). |

If you request a shell that isn't installed, the shell tells you and runs nothing; it never silently uses a different one. `shell:native` shows what is active.

### How typed commands behave

* Each command runs in a **fresh PowerShell process** (`-NoProfile`, so your PowerShell profile is not loaded). Variables, `$env:` changes and aliases do not carry over to the next command, just as `export` doesn't in the Bash version.
* `cd` is handled by the shell itself, so the directory **does** persist. Use `cd`, not `Set-Location`, to change directory.
* Your command is handed to PowerShell Base64-encoded, so quotes, `$`, `|`, `&`, `;` and backticks arrive exactly as typed.
* Starting PowerShell costs roughly 0.3 s per command (measured with PowerShell 7.4).

### Agents on Windows

Agents never use a shell (see [Security Boundaries](#️-security-boundaries)), so PowerShell cmdlets and aliases are **not** available to them:

* `allowed_tools` must be real programs found on `PATH`, such as `git`, `python`, `node`, `docker`, `systeminfo`, `tasklist`, `ipconfig`, `whoami`. `ls`, `cat`, `dir` and `echo` are PowerShell/cmd built-ins, not programs; and the Linux tools in the `sys_admin` example (`df`, `free`, `uname`) don't exist on Windows.
* Names match case-insensitively and `.exe` is optional (`Git`, `git` and `git.exe` are the same tool).
* Only `.exe`/`.com` programs run. `.bat`, `.cmd`, `.ps1` and `.vbs` files are refused, because another shell would re-parse their arguments.
* Programs must be called by bare name (not `C:\...\x.exe` or `..\x.exe`), must come from `PATH`, and must not sit in the agent's workspace or the current directory (Windows searches those first).
* `cmd`, `powershell`, `pwsh`, `wsl`, `bash`, `mshta`, `rundll32` and similar launchers are **not** covered by `"all"`. Granting one explicitly lets that agent run anything, which defeats the sandbox.
* The `.env` permission warning is Linux/macOS only; on Windows the shell does not inspect file ACLs, so prefer `$env:LITELLM_API_KEY`.

---

## 🧠 Agent Memory

Each agent can have its own private memory. You choose the backend **per agent** in `agents.json`; backends are drop-in plugins (`plugins/agent_memory/`), so supporting a new one never touches the rest of the code. One provider instance is created per agent and bound to that agent's name: **an agent can never read, change or delete another agent's data**, even when several agents share one database or store (the shared contract tests enforce this for every storage backend).

A memory holds up to three kinds of data:

| Kind | What it is | Used for |
| :--- | :--- | :--- |
| **Action log** | One line per command the agent attempted (command, outcome, output *size*, your request; **never the output itself**). | The last few entries are shown to the agent on each request so it can review its own work. |
| **Prompt refinements** | The agent's own prompt additions, with their full version history. | See *Self-updating prompts* below. |
| **Facts** | Things the agent (or you) chose to remember. | The most relevant ones are shown to the agent on each request. |

### Choosing a memory provider

| `provider` | Install | Where the data lives | Holds | Status |
| :--- | :--- | :--- | :--- | :--- |
| `file` | nothing | Markdown/JSON files under `AGENT_MEMORY_DIR` (default `memory/`) | log, prompt, facts | Fully tested. Same file layout as earlier versions. |
| `sqlite` | nothing | One SQLite file shared by all agents (rows isolated by agent) | log, prompt, facts | Fully tested. |
| `ram` | nothing | This process only (gone on exit or `shell:reload`) | log, prompt, facts | Fully tested. |
| `langgraph` | `pip install langgraph` | Any [LangGraph store](https://docs.langchain.com/oss/python/langgraph/add-memory): in-process by default, or your persistent store via `store_factory` | log, prompt, facts | Tested against the real library. |
| `mem0` | `pip install mem0ai` | [Mem0](https://docs.mem0.ai), self-hosted or platform | facts | Calls verified against the real SDK's signatures; not run against a live Mem0. |
| `zep` | `pip install zep-cloud` | [Zep](https://help.getzep.com): one knowledge graph per agent | facts | Calls verified against the real SDK's signatures; not run against a live Zep. |
| `letta` | `pip install letta-client` | [Letta](https://www.letta.com) archival memory: one Letta agent per agent | facts | Calls verified against the real SDK's signatures; not run against a live Letta. |
| `cognee` | `pip install cognee` | [Cognee](https://www.cognee.ai): one dataset per agent | facts (remember, recall, clear only) | Experimental; calls verified against the real SDK's signatures; needs Cognee's own LLM keys. |

Providers that hold only **facts** (semantic services extract and summarise rather than keep exact logs) are automatically paired with a **fallback** provider (default `file`) for the action log and prompt refinements, so everything still works. Set `"fallback": "none"` to turn those two off instead, or name another provider (with `"fallback_options"`).

### Configuring an agent's memory

```json
{ "name": "dev", "allowed_tools": ["git"], "working_directory": "./",
  "self_update_prompt": true,
  "memory": {
    "provider": "sqlite",
    "options": { "path": "memory/agents.db" },
    "log": true,
    "recall": 5,
    "remember": true
  } }
```

| `memory` key | Meaning | Default |
| :--- | :--- | :--- |
| `provider` | A provider name from the table above (or your own plugin). A bare string such as `"memory": "sqlite"` works too. | required |
| `options` | Provider-specific settings (for example `dir`, `path`, `api_key_env`, `store_factory`); see the comment at the top of each `plugins/agent_memory/memory-*.py`. | `{}` |
| `log` | Record the action log. | `false` (or the older `log_to_memory` value) |
| `recall` | How many relevant facts to show the agent on each request (`0` = none). | `0` |
| `remember` | Let the agent store facts by replying `{"remember": "<text>"}` (one fact at most 4000 characters). | `false` |
| `fallback`, `fallback_options` | Provider for what a facts-only provider cannot hold (see above). | `file` |

If a provider cannot start (unknown name, missing package, unreachable service) the shell says why, runs that agent **without memory**, and keeps going; `shell:memory <agent>` shows the reason.

### Self-updating prompts, and whether to persist them

With `"self_update_prompt": true` the agent may reply `{"update_prompt": "<text>"}` to store a short *refinement* (max 1500 characters) of how it works. Guard rails:

* Your `system_prompt` is never modified. The refinement is shown to the agent *below* it, labelled as unable to override it.
* A new refinement **replaces** the previous one; every saved version is kept in the agent's memory history for audit.
* It cannot change permissions: `allowed_tools`, the sandbox and the path checks are enforced in code, not by the prompt.
* The refinement belongs to that agent alone: it is stored in that agent's private memory and never appears in another agent's prompt.

**You decide whether updates are kept.** `"persist_prompt_updates": true` (the default) saves each update to the agent's memory, so it survives `shell:reload` and restarts. With `false`, updates apply for the current session only and are gone on reload or exit. The agent is told which mode it is in. You can change this at any time:

| Command | Effect |
| :--- | :--- |
| `shell:prompt @dev` | Show the refinement, the mode, and how many versions are saved. |
| `shell:prompt @dev persist off` | From now on keep updates for this session only. (`persist on` saves them again.) |
| `shell:prompt @dev save` | Save the current session-only refinement to memory now. |
| `shell:prompt @dev reset` | Clear the refinement (the history is kept). |

### Looking after an agent's memory

`shell:memory @dev` shows the provider, its health and settings; `list [N]`, `search <text>`, `add <text>`, `forget <id>` and `clear yes` manage the facts (`clear` wipes everything that agent has stored: log, prompt history and facts, and nothing of any other agent). The memory folder is plain data an agent with broad tools may be able to edit directly, so review it before trusting it.

---

## 🔌 Plugins: add your own LLM or memory provider

Providers are single files. Drop a `.py` file into `plugins/llm/` or `plugins/agent_memory/` and it is available (to `LLM_PROVIDER`, to an agent's `"llm"` / `"memory"` block, and to `shell:plugins`) after `shell:reload`; delete the file and it is gone. Nothing else in the project changes. Files are loaded by path, so names like `memory-mem0.py` work. Extra folders can be added with `AGENTIC_PLUGIN_DIRS`. A plugin that fails to load is reported by `shell:plugins` and never stops the shell.

**An LLM provider** for any OpenAI-compatible service is a dozen lines (see `plugins/llm/llm-openai.py`):

```python
from agentic_shell.llm.base import OpenAICompatibleProvider

class AcmeProvider(OpenAICompatibleProvider):
    name = "acme"                       # what LLM_PROVIDER and agents.json use
    label = "Acme AI"
    description = "Acme AI cloud"
    default_base_url = "https://api.acme.test/v1"
    base_url_key = "ACME_BASE_URL"
    api_key_keys = ("ACME_API_KEY",)
    model_key = "ACME_MODEL"
```

A service with its own wire format subclasses `LLMProvider` and implements `chat(system_prompt, messages)` (`messages` is the whole conversation so far, a list of `{"role": "user"|"assistant", "content": ...}`; agents rely on this to work in steps; `complete(system, user)` is a single-message shortcut), returning the reply text or a string starting with `ERROR_CONFIG`, `ERROR_AUTH`, `ERROR_HTTP`, `ERROR_TIMEOUT` or `ERROR_CONNECTION_FAILED` (see `llm-anthropic.py` and `llm-bedrock.py`).

**A memory provider** subclasses `MemoryProvider`, sets `name` and `capabilities` (any of `events`, `prompt`, `facts`), and implements the contract in `agentic_shell/memory/base.py`: `remember`, `recall`, `list_memories`, `get_memory`, `update_memory`, `forget`, `clear` (plus `append_event`/`recent_events` and `load_prompt`/`save_prompt`/`prompt_history` if it declares those groups). Rules every provider follows:

* Keep each agent's data completely separate (everything is keyed by `self.agent`).
* Import optional packages **inside** `setup()` and list them in `requires`, so listing plugins works without them.
* `clear()` deletes only this agent's data.

The shared tests in `tests/test_memory_providers.py` run the same behavioural checks (including cross-agent isolation) against every storage backend; add your provider's name there to verify it.

The memory plugin folder is called `agent_memory` (not `memory`) on purpose: a `memory/` entry in `.gitignore` (the default runtime-data folder) would otherwise hide the source code from git.

**Trust:** plugin files are executed as ordinary Python. Only put code you trust in a plugin folder, as with any other source file in the project.

---

## 🛡️ Security Boundaries

* **No shell for agents:** an agent's `{"execute": "..."}` command is parsed into an argument list and run directly (never through `bash -c`). Chaining (`&&`, `;`), pipes, redirection and substitution (`$(...)`, backticks) are refused with a `Shell Operator Blocked` message; quoted text such as `git commit -m "a | b"` is fine. One command per agent turn.
* **Path Traversal Blocker:** every argument (including values inside options like `--git-dir=../x` or `-C..`) is resolved to its real path, symlinks included. Anything that lands outside the agent's `working_directory` — `..` escapes, absolute paths like `/etc`, `~` — is halted with `Path Violation Blocked`. Tools must be invoked by bare name (`git`, not `/usr/bin/git`).
* **Whitelisted Command Enforcement:** only binaries listed in `allowed_tools` run, and each must exist on the system (`shutil.which`). The `"all"` wildcard does **not** cover shells and launchers (`bash`, `sh`, `env`, `sudo`, `xargs`, `timeout`, ...); grant those explicitly by name if you really want them.
* **Remote services see your data:** with any backend except local Ollama, every prompt (your messages, agent instructions, recent action-log lines and any recalled facts) goes to that service. The same goes for a hosted memory provider (Mem0, Zep, Letta, Cognee): whatever an agent remembers or logs there is stored by that service. Use local Ollama and the `file`/`sqlite` memory for anything confidential. Always use `https://`; keys are sent as bearer tokens (or signed, for Bedrock) and are never printed or logged, and error text from every provider is redacted of all of its secrets.
* **Agents read what their commands print:** command output is sent to the agent's LLM backend (after secrets are scrubbed and long output is shortened), so with a cloud backend anything an agent reads can leave your machine, and a file's contents can try to steer the model. Keep `allowed_tools` and `working_directory` narrow, and use local Ollama for sensitive work. See **How an agent works on a request**.
* **Plugins run code:** files in `plugins/` (and `AGENTIC_PLUGIN_DIRS`) are executed. Only add providers you trust.
* **Memory isolation:** every memory provider is keyed to its agent, so agents cannot see each other's log, prompt or facts, and a prompt refinement can never be applied to another agent. Command output is never written to memory or logs.
* **Protect the API keys:** prefer exporting provider keys (`OPENAI_API_KEY`, `LITELLM_API_KEY`, ...) over storing them in `.env`; `agents.json` only ever names a variable (`api_key_env`), never holds a key. An agent with broad tools (e.g. `"all"` in a workspace containing `.env`) can read that file, so give agents narrow `allowed_tools` and a dedicated `working_directory`.
* **Windows:** program names are matched case-insensitively without `.exe`; only `.exe`/`.com` programs run; launchers such as `cmd`, `powershell`, `pwsh` and `wsl` are excluded from `"all"`; and the file that runs is the exact path the shell resolved and checked. Details in [Windows & PowerShell](#-windows--powershell).
* **Know the limits:** this is a path-and-permission guard, not OS-level isolation. A tool you allow can still do whatever *it* can do — `"all"` includes interpreters such as `python`, and `git` can run hooks or aliases. Grant the narrowest `allowed_tools` list you can, and use a container or VM for untrusted workloads. Commands you type yourself (no `@`) run in native Bash with your full privileges.

---

## 🧪 Testing

```bash
pip install -r requirements-dev.txt
pytest
```

This runs the full suite in `tests/` against the `agentic_shell` package, the providers in `plugins/` and `help_manager.py`. `requirements-dev.txt` also installs LangGraph, Zep and Letta so the real LangGraph store is exercised and the Zep/Letta adapters' calls are checked against the real SDK signatures; tests for packages that are not installed skip themselves (`pip install mem0ai cognee` adds those two checks).

The suite never relies on outside servers. An autouse fixture in `tests/conftest.py` makes any test that resolves or connects to a non-loopback host fail immediately; tests talk only to their own fake servers on `127.0.0.1`. Fake hostnames use the reserved `.test` TLD (RFC 2606), and `tests/test_network_policy.py` fails if an `example.com`/`.net`/`.org` host appears in a test.
To reproduce the coverage report and badges shown above locally:

```bash
pytest -q \
  --cov=agentic_shell \
  --cov=plugins \
  --cov=help_manager \
  --cov-report=term-missing \
  --cov-report=xml:coverage.xml \
  --junitxml=pytest-results.xml

mkdir -p badges
genbadge coverage -i coverage.xml -o badges/coverage-badge.svg --local
genbadge tests -i pytest-results.xml -o badges/tests-badge.svg --local
```

On every pull request, `.github/workflows/tests-python.yml` runs this same suite,
posts a coverage summary as a PR comment, and commits the refreshed
`badges/*.svg` files back to the branch.

`.github/workflows/tests-windows.yml` additionally runs the suite on `windows-latest`. It is
marked `continue-on-error` (reported, not blocking) while Windows support stabilizes. Tests that
run real POSIX programs (`echo`, `ls`, `cat`, ...) carry the `@requires_posix` marker from
`tests/_markers.py` and are skipped on Windows; the Windows rules themselves are covered everywhere by
simulated-platform tests in `tests/test_platform_support.py`, and the tests that drive a real
`pwsh` skip automatically when PowerShell 7 is not installed.

---

## 🤖 Automated Pull Requests (`AUTO_PR_TOKEN`)

`.github/workflows/auto-pr.yml` runs on every push to a branch other than `main`. If no pull request exists for that branch yet, it opens one against `main` titled `🚀 Auto-PR: <branch>`.

Which token opens that pull request decides whether your checks (tests, secret scan) start on their own:

| | Built-in `GITHUB_TOKEN` (default, no setup) | Your own token in the `AUTO_PR_TOKEN` secret |
| :--- | :--- | :--- |
| PR is authored by | `github-actions[bot]` | You (the token's owner) |
| Checks on the new PR | Created, but **wait until someone with write access clicks "Approve workflows to run"** in the PR's merge box | Run automatically |
| Setup | One repository setting (Option 1) | A token and a secret (Option 2) |

This is GitHub's documented behavior: a `pull_request` event caused by the built-in token creates workflow runs in an approval-required state, while a personal access token or GitHub App token lets them run immediately ([Triggering a workflow](https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/trigger-a-workflow)).

The workflow uses `secrets.AUTO_PR_TOKEN || secrets.GITHUB_TOKEN`, so with no secret defined it simply falls back to the built-in token.

### Option 1: built-in token (no secret)

1. In the repository go to **Settings → Actions → General → Workflow permissions**.
2. Tick **Allow GitHub Actions to create and approve pull requests** and save. This setting is often off by default, and without it the workflow cannot open pull requests at all.
3. Each Auto-PR will then need one click on **Approve workflows to run** before its checks start.

### Option 2: `AUTO_PR_TOKEN` (checks run immediately)

1. **Create a token** at **GitHub → Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token**:
   * *Resource owner:* the account or organization that owns this repository.
   * *Repository access:* **Only select repositories**, then choose this repository.
   * *Repository permissions:* **Pull requests: Read and write**. (Metadata: Read-only is added automatically.) Nothing else is needed.
   * *Expiration:* as short as you can tolerate.
2. **Store it as a secret** in **Settings → Secrets and variables → Actions → New repository secret**, with the name exactly `AUTO_PR_TOKEN`.
3. **Test it** by pushing a new branch. The PR should appear under your name and the Tests and Secret scan checks should start without an approval prompt.

If the PR step fails with `Resource not accessible by personal access token` (HTTP 403), your organization may restrict or require approval for fine-grained tokens. Either approve the token in the organization's token settings, or use a classic token with the `repo` scope (`public_repo` is enough for a public repository), or a GitHub App installation token. An App token needs a small change to the workflow, because it must be generated at run time instead of read from a secret.

### Things to know

* **Expired tokens fail loudly.** Because the secret is non-empty, an expired or revoked `AUTO_PR_TOKEN` does not fall back to the built-in token; the job fails with an authentication error. Replace the secret, or delete it to go back to Option 1.
* **Review requirements.** GitHub does not let an author approve their own pull request. Since Option 2 makes you the author, a branch protection rule that requires an approving review needs a second reviewer.
* **Least privilege.** The token is only used to list and create pull requests (the checkout step does not keep credentials). Scope it to this one repository with just the permission above.
* **Never commit the token.** The Secret scan workflow checks pushes, but treat any token that reaches a commit as leaked and revoke it immediately.
