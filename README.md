[![Secret scan](https://github.com/BitwiseThought-net/agentic-shell/actions/workflows/secret-scan.yml/badge.svg)](https://github.com/BitwiseThought-net/agentic-shell/actions/workflows/secret-scan.yml)
[![Tests](https://github.com/BitwiseThought-net/agentic-shell/actions/workflows/tests-python.yml/badge.svg)](https://github.com/BitwiseThought-net/agentic-shell/actions/workflows/tests-python.yml)
[![Coverage](https://raw.githubusercontent.com/BitwiseThought-net/agentic-shell/main/badges/coverage-badge.svg)](https://github.com/BitwiseThought-net/agentic-shell/actions/workflows/tests-python.yml)
[![Tests Passing](https://raw.githubusercontent.com/BitwiseThought-net/agentic-shell/main/badges/tests-badge.svg)](https://github.com/BitwiseThought-net/agentic-shell/actions/workflows/tests-python.yml)

# 🐚 Agentic Terminal Shell Wrapper

> Stop choosing between a static command line and isolated AI tools. This lightweight shell wrapper (Linux, macOS and Windows) seamlessly blends your native shell (Bash on Linux/macOS, PowerShell on Windows) with autonomous agent teams running on a local Ollama server or a remote LiteLLM proxy, your choice-giving you secure, context-aware AI automation directly inside your terminal, bounded by real system permission engines you control.

---

## Straightforward Architecture
<img width="702" height="555" alt="image" src="https://github.com/user-attachments/assets/5dc3d152-7597-4e9e-ae90-7f6b1dbbba2f" />

---

## ✨ Features

* **Native Shell Fall-Through Engine:** Works just like your native terminal. Any standard command (`ls`, `cd`, `grep`, `docker`) bypasses the AI layer and executes directly in your native shell: Bash/sh on Linux and macOS, **PowerShell on Windows** (or any shell you pick with `NATIVE_SHELL`). See [Windows & PowerShell](#-windows--powershell).
* **Local-first, remote-optional LLM backends:** Run fully local inference with [Ollama](https://ollama.com) (nothing leaves your machine), or point the shell at any local or remote [LiteLLM](https://docs.litellm.ai) proxy. Pure Python standard library, no packages to install.
* **Deterministic Sandbox Scoping:** Every agent is strictly containerized to a dedicated filesystem path defined in JSON, neutralizing path traversal or rogue execution behaviors.
* **Live System Hot-Reloading:** Modify your runtime infrastructure variables (`.env`), add tool permissions, or update agent behaviors (`agents.json`) and refresh them instantly mid-session with `shell:reload`.
* **Color-Coded Help Subsystem:** Fully externalized documentation module mapping custom commands dynamically without clogging main execution flows.

---

## 🏗️ Project Architecture

The workspace is cleanly decoupled into discrete configuration and modular execution boundaries:

```text
├── .env                  # Infrastructure connection configurations (Ignored by Git)
├── agents.json           # Agent persona declarations and sandbox boundaries
├── shell.py              # Main terminal loop, routing core, and permission logic
├── help_manager.py       # Dynamic, colorized documentation generator
├── tests/                # Pytest suite covering shell.py and help_manager.py
├── badges/               # Auto-generated coverage/test badges (see Testing below)
└── workspace/            # Automatic directory containing isolated agent sandboxes
    ├── repo/             # Git Guru target execution workspace
    └── logs/             # Sys Admin target execution workspace
```

---

## ⚙️ Installation & Setup

### 1. Choose your LLM backend

The shell talks to **one** backend at a time. Pick whichever fits; you can switch at any time by editing `.env` and running `shell:reload`.

| | **Local Ollama** (default) | **LiteLLM proxy** (local or remote) |
| :--- | :--- | :--- |
| Where inference runs | Your machine | Wherever your proxy routes to |
| Data leaves your machine | No | Yes, to the proxy and whatever it routes to |
| Needs an API key | No | Yes |
| Selected when | `LITELLM_BASE_URL` is **not** set | `LITELLM_BASE_URL` **is** set |

### 2. File Deployment
Clone or copy `shell.py`, `help_manager.py`, `agents.json` into a project directory.

On Linux/macOS, make the shell executable:
```bash
chmod +x shell.py
```
On Windows there is nothing to make executable; start it with `python .\shell.py` (see [Windows & PowerShell](#-windows--powershell)).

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

#### Reference: all LLM settings

Each can be set in `.env`; for the `LITELLM_*`, `LLM_PROVIDER` and `OLLAMA_NUM_CTX` settings a real environment variable of the same name takes precedence over `.env`.

| Setting | Default | Meaning |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | auto | `ollama` or `litellm`. Leave unset to auto-select (LiteLLM if `LITELLM_BASE_URL` is set, else Ollama). Set it to force one backend while keeping both configured. |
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
| `AGENT_MEMORY_DIR` | `memory` | Where agent logs and prompt refinements are stored (relative to `agents.json`). |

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
| `ERROR_CONFIG: LiteLLM needs both LITELLM_BASE_URL and LITELLM_API_KEY` | One of the two is missing. Set both, then `shell:reload`. |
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

Optional per-agent settings (the two switches default to `false`):

| Key | Effect |
| :--- | :--- |
| `tool_timeout` | Seconds one command may run before it is stopped (default `30`, at most `86400`). Raise it for agents whose tools are slow. |
| `log_to_memory` | The shell appends one line per tool run to `memory/agent_log/<agent>.md` and reminds the agent of its last few actions on each request. |
| `self_update_prompt` | The agent may store its own prompt refinements (see **Agent Memory & Self-Updating Prompts** below). |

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
*Behind the scenes:* The wrapper maps this to `git_guru`, queries your configured LLM backend (local Ollama or a LiteLLM proxy) using its localized system context, receives the `{ "execute": "git status" }` payload structure, validates path permissions, targets `./workspace/repo`, executes the binary, and prints your output return trace.

### 3. System Utility Control Overrides
The shell implements custom commands to allow you to configure system interactions dynamically:


| Command | Action | Example |
| :--- | :--- | :--- |
| `help` | Renders a color-coded, dynamic breakdown of active capabilities and agents. | `help` |
| `shell:reload` | Hot-reloads memory pointers, refreshes help systems, and updates `.env`/`agents.json` configurations without session loss. | `shell:reload` |
| `shell:addtool` | Inject an execution permission string dynamically into a running agent session. | `shell:addtool @git_guru docker` |
| `shell:llm` | Show the active LLM backend (local Ollama or LiteLLM) and test the connection. | `shell:llm` |
| `shell:prompt` | Show or clear an agent's self-written prompt refinements (agents with `self_update_prompt` only). | `shell:prompt @dev show` / `shell:prompt @dev reset` |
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

## 🧠 Agent Memory & Self-Updating Prompts

Both features are opt-in per agent in `agents.json` and store their files under `AGENT_MEMORY_DIR` (default `memory/`, next to `agents.json`).

**Action log (`log_to_memory`).** Every command an agent attempts — including denied and blocked ones — is appended to `memory/agent_log/<agent>.md` by the shell itself, not by the model:

```text
- 2026-12-20T14:41:11 | tool | `ls` | ok | 83 chars | request: "list files"
- 2026-12-20T14:41:11 | prompt_update | 42 chars | request: "optimize yourself"
```

Only the command, outcome (`ok`, `exit_N`, `permission_denied`, `path_blocked`, `operator_blocked`, `timeout`, ...), output *size* and your request are recorded. **Command output is never logged**, so secrets an agent happens to read don't end up in a file you might commit. The last five entries are shown to the agent on each request so it can review its own recent changes.

**Self-updating prompt (`self_update_prompt`).** The agent may reply `{"update_prompt": "<text>"}` to store a short *refinement* (max 1500 characters). Guard rails:

* Your `system_prompt` in `agents.json` is never modified. The refinement is saved separately in `memory/agent_prompts/<agent>.json` and shown to the agent *below* the original, labelled as unable to override it.
* A new refinement **replaces** the previous one; every version is kept in the file's `history` so you can audit or roll back by hand.
* It cannot change permissions: `allowed_tools`, the sandbox and the path checks are enforced in code, not by the prompt.
* Inspect with `shell:prompt @agent`, wipe with `shell:prompt @agent reset`. Refinements persist across `shell:reload` and restarts.
* Treat the memory folder as agent-writable data: review the refinement file before trusting it, and note that an agent with broad tools (like `dev` with `"all"`) can also edit these files directly.

---

## 🛡️ Security Boundaries

* **No shell for agents:** an agent's `{"execute": "..."}` command is parsed into an argument list and run directly (never through `bash -c`). Chaining (`&&`, `;`), pipes, redirection and substitution (`$(...)`, backticks) are refused with a `Shell Operator Blocked` message; quoted text such as `git commit -m "a | b"` is fine. One command per agent turn.
* **Path Traversal Blocker:** every argument (including values inside options like `--git-dir=../x` or `-C..`) is resolved to its real path, symlinks included. Anything that lands outside the agent's `working_directory` — `..` escapes, absolute paths like `/etc`, `~` — is halted with `Path Violation Blocked`. Tools must be invoked by bare name (`git`, not `/usr/bin/git`).
* **Whitelisted Command Enforcement:** only binaries listed in `allowed_tools` run, and each must exist on the system (`shutil.which`). The `"all"` wildcard does **not** cover shells and launchers (`bash`, `sh`, `env`, `sudo`, `xargs`, `timeout`, ...); grant those explicitly by name if you really want them.
* **Remote backends see your data:** with LiteLLM, every prompt (your messages, agent instructions and recent action log lines) goes to the proxy and on to whichever provider it routes to. Use local Ollama for anything confidential. Always use `https://` for remote proxies; the shell sends the API key as a bearer token and never prints or logs it (error text is redacted).
* **Protect the API key:** prefer exporting `LITELLM_API_KEY` over storing it in `.env`. An agent with broad tools (e.g. `"all"` in a workspace containing `.env`) can read that file, so give agents narrow `allowed_tools` and a dedicated `working_directory`.
* **Windows:** program names are matched case-insensitively without `.exe`; only `.exe`/`.com` programs run; launchers such as `cmd`, `powershell`, `pwsh` and `wsl` are excluded from `"all"`; and the file that runs is the exact path the shell resolved and checked. Details in [Windows & PowerShell](#-windows--powershell).
* **Know the limits:** this is a path-and-permission guard, not OS-level isolation. A tool you allow can still do whatever *it* can do — `"all"` includes interpreters such as `python`, and `git` can run hooks or aliases. Grant the narrowest `allowed_tools` list you can, and use a container or VM for untrusted workloads. Commands you type yourself (no `@`) run in native Bash with your full privileges.

---

## 🧪 Testing

```bash
pip install -r requirements-dev.txt
pytest
```

This runs the full suite in `tests/` against `shell.py` and `help_manager.py`.

The suite never relies on outside servers. An autouse fixture in `tests/conftest.py` makes any test that resolves or connects to a non-loopback host fail immediately; tests talk only to their own fake servers on `127.0.0.1`. Fake hostnames use the reserved `.test` TLD (RFC 2606), and `tests/test_network_policy.py` fails if an `example.com`/`.net`/`.org` host appears in a test.
To reproduce the coverage report and badges shown above locally:

```bash
pytest -q \
  --cov=shell \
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
