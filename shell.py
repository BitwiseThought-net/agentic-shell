#!/usr/bin/env python3
import sys
import json
import subprocess
import shutil
import importlib
import urllib.request
import urllib.error
import urllib.parse
import http.client
import socket
import base64
import os
import re
import shlex
import datetime

# Import the external colorized help extension
import help_manager

# Runtime settings dictionary loaded from the secure .env file
ENV_CONFIG = {}

def load_env_config(env_path=".env"):
    """Parses a local .env file securely to set up the runtime environment variables."""
    global ENV_CONFIG
    ENV_CONFIG.clear()

    ENV_CONFIG = {
        "OLLAMA_HOST": "localhost",
        "OLLAMA_PORT": "11434",
        "OLLAMA_MODEL": "llama3"
    }

    if not os.path.exists(env_path):
        print(f"\033[1;33m⚠️ Notice: '{env_path}' file not found. Using infrastructure defaults.\033[0m")
        return

    try:
        with open(env_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" in line:
                    key, value = line.split("=", 1)
                    ENV_CONFIG[key.strip()] = value.strip().strip('"').strip("'")
        print("\033[1;32m🔐 Secure system environment settings successfully mounted.\033[0m")
        if os.name == "posix" and ENV_CONFIG.get("LITELLM_API_KEY") and os.stat(env_path).st_mode & 0o077:
            print(f"\033[1;33m⚠️ '{env_path}' holds an API key but is readable by other users. Run: chmod 600 {env_path}\033[0m")
    except Exception as e:
        print(f"⚠️ Error reading environmental configuration file: {e}")

# Launchers/shells that can run arbitrary nested commands. They defeat per-argument
# path checks, so the "all" wildcard does NOT cover them: they must be listed
# explicitly in an agent's allowed_tools to be usable.
LAUNCHER_BINARIES = frozenset({
    "sh", "bash", "dash", "zsh", "ksh", "csh", "tcsh", "fish", "busybox",
    "env", "sudo", "su", "doas", "xargs", "nohup", "exec", "eval", "chroot",
    "setsid", "timeout", "nice", "watch", "script", "pwsh", "powershell",
})

DEFAULT_OLLAMA_TIMEOUT = 120.0
DEFAULT_TOOL_TIMEOUT = 30.0  # seconds one agent command may run; per agent: "tool_timeout"

# Agent memory (see README "Agent Memory & Self-Updating Prompts").
DEFAULT_MEMORY_DIR = "memory"
MAX_REFINEMENT_CHARS = 1500   # cap on an agent's self-written prompt refinements
RECENT_ACTIONS_IN_CONTEXT = 5  # how many past log lines an agent is reminded of

SELF_UPDATE_NOTICE = (
    "\n\nYou may improve how you work over time. To store a short, durable refinement of "
    "your working instructions, reply ONLY with JSON like "
    '{"update_prompt": "<up to %d characters>"}. The text REPLACES your previous refinements '
    "and is shown to you below your original instructions on every future request. It can never "
    "override your original rules, remove any functionality, or change what you are permitted to run."
) % MAX_REFINEMENT_CHARS


def _safe_filename(name):
    """Agent names come from JSON; never let one steer a file path."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]", "_", str(name)).lstrip(".")
    return cleaned or "agent"


def _one_line(text, limit):
    """Collapses whitespace, neutralizes backticks, and truncates for single-line log entries."""
    flat = re.sub(r"\s+", " ", str(text)).replace("`", "'").strip()
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Platform support: Linux / macOS / Windows, with PowerShell as an optional native shell.
#
# Agents never use a shell (argv execution), so what changes per platform is how a
# command is split, how program names are matched, and which programs count as launchers.
# The "native shell" (what runs commands you type WITHOUT a leading @) is separate and
# selectable: see resolve_native_shell().
# ---------------------------------------------------------------------------
IS_WINDOWS = os.name == "nt"

# Extensions Windows resolves for a bare command name (a subset of PATHEXT, lower case).
WINDOWS_EXECUTABLE_EXTENSIONS = (".com", ".exe", ".bat", ".cmd", ".vbs", ".vbe", ".js", ".jse",
                                 ".wsf", ".wsh", ".msc", ".ps1")
# Agents may only start real programs. .bat/.cmd/.ps1/.vbs are interpreted by another shell
# (cmd.exe re-parses arguments), which would reopen the injection the argv design closes.
WINDOWS_RUNNABLE_EXTENSIONS = (".exe", ".com")
# Windows-only launchers: like bash/sh they can run arbitrary nested commands.
WINDOWS_LAUNCHER_BINARIES = frozenset({
    "cmd", "wsl", "mshta", "rundll32", "regsvr32", "cscript", "wscript", "msiexec",
    "schtasks", "runas", "forfiles", "pcalua", "conhost", "powershell_ise",
})

NATIVE_SHELL_CHOICES = ("auto", "system", "pwsh", "powershell", "bash")


def _canonical_binary(name, windows=None):
    """Name used to compare programs. Windows is case-insensitive and treats git == git.exe."""
    windows = IS_WINDOWS if windows is None else windows
    if not windows:
        return name
    lowered = name.lower()
    for ext in WINDOWS_EXECUTABLE_EXTENSIONS:
        if lowered.endswith(ext):
            return lowered[: -len(ext)]
    return lowered


def _is_launcher(name, windows=None):
    windows = IS_WINDOWS if windows is None else windows
    canonical = _canonical_binary(name, windows)
    return canonical in LAUNCHER_BINARIES or (windows and canonical in WINDOWS_LAUNCHER_BINARIES)


def _has_path_part(name, windows=None):
    """True if a program name carries a directory part (agents must use bare names)."""
    windows = IS_WINDOWS if windows is None else windows
    return "/" in name or (windows and ("\\" in name or ":" in name))


def _split_windows(command_string):
    """
    Windows command splitter. Unlike shlex's non-POSIX mode, a quote may start or end
    anywhere inside a word (--message="a b", --format="%h | %s"), and backslashes are
    ordinary characters (C:\\work\\repo). Both ' and " delimit quoted runs.
    Returns (argv, has_operators); unquoted ( ) ; < > | & or a backtick or "$(" count
    as shell syntax. Raises ValueError on an unbalanced quote.
    """
    argv, current, quote, in_token, operators = [], [], None, False, False
    for index, ch in enumerate(command_string):
        if quote:
            if ch == quote:
                quote = None
            else:
                current.append(ch)
        elif ch in "\"'":
            quote, in_token = ch, True
        elif ch.isspace():
            if in_token:
                argv.append("".join(current))
                current, in_token = [], False
        else:
            if ch in "();<>|&`" or command_string.startswith("$(", index):
                operators = True
            current.append(ch)
            in_token = True
    if quote:
        raise ValueError("No closing quotation")
    if in_token:
        argv.append("".join(current))
    return argv, operators


def _tokenize_command(command_string, windows=None):
    """
    Splits a command into an argv list and reports whether it contains shell control
    syntax. Returns (argv, has_operators). Raises ValueError on unbalanced quotes.

    POSIX uses POSIX rules (shlex). Windows uses _split_windows so that backslashes in
    paths (C:\\work\\repo) are NOT treated as escape characters.
    """
    windows = IS_WINDOWS if windows is None else windows
    if windows:
        return _split_windows(command_string)
    lexer = shlex.shlex(command_string, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    lexer.commenters = ""  # '#' is an ordinary character (e.g. `git commit -m '#12'`)
    argv = list(lexer)
    has_operators = any(
        all(ch in "();<>|&" for ch in tok) or "`" in tok or "$(" in tok
        for tok in argv
    )
    return argv, has_operators


def resolve_native_shell():
    """
    Decides which shell runs commands typed without a leading '@'.

    NATIVE_SHELL (real environment variable first, then .env):
      auto        Windows: pwsh, else powershell, else the system shell (cmd.exe).
                  Linux/macOS: the system shell (/bin/sh), exactly as before.
      system      subprocess shell=True (cmd.exe on Windows, /bin/sh elsewhere).
      pwsh        PowerShell 7+ (also available on Linux/macOS).
      powershell  Windows PowerShell 5.1 (powershell.exe).
      bash        bash -c.
    Returns {"requested", "kind", "path", "note", "error"}; kind is None when the
    requested shell cannot be found (error says why).
    """
    requested = (os.environ.get("NATIVE_SHELL", "").strip()
                 or str(ENV_CONFIG.get("NATIVE_SHELL", "auto"))).strip().lower() or "auto"
    note = ""
    if requested not in NATIVE_SHELL_CHOICES:
        note = f"Unknown NATIVE_SHELL '{requested}' (use one of: {', '.join(NATIVE_SHELL_CHOICES)}); using 'auto'."
        requested = "auto"
    result = {"requested": requested, "kind": "system", "path": None, "note": note, "error": ""}
    if requested == "auto":
        if IS_WINDOWS:
            for candidate in ("pwsh", "powershell"):
                found = shutil.which(candidate)
                if found:
                    result.update(kind=candidate, path=found)
                    break
        return result
    if requested == "system":
        return result
    found = shutil.which(requested)
    if found:
        result.update(kind=requested, path=found)
    else:
        result.update(kind=None, error=f"NATIVE_SHELL={requested} but '{requested}' was not found on PATH.")
    return result


def native_shell_argv(kind, path, user_input):
    """Builds the argv for a non-system native shell. PowerShell gets the script Base64-encoded
    (UTF-16LE), which removes every command-line quoting layer between Python and PowerShell."""
    if kind in ("pwsh", "powershell"):
        encoded = base64.b64encode(user_input.encode("utf-16-le")).decode("ascii")
        return [path, "-NoLogo", "-NoProfile", "-EncodedCommand", encoded]
    return [path, "-c", user_input]  # bash


def run_native_command(user_input):
    """Runs a command typed without '@' in the configured native shell."""
    cfg = resolve_native_shell()
    if cfg["kind"] is None:
        print(f"❌ {cfg['error']} Set NATIVE_SHELL to another value (see README) and run shell:reload.", file=sys.stderr)
    elif cfg["kind"] == "system":
        subprocess.run(user_input, shell=True)
    else:
        subprocess.run(native_shell_argv(cfg["kind"], cfg["path"], user_input))


def native_shell_status_lines():
    cfg = resolve_native_shell()
    names = {"system": "the system shell (cmd.exe on Windows, /bin/sh elsewhere)",
             "pwsh": "PowerShell 7+ (pwsh)", "powershell": "Windows PowerShell (powershell.exe)", "bash": "bash"}
    lines = []
    if cfg["note"]:
        lines.append(f"⚠️ {cfg['note']}")
    if cfg["kind"] is None:
        lines.append(f"❌ {cfg['error']}")
    else:
        lines.append(f"🐚 Native commands (typed without @) run in: {names[cfg['kind']]}"
                     + (f"  [{cfg['path']}]" if cfg["path"] else ""))
    return lines


def _prepare_windows_console():
    """No-op off Windows. Turns on ANSI colors in the console and stops emoji from crashing
    a console or redirected stream whose code page cannot encode them."""
    if not IS_WINDOWS:
        return
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
    except Exception:
        pass


# ---------------------------------------------------------------------------
# LLM backends
#
# Two interchangeable backends serve every agent:
#   * "ollama"  - a local Ollama server (native /api/generate). The default.
#   * "litellm" - any OpenAI-compatible LiteLLM proxy, local or remote
#                 (POST {base}/v1/chat/completions, Bearer auth). The wire
#                 contract and variable names follow BitwiseThought-net/LLM-Career-Coach.
# If LLM_PROVIDER is unset, LiteLLM is used when LITELLM_BASE_URL is set,
# otherwise Ollama. Real environment variables override .env for these keys,
# so an API key never has to be written to disk.
# ---------------------------------------------------------------------------
LLM_ENV_KEYS = frozenset({
    "LLM_PROVIDER", "LITELLM_BASE_URL", "LITELLM_API_KEY", "LITELLM_MODEL",
    "LITELLM_MAX_TOKENS", "LITELLM_TIMEOUT", "LITELLM_KEEP_ALIVE", "OLLAMA_NUM_CTX",
})
LLM_PROVIDERS = ("ollama", "litellm")
DEFAULT_LITELLM_TIMEOUT = 550.0     # read timeout; keep below any reverse proxy's own timeout
LITELLM_CONNECT_TIMEOUT = 10.0      # an unreachable proxy fails fast instead of burning the read budget
LITELLM_PREFLIGHT_TIMEOUT = 15.0
DEFAULT_LITELLM_MAX_TOKENS = 10000
DEFAULT_OLLAMA_NUM_CTX = 16384
DEFAULT_LITELLM_KEEP_ALIVE = "30m"
LITELLM_TEMPERATURE = 0.3
LLM_ERROR_PREFIXES = ("ERROR_CONNECTION_FAILED", "ERROR_TIMEOUT", "ERROR_AUTH", "ERROR_HTTP", "ERROR_CONFIG")


def _setting(key, default=""):
    """Reads an LLM setting: real environment (non-empty) first, then .env, then default."""
    if key in LLM_ENV_KEYS:
        from_env = os.environ.get(key, "").strip()
        if from_env:
            return from_env
    value = ENV_CONFIG.get(key, default)
    return default if value is None else value


def _number(value, default, cast=float):
    try:
        return cast(value)
    except (TypeError, ValueError):
        return default


def _normalize_base_url(raw):
    """'https://h:4000/', '.../v1' and '.../v1/' all become the proxy root (path prefixes are kept)."""
    base = (raw or "").strip().rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3].rstrip("/")
    return base


def _display_url(url):
    """The URL without any user:password@ part, safe to print."""
    try:
        parts = urllib.parse.urlsplit(url)
        if parts.hostname:
            host = parts.hostname + (f":{parts.port}" if parts.port else "")
            return urllib.parse.urlunsplit((parts.scheme, host, parts.path, "", ""))
    except ValueError:
        pass
    return url


def _redact(text, secret):
    """Removes the API key from any text that might be shown or logged."""
    return text.replace(secret, "***") if secret else text


def resolve_llm_settings():
    """Computes the effective LLM settings from the environment and .env (see README)."""
    requested = str(_setting("LLM_PROVIDER", "")).strip().lower()
    base_url = _normalize_base_url(_setting("LITELLM_BASE_URL", ""))
    note = ""
    if requested in LLM_PROVIDERS:
        provider = requested
    else:
        provider = "litellm" if base_url else "ollama"
        if requested:
            note = f"Unknown LLM_PROVIDER '{requested}' (use 'ollama' or 'litellm'); auto-selected '{provider}'."
    ollama_model = ENV_CONFIG.get("OLLAMA_MODEL", "llama3")
    return {
        "provider": provider,
        "provider_note": note,
        "base_url": base_url,
        "api_key": str(_setting("LITELLM_API_KEY", "")).strip(),
        "model": str(_setting("LITELLM_MODEL", "")).strip() or ollama_model,
        "timeout": _number(_setting("LITELLM_TIMEOUT", ""), DEFAULT_LITELLM_TIMEOUT),
        "max_tokens": _number(_setting("LITELLM_MAX_TOKENS", ""), DEFAULT_LITELLM_MAX_TOKENS, int),
        "num_ctx": _number(_setting("OLLAMA_NUM_CTX", ""), DEFAULT_OLLAMA_NUM_CTX, int),
        "keep_alive": str(_setting("LITELLM_KEEP_ALIVE", "")).strip() or DEFAULT_LITELLM_KEEP_ALIVE,
    }


def _keepalive_socket_options():
    """A non-streaming completion sends nothing until the model finishes; probe so idle-dropping NATs keep the link."""
    options = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    for name, value in (("TCP_KEEPIDLE", 60), ("TCP_KEEPINTVL", 60), ("TCP_KEEPCNT", 5)):
        if hasattr(socket, name):  # not every OS has these
            options.append((socket.IPPROTO_TCP, getattr(socket, name), value))
    return options


# IANA reserves these names for documentation (RFC 2606). They are not services, and their operator asks
# that they not be relied on for testing or monitoring. The shell therefore never contacts them, which also
# means a placeholder pasted from documentation can never send a real API key to a server you do not own.
RESERVED_DOCUMENTATION_DOMAINS = ("example.com", "example.net", "example.org")


def _reserved_documentation_host(host):
    """True for example.com / .net / .org (and any subdomain) and the reserved .example TLD."""
    name = (host or "").lower().rstrip(".")
    return (name == "example" or name.endswith(".example")
            or any(name == d or name.endswith("." + d) for d in RESERVED_DOCUMENTATION_DOMAINS))


def _reserved_host_message(host):
    return (f"'{host}' is a reserved documentation domain (example.com/.net/.org). It is not a service and must "
            "not be used for testing or monitoring; replace it with your real server address")


def _hostname_of(url):
    try:
        return urllib.parse.urlsplit(url).hostname
    except ValueError:
        return None


def _http_request(method, url, headers, payload, connect_timeout, read_timeout):
    """
    Minimal stdlib HTTP(S) client returning (status, body_text). Separate connect and read
    timeouts, TCP keepalive, no redirects, no proxies. Raises ValueError for a bad URL and
    OSError / http.client.HTTPException (TimeoutError included) for network failures.
    """
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("the URL must start with http:// or https:// (for example https://litellm.example.com:4000)")
    if _reserved_documentation_host(parts.hostname):
        raise ValueError(_reserved_host_message(parts.hostname))
    https = parts.scheme == "https"
    port = parts.port or (443 if https else 80)
    target = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
    connection_class = http.client.HTTPSConnection if https else http.client.HTTPConnection
    connection = connection_class(parts.hostname, port, timeout=connect_timeout)
    try:
        connection.connect()
        for level, option, value in _keepalive_socket_options():
            try:
                connection.sock.setsockopt(level, option, value)
            except OSError:
                pass
        connection.sock.settimeout(read_timeout)
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        request_headers = dict(headers)
        if body is not None:
            request_headers["Content-Type"] = "application/json"
        connection.request(method, target, body=body, headers=request_headers)
        response = connection.getresponse()
        return response.status, response.read().decode("utf-8", errors="replace")
    finally:
        connection.close()


def _error_text(body_text, api_key, limit=300):
    """Extracts a readable message from an OpenAI/LiteLLM-style error body, with the key redacted."""
    message = body_text
    try:
        data = json.loads(body_text)
        if isinstance(data, dict):
            error = data.get("error")
            candidate = error.get("message") if isinstance(error, dict) else (error or data.get("detail") or data.get("message"))
            if isinstance(candidate, str) and candidate.strip():
                message = candidate
    except ValueError:
        pass
    flat = re.sub(r"\s+", " ", _redact(str(message), api_key)).strip()
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def _litellm_failure(status, body_text, api_key, base_url):
    """Maps a non-2xx LiteLLM answer to the shell's ERROR_* convention."""
    if status in (401, 403):
        return f"ERROR_AUTH: LiteLLM at {_display_url(base_url)} rejected the API key (HTTP {status}). Check LITELLM_API_KEY."
    hint = ""
    if status in (301, 302, 307, 308):
        hint = " The server redirected the request; check whether LITELLM_BASE_URL should use https:// instead of http://."
    return (f"ERROR_HTTP: LiteLLM at {_display_url(base_url)} returned an error (HTTP {status}): "
            f"{_error_text(body_text, api_key)}{hint}")


def _models_listed(body_text):
    """Model ids from a GET /v1/models answer, or None if the body isn't the expected shape."""
    try:
        data = json.loads(body_text)
        return [m["id"] for m in data["data"] if isinstance(m, dict) and "id" in m]
    except (ValueError, KeyError, TypeError):
        return None


def llm_status_lines(check=True):
    """Describes the active LLM backend and (optionally) probes it. Never raises, never shows the key."""
    cfg = resolve_llm_settings()
    lines = []
    if cfg["provider_note"]:
        lines.append(f"⚠️ {cfg['provider_note']}")
    if cfg["provider"] == "litellm":
        lines += [f"🔌 LLM backend: LiteLLM proxy",
                  f"   Base URL : {_display_url(cfg['base_url']) or '(not set)'}",
                  f"   Model    : {cfg['model']}",
                  f"   API key  : {'set' if cfg['api_key'] else 'NOT SET'}",
                  f"   Timeout  : {cfg['timeout']:g}s read, {LITELLM_CONNECT_TIMEOUT:g}s connect"]
        if not cfg["base_url"] or not cfg["api_key"]:
            lines.append("❌ LITELLM_BASE_URL and LITELLM_API_KEY must both be set.")
            return lines
        if check:
            lines += _probe_litellm(cfg)
    else:
        host = ENV_CONFIG.get("OLLAMA_HOST", "localhost")
        port = ENV_CONFIG.get("OLLAMA_PORT", "11434")
        lines += ["🔌 LLM backend: local Ollama",
                  f"   Address  : http://{host}:{port}",
                  f"   Model    : {cfg['model']}"]
        if check:
            lines += _probe_ollama(host, port, cfg["model"])
    return lines


def _probe_litellm(cfg):
    url = cfg["base_url"] + "/v1/models"
    try:
        status, body = _http_request("GET", url, {"Authorization": f"Bearer {cfg['api_key']}"}, None,
                                     LITELLM_CONNECT_TIMEOUT, LITELLM_PREFLIGHT_TIMEOUT)
    except ValueError as e:
        return [f"❌ LITELLM_BASE_URL is invalid: {e}."]
    except (OSError, http.client.HTTPException) as e:
        return [f"❌ Cannot reach LiteLLM at {_display_url(cfg['base_url'])}: {_redact(str(e), cfg['api_key'])}"]
    if 200 <= status < 300:
        lines = [f"✅ LiteLLM is reachable (HTTP {status})."]
        listed = _models_listed(body)
        if listed is not None and cfg["model"] not in listed:
            lines.append(f"⚠️ Model '{cfg['model']}' is not in the proxy's model list. Set LITELLM_MODEL "
                         "(a proxy with wildcard routes may still accept it).")
        return lines
    return [f"❌ {_litellm_failure(status, body, cfg['api_key'], cfg['base_url'])}"]


def _probe_ollama(host, port, model):
    try:
        status, body = _http_request("GET", f"http://{host}:{port}/api/tags", {}, None,
                                     LITELLM_CONNECT_TIMEOUT, LITELLM_CONNECT_TIMEOUT)
    except ValueError as e:
        return [f"❌ OLLAMA_HOST/OLLAMA_PORT are invalid: {e}."]
    except (OSError, http.client.HTTPException) as e:
        return [f"❌ Cannot reach Ollama at http://{host}:{port} ({e}). Is `ollama serve` running?"]
    if not 200 <= status < 300:
        return [f"❌ Ollama answered /api/tags with HTTP {status}."]
    lines = [f"✅ Ollama is reachable (HTTP {status})."]
    try:
        names = [m["name"] for m in json.loads(body)["models"]]
    except (ValueError, KeyError, TypeError):
        return lines
    if not any(n == model or n.split(":")[0] == model for n in names):
        lines.append(f"⚠️ Model '{model}' is not pulled. Run: ollama pull {model}")
    return lines


def show_llm_status(check=True):
    for line in llm_status_lines(check):
        print(line)
    print()


class AgenticAI:
    def __init__(self, name, role, system_prompt, tools, working_directory, base_dir=None,
                 memory_dir=None, log_to_memory=False, self_update_prompt=False,
                 tool_timeout=None):
        self.name = name
        self.role = role
        self.system_prompt = system_prompt
        self.tools = tools  # Specific commands or ["all"]
        try:
            self.tool_timeout = float(tool_timeout)
        except (TypeError, ValueError):
            self.tool_timeout = DEFAULT_TOOL_TIMEOUT
        if not 0 < self.tool_timeout <= 86400:  # also rejects nan and inf
            self.tool_timeout = DEFAULT_TOOL_TIMEOUT

        # Resolve and create the agent's unique sandbox directory path.
        # Relative paths resolve against base_dir (the config file's folder)
        # when given, otherwise against the current working directory.
        self.raw_workspace = working_directory or "./workspace/default"
        if base_dir:
            self.workspace_path = os.path.abspath(os.path.join(base_dir, self.raw_workspace))
        else:
            self.workspace_path = os.path.abspath(self.raw_workspace)
        os.makedirs(self.workspace_path, exist_ok=True)

        host = ENV_CONFIG.get("OLLAMA_HOST", "localhost")
        port = ENV_CONFIG.get("OLLAMA_PORT", "11434")
        self.ollama_url = f"http://{host}:{port}/api/generate"
        self.model = ENV_CONFIG.get("OLLAMA_MODEL", "llama3")
        try:
            self.timeout = float(ENV_CONFIG.get("OLLAMA_TIMEOUT", DEFAULT_OLLAMA_TIMEOUT))
        except (TypeError, ValueError):
            self.timeout = DEFAULT_OLLAMA_TIMEOUT

        # Backend selection (local Ollama by default, or a LiteLLM proxy). Resolved at
        # construction, so changes to .env / the environment need `shell:reload`.
        self.llm = resolve_llm_settings()
        if self.llm["provider"] == "litellm":
            self.model = self.llm["model"]
            self.timeout = self.llm["timeout"]

        # Optional persistent memory: an action log and/or self-written prompt refinements.
        # Both are opt-in per agent and need a memory_dir.
        self.memory_dir = os.path.abspath(memory_dir) if memory_dir else None
        self.log_enabled = bool(log_to_memory and self.memory_dir)
        self.self_update = bool(self_update_prompt and self.memory_dir)
        self.refinements = self._load_refinements() if self.self_update else ""
        self._current_request = ""

    # ------------------------------------------------------------------ memory
    @property
    def log_path(self):
        return os.path.join(self.memory_dir, "agent_log", f"{_safe_filename(self.name)}.md")

    @property
    def prompt_path(self):
        return os.path.join(self.memory_dir, "agent_prompts", f"{_safe_filename(self.name)}.json")

    def _log(self, line):
        """Appends one line to this agent's action log. Never raises."""
        if not self.log_enabled:
            return
        try:
            os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
            is_new = not os.path.exists(self.log_path)
            with open(self.log_path, "a", encoding="utf-8") as f:
                if is_new:
                    f.write(f"# Action log for @{self.name}\n\n"
                            "Append-only, written by shell.py. Command output is deliberately NOT recorded.\n\n")
                f.write(line + "\n")
        except OSError as e:
            print(f"⚠️ Could not write memory log for @{self.name}: {e}")

    def recent_actions(self, count=RECENT_ACTIONS_IN_CONTEXT):
        """Returns the last `count` log entries (oldest first), or [] if none."""
        if not self.log_enabled:
            return []
        try:
            with open(self.log_path, "r", encoding="utf-8") as f:
                entries = [ln.rstrip("\n") for ln in f if ln.startswith("- ")]
        except OSError:
            return []
        return entries[-count:]

    def _read_prompt_file(self):
        try:
            with open(self.prompt_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _load_refinements(self):
        text = self._read_prompt_file().get("refinements", "")
        return text if isinstance(text, str) else ""

    def _save_refinements(self, text, action):
        """Persists the current refinements plus an append-only version history."""
        data = self._read_prompt_file()
        history = data.get("history", [])
        if not isinstance(history, list):
            history = []
        history.append({"ts": _now(), "action": action, "text": text})
        os.makedirs(os.path.dirname(self.prompt_path), exist_ok=True)
        with open(self.prompt_path, "w", encoding="utf-8") as f:
            json.dump({"refinements": text, "history": history}, f, indent=2, ensure_ascii=False)

    def apply_prompt_update(self, new_text):
        """Validates and stores a refinement the agent wrote for itself. Returns a status message."""
        if not self.self_update:
            return f"❌ Prompt Update Rejected: @{self.name} is not allowed to update its own prompt."
        text = new_text.strip()
        if not text:
            return "❌ Prompt Update Rejected: refinement was empty."
        if len(text) > MAX_REFINEMENT_CHARS:
            return (f"❌ Prompt Update Rejected: refinement is {len(text)} characters "
                    f"(limit {MAX_REFINEMENT_CHARS}).")
        if text == self.refinements:
            return "ℹ️ Prompt unchanged: that refinement is already in place."
        try:
            self._save_refinements(text, "update")
        except OSError as e:
            return f"❌ Prompt Update Failed: could not save refinement ({e})."
        self.refinements = text
        self._log(f"- {_now()} | prompt_update | {len(text)} chars | "
                  f"request: \"{_one_line(self._current_request, 120)}\"")
        return f"✅ Prompt refinement saved for @{self.name} ({len(text)} characters)."

    def reset_prompt_refinements(self):
        """Clears the agent's refinements (history is kept). Returns a status message."""
        if not self.self_update:
            return f"ℹ️ @{self.name} does not have self_update_prompt enabled."
        try:
            self._save_refinements("", "reset")
        except OSError as e:
            return f"❌ Prompt Reset Failed: {e}"
        self.refinements = ""
        self._log(f"- {_now()} | prompt_reset | refinements cleared by user")
        return f"✅ Cleared prompt refinements for @{self.name}."

    def describe_prompt(self):
        """Human-readable view of the agent's refinements and how many versions exist."""
        if not self.self_update:
            return f"ℹ️ @{self.name} does not have self_update_prompt enabled."
        versions = len(self._read_prompt_file().get("history", []))
        shown = self.refinements if self.refinements else "(none)"
        return (f"Refinements for @{self.name} ({versions} saved version(s); file: {self.prompt_path}):\n{shown}")

    def _escapes_workspace(self, token):
        """True if `token`, interpreted as a path, resolves outside the sandbox (symlinks followed)."""
        if token.startswith("~"):
            return True
        root = os.path.realpath(self.workspace_path)
        candidate = os.path.realpath(os.path.join(root, token))
        root_cmp, candidate_cmp = os.path.normcase(root), os.path.normcase(candidate)
        return not (candidate_cmp == root_cmp or candidate_cmp.startswith(root_cmp + os.sep))

    def _windows_executable_problem(self, resolved):
        """Why this resolved program may not be started by an agent on Windows, or None if it may."""
        name = os.path.basename(resolved)
        if os.path.splitext(resolved)[1].lower() not in WINDOWS_RUNNABLE_EXTENSIONS:
            return (f"❌ Permission Denied: @{self.name} may only run .exe/.com programs on Windows "
                    f"('{name}' is a script or batch file that another shell would re-parse).")
        folder = os.path.normcase(os.path.dirname(os.path.abspath(resolved)))
        for unsafe in (self.workspace_path, os.getcwd()):
            if folder == os.path.normcase(os.path.abspath(unsafe)):
                return (f"❌ Permission Denied: '{name}' sits in the workspace or current directory, "
                        f"which Windows searches first; @{self.name} may only run programs installed on PATH.")
        return None

    def _argument_violates_sandbox(self, arg):
        """Checks one argv element, including values embedded in options (--opt=VAL, -oVAL)."""
        if arg.startswith("-"):
            if "=" in arg:
                return self._escapes_workspace(arg.split("=", 1)[1])
            if not arg.startswith("--") and len(arg) > 2:
                return self._escapes_workspace(arg[2:])
            return False
        return self._escapes_workspace(arg)

    def _run_tool(self, command_string):
        """
        Returns (output, status). Validates permissions, sanitizes file paths, and executes ONE tool inside the
        agent's sandbox path. The command is parsed into an argument vector and run
        without a shell, so chaining, pipes, redirection and substitution are refused
        rather than interpreted.
        """
        if not command_string.strip():
            return "Error: Empty command provided.", "empty"

        try:
            argv, has_operators = _tokenize_command(command_string)
        except ValueError as e:
            return f"❌ Syntax Error: could not parse command ({e}).", "syntax_error"

        # 1. Base Binary Permission Check
        base_binary = argv[0]
        if _has_path_part(base_binary):
            return f"❌ Path Violation Blocked: @{self.name} must invoke tools by bare name, not path ('{base_binary}').", "path_blocked"

        if _canonical_binary(base_binary) in {_canonical_binary(t) for t in self.tools}:
            has_permission = True
        else:
            has_permission = "all" in self.tools and not _is_launcher(base_binary)

        if not has_permission:
            return f"❌ Permission Denied: @{self.name} is not authorized to run '{base_binary}'.", "permission_denied"

        resolved = shutil.which(base_binary)
        if not resolved:
            return f"❌ System Error: Command binary '{base_binary}' not found on this system.", "not_found"

        if IS_WINDOWS:
            problem = self._windows_executable_problem(resolved)
            if problem:
                return problem, "permission_denied"
            argv = [resolved] + argv[1:]  # run exactly the file we vetted, never a second PATH/cwd lookup

        # 2. No shell syntax: one command at a time.
        if has_operators:
            return (f"❌ Shell Operator Blocked: @{self.name} may run a single command only "
                    f"(no chaining, pipes, redirection or substitution).", "operator_blocked")

        # 3. Strict Workspace Isolation: every argument must resolve inside the sandbox.
        if any(self._argument_violates_sandbox(arg) for arg in argv[1:]):
            return f"❌ Path Violation Blocked: @{self.name} attempted an operation outside its sandbox path.", "path_blocked"

        print(f"⚡ [\033[1;33mTool Executed\033[0m] @{self.name} executing inside {self.raw_workspace}: `{command_string}`")

        try:
            # 4. Execute directly (no shell), inside the agent's defined directory
            result = subprocess.run(
                argv,
                cwd=self.workspace_path,
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=self.tool_timeout
            )
            output = result.stdout if result.returncode == 0 else result.stderr
            status = "ok" if result.returncode == 0 else f"exit_{result.returncode}"
            return (output if output.strip() else f"Command completed with exit code {result.returncode}."), status
        except subprocess.TimeoutExpired:
            return f"❌ Execution Error: Command timed out after {self.tool_timeout:g} seconds.", "timeout"
        except Exception as e:
            return f"❌ Execution Error: {str(e)}", "error"

    def execute_system_tool(self, command_string):
        """Runs one sandboxed command (see _run_tool) and records the action in the agent's memory log."""
        output, status = self._run_tool(command_string)
        request = f' | request: "{_one_line(self._current_request, 120)}"' if self._current_request else ""
        self._log(f"- {_now()} | tool | `{_one_line(command_string, 200)}` | {status} | "
                  f"{len(output)} chars{request}")
        return output

    def query_ollama(self, system_prompt, prompt):
        """Sends a POST request to the local Ollama instance configured in the environment."""
        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": system_prompt,
            "stream": False
        }

        host = _hostname_of(self.ollama_url)
        if _reserved_documentation_host(host):
            return f"ERROR_CONFIG: OLLAMA_HOST is invalid: {_reserved_host_message(host)}."

        try:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                self.ollama_url, 
                data=data, 
                headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                res_body = json.loads(response.read().decode("utf-8"))
                return res_body.get("response", "").strip()
        except TimeoutError:
            return f"ERROR_TIMEOUT: Ollama at {self.ollama_url} did not answer within {self.timeout:g}s."
        except urllib.error.URLError as e:
            return f"ERROR_CONNECTION_FAILED: Could not reach Ollama at {self.ollama_url}. Is it running? ({e})"
        except Exception as e:
            return f"ERROR_PARSING: {str(e)}"

    def query_llm(self, system_prompt, prompt):
        """Sends the prompt to whichever backend is configured (local Ollama or a LiteLLM proxy)."""
        if self.llm["provider"] == "litellm":
            return self.query_litellm(system_prompt, prompt)
        return self.query_ollama(system_prompt, prompt)

    def query_litellm(self, system_prompt, prompt):
        """POSTs an OpenAI-style chat completion to {LITELLM_BASE_URL}/v1/chat/completions."""
        cfg = self.llm
        if not cfg["base_url"] or not cfg["api_key"]:
            return "ERROR_CONFIG: LiteLLM needs both LITELLM_BASE_URL and LITELLM_API_KEY (see README)."
        url = cfg["base_url"] + "/v1/chat/completions"
        body = {
            "model": cfg["model"],
            "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}],
            "max_tokens": cfg["max_tokens"],
            "temperature": LITELLM_TEMPERATURE,
            # Ollama-specific extras, forwarded by LiteLLM when it fronts Ollama.
            "options": {"num_ctx": cfg["num_ctx"]},
            "keep_alive": cfg["keep_alive"],
        }
        headers = {"Authorization": f"Bearer {cfg['api_key']}"}
        try:
            status, text = _http_request("POST", url, headers, body, LITELLM_CONNECT_TIMEOUT, cfg["timeout"])
            if status == 400:
                # A backend that rejects the Ollama-only parameters: retry once without them.
                body.pop("options"), body.pop("keep_alive")
                status, text = _http_request("POST", url, headers, body, LITELLM_CONNECT_TIMEOUT, cfg["timeout"])
        except ValueError as e:
            return f"ERROR_CONFIG: LITELLM_BASE_URL is invalid: {e}."
        except TimeoutError:
            return (f"ERROR_TIMEOUT: LiteLLM at {_display_url(cfg['base_url'])} did not answer within "
                    f"{cfg['timeout']:g}s (raise LITELLM_TIMEOUT, but keep it below any reverse proxy's own timeout).")
        except (OSError, http.client.HTTPException) as e:
            return (f"ERROR_CONNECTION_FAILED: Could not reach LiteLLM at {_display_url(cfg['base_url'])}. "
                    f"({_redact(str(e), cfg['api_key'])})")
        if not 200 <= status < 300:
            return _litellm_failure(status, text, cfg["api_key"], cfg["base_url"])
        try:
            content = json.loads(text)["choices"][0]["message"]["content"]
            return (content or "").strip() if isinstance(content, (str, type(None))) else str(content)
        except (ValueError, KeyError, IndexError, TypeError) as e:
            return f"ERROR_PARSING: unexpected LiteLLM response shape ({type(e).__name__})."

    def _build_system_prompt(self):
        """Original prompt + learned refinements + self-update notice + recent actions + workspace boundary."""
        prompt = self.system_prompt or ""
        if self.refinements:
            prompt += ("\n\nLearned refinements you wrote earlier (they never override the rules above):\n"
                       + self.refinements)
        if self.self_update:
            prompt += SELF_UPDATE_NOTICE
        recent = self.recent_actions()
        if recent:
            prompt += "\n\nYour most recent logged actions (oldest first; outputs not shown):\n" + "\n".join(recent)
        # Append target workspace location to system instructions dynamically so the AI is aware of its limits
        return prompt + f"\n\nYour isolated workspace path is explicitly locked to: {self.workspace_path}. You cannot modify anything outside of it."

    def activate(self, user_query):
        """Passes context to Ollama, parses tool directives, or prints text responses."""
        print(f"\n🤖 [\033[1;32m@{self.name}\033[0m] thinking (Using Model: {self.model})...")

        self._current_request = user_query
        try:
            self._activate(user_query)
        finally:
            self._current_request = ""

    def _activate(self, user_query):
        ai_response = self.query_llm(self._build_system_prompt(), user_query)

        if "ERROR_CONNECTION_FAILED" in ai_response or ai_response.startswith(LLM_ERROR_PREFIXES):
            print(f"❌ {ai_response}\n")
            return

        try:
            clean_json = ai_response.replace("```json", "").replace("```", "").strip()
            parsed_command = json.loads(clean_json)

            if isinstance(parsed_command, dict):
                handled = False
                refinement = parsed_command.get("update_prompt")
                if self.self_update and isinstance(refinement, str):
                    print(f"🧠 [\033[1;35mPrompt Update\033[0m] {self.apply_prompt_update(refinement)}\n")
                    handled = True
                if isinstance(parsed_command.get("execute"), str):
                    tool_output = self.execute_system_tool(parsed_command["execute"])
                    print(f"📦 [\033[1;34mSystem Result\033[0m]:\n{tool_output}\n")
                    handled = True
                if handled:
                    return
        except json.JSONDecodeError:
            pass

        print(f"💬 [\033[1;32m@{self.name} Response\033[0m]:\n{ai_response}\n")


# Global runtime dictionary to store initialized agents
AI_AGENTS = {}

def load_agent_team(config_path="agents.json"):
    """Reads JSON configuration file and dynamically updates the AI_AGENTS runtime.

    The new team replaces the old one only if the whole file loads successfully,
    so a bad entry never leaves a half-loaded team. Relative agent workspaces are
    resolved against the config file's folder, not the shell's current directory.
    """
    try:
        with open(config_path, "r") as f:
            config = json.load(f)

        print(f"📦 Initializing Agent Team: {config.get('team_name', 'Unnamed Team')}")
        base_dir = os.path.dirname(os.path.abspath(config_path))
        memory_dir = os.path.abspath(os.path.join(base_dir, ENV_CONFIG.get("AGENT_MEMORY_DIR", DEFAULT_MEMORY_DIR)))
        new_agents = {}

        for agent_data in config.get("agents", []):
            name = agent_data["name"].lower()
            new_agents[name] = AgenticAI(
                name=name,
                role=agent_data.get("role"),
                system_prompt=agent_data.get("system_prompt"),
                tools=agent_data.get("allowed_tools", []),
                working_directory=agent_data.get("working_directory"),
                base_dir=base_dir,
                memory_dir=memory_dir,
                log_to_memory=bool(agent_data.get("log_to_memory", False)),
                self_update_prompt=bool(agent_data.get("self_update_prompt", False)),
                tool_timeout=agent_data.get("tool_timeout"),
            )
            print(f"  └─ Registered agent: @{name} (Workspace: {new_agents[name].raw_workspace})")

        AI_AGENTS.clear()
        AI_AGENTS.update(new_agents)
        print("Initialization complete. Use @<agent_name> <message> to summon them.\n")
    except Exception as e:
        print(f"⚠️ Warning: Failed to load agent configuration ({e}). Running without AI.\n")

def main():
    _prepare_windows_console()

    # Anchor config files to the startup directory so `cd` never breaks shell:reload.
    startup_dir = os.getcwd()
    env_path = os.path.join(startup_dir, ".env")
    agents_path = os.path.join(startup_dir, "agents.json")

    load_env_config(env_path)
    load_agent_team(agents_path)
    if resolve_llm_settings()["provider"] == "litellm":
        show_llm_status()
    if resolve_native_shell()["kind"] != "system":
        print("\n".join(native_shell_status_lines()) + "\n")

    while True:
        try:
            user_input = input("custom-shell> ").strip()
            if not user_input:
                continue

            tokens = user_input.split()
            cmd = tokens[0] if tokens else ""
            args = tokens[1:]

            if cmd == "help":
                help_manager.display_help(AI_AGENTS)
                continue

            if cmd in ["exit", "quit"]:
                print("Exiting custom shell.")
                break

            if cmd == "cd":
                try:
                    destination = user_input[len("cd"):].strip() or "."
                    if len(destination) >= 2 and destination[0] == destination[-1] and destination[0] in "\"'":
                        destination = destination[1:-1]
                    os.chdir(os.path.expanduser(destination))
                except Exception as e:
                    print(f"cd: {e}", file=sys.stderr)
                continue

            if cmd == "shell:reload":
                print("🔄 Hot-reloading system configuration environment variables...")
                load_env_config(env_path)
                print("🔄 Reloading agent configurations from disk...")
                load_agent_team(agents_path)
                if resolve_llm_settings()["provider"] == "litellm":
                    show_llm_status()
                if resolve_native_shell()["kind"] != "system":
                    print("\n".join(native_shell_status_lines()))
                print("🔄 Hot-reloading help_manager module components...")
                importlib.reload(help_manager)
                print("✨ Core systems completely synchronized.\n")
                continue

            if cmd == "shell:addtool":
                if len(args) < 2:
                    print("Usage: shell:addtool <agent_name> <tool_name>")
                    continue
                target_agent = args[0].lower().replace("@", "")
                new_tool = args[1]

                if target_agent in AI_AGENTS:
                    if new_tool not in AI_AGENTS[target_agent].tools:
                        AI_AGENTS[target_agent].tools.append(new_tool)
                        print(f"✅ Dynamic update: Added tool '{new_tool}' to @{target_agent}")
                    else:
                        print(f"ℹ️ Tool '{new_tool}' is already assigned to @{target_agent}")
                else:
                    print(f"❌ Agent @{target_agent} not found.")
                continue

            if cmd == "shell:native":
                print("\n".join(native_shell_status_lines()) + "\n")
                continue

            if cmd == "shell:llm":
                show_llm_status()
                continue

            if cmd == "shell:prompt":
                if not args:
                    print("Usage: shell:prompt <agent_name> [show|reset]")
                    continue
                target_agent = args[0].lower().replace("@", "")
                action = args[1].lower() if len(args) > 1 else "show"
                if target_agent not in AI_AGENTS:
                    print(f"❌ Agent @{target_agent} not found.")
                elif action == "show":
                    print(AI_AGENTS[target_agent].describe_prompt())
                elif action == "reset":
                    print(AI_AGENTS[target_agent].reset_prompt_refinements())
                else:
                    print("Usage: shell:prompt <agent_name> [show|reset]")
                continue

            if cmd.startswith("@"):
                agent_name = cmd[1:].lower()
                if agent_name in AI_AGENTS:
                    AI_AGENTS[agent_name].activate(user_input.split(None, 1)[1] if args else "")
                else:
                    print(f"❌ Agent @{agent_name} not found.")
                continue

            # Native Fall-Through Engine: anything not explicitly handled above is
            # forwarded to the configured native shell (see resolve_native_shell()).
            try:
                run_native_command(user_input)
            except Exception as e:
                print(f"Error: {e}", file=sys.stderr)

        except (EOFError, KeyboardInterrupt):
            print("\nExiting custom shell.")
            break


if __name__ == "__main__":
    main()
