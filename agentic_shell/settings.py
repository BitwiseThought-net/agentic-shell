"""Runtime settings: the parsed .env file plus real-environment overrides.

Precedence for a setting read with ``setting(key, env=True)``:
    real environment variable (non-empty)  >  .env file  >  default
Keys read with ``env=False`` (the default) come from .env only, so a stray variable such as the
Ollama *server's* OLLAMA_HOST can never change how this client connects.
"""
import os
import re

# Runtime settings dictionary loaded from the .env file. Mutated IN PLACE so every module that
# imported it keeps seeing the current values after `shell:reload`.
ENV_CONFIG = {}

DEFAULT_ENV = {"OLLAMA_HOST": "localhost", "OLLAMA_PORT": "11434", "OLLAMA_MODEL": "llama3"}
_SECRET_KEY_RE = re.compile(r"(API_KEY|TOKEN|SECRET|PASSWORD|ACCESS_KEY)$", re.IGNORECASE)


def load_env_config(env_path=".env"):
    """Parses a local .env file securely to set up the runtime environment variables."""
    ENV_CONFIG.clear()
    ENV_CONFIG.update(DEFAULT_ENV)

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
        has_secret = any(_SECRET_KEY_RE.search(k) and v for k, v in ENV_CONFIG.items())
        if os.name == "posix" and has_secret and os.stat(env_path).st_mode & 0o077:
            print(f"\033[1;33m⚠️ '{env_path}' holds an API key but is readable by other users. Run: chmod 600 {env_path}\033[0m")
    except Exception as e:
        print(f"⚠️ Error reading environmental configuration file: {e}")


def setting(key, default="", env=False):
    """Reads one setting (see module docstring for precedence). Never returns None."""
    if env:
        from_env = os.environ.get(key, "").strip()
        if from_env:
            return from_env
    value = ENV_CONFIG.get(key, default)
    return default if value is None else value


def number(value, default, cast=float):
    """Parses a numeric setting, falling back to the default on garbage."""
    try:
        return cast(value)
    except (TypeError, ValueError):
        return default
