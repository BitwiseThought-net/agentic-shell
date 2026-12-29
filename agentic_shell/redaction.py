"""Removes secrets from text that is about to be sent to an LLM (command output the agent will read).

Two layers, both best-effort:
  1. exact values: every setting or environment variable whose NAME looks secret (API_KEY, TOKEN, SECRET,
     PASSWORD, ...) and every extra secret a provider reports, wherever it appears in the text;
  2. shapes: private-key blocks, well-known token formats, credentials inside URLs, and
     ``NAME_TOKEN=value`` style lines in files.

It cannot recognise an arbitrary secret it has never seen (a password in a file the agent reads), so
agents should still be given narrow tools and a dedicated working directory.
"""
import os
import re

from .settings import ENV_CONFIG

PLACEHOLDER = "[REDACTED]"
MIN_SECRET_LENGTH = 8
SECRET_NAME = re.compile(r"(API_?KEY|TOKEN|SECRET|PASSWORD|PASSWD|ACCESS_?KEY|PRIVATE_?KEY|CREDENTIAL)", re.IGNORECASE)

# A key name that ENDS with a secret word (api_token, DB_PASSWORD, client-secret, AWS_SECRET_ACCESS_KEY, ...).
# "tokenizer", "max_tokens" or "password_policy" do not end with one, so they are left alone.
_KEY_NAME = r"[A-Za-z0-9_.\-]*(?:API_?KEY|ACCESS_?KEY|SECRET_?KEY|PRIVATE_?KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIALS?)"

_SHAPES = [
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.DOTALL), PLACEHOLDER),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}"), PLACEHOLDER),                       # OpenAI / Anthropic style keys
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), PLACEHOLDER),                           # AWS access key id
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"), PLACEHOLDER),                   # GitHub tokens
    (re.compile(r"\bxox[abprs]-[A-Za-z0-9\-]{10,}"), PLACEHOLDER),                # Slack tokens
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}"), PLACEHOLDER),                      # Google API keys
    (re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/\-]{20,}=*"), r"\1" + PLACEHOLDER),
    (re.compile(r"(?<=://)[^/\s:@]+:[^/\s@]+(?=@)"), PLACEHOLDER),                # user:password@host in URLs
    (re.compile(r"\b(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{16,}"), PLACEHOLDER),   # Stripe-style keys
    # name = "quoted value" / "name": "quoted value" / {"token":"x"}, anywhere in a line (JSON, YAML, TOML, shell)
    (re.compile(r"(?i)([\"']?" + _KEY_NAME + r"[\"']?\s*[:=]\s*)([\"'])(.*?)\2"), r"\1\2" + PLACEHOLDER + r"\2"),
    # NAME=value / name: value / export NAME=value with an unquoted value, at the start of a line
    (re.compile(r"(?im)^(\s*(?:export\s+)?[\"']?" + _KEY_NAME + r"[\"']?\s*[:=]\s*)([^\s\"'].*)$"), r"\1" + PLACEHOLDER),
]


def secret_values(extra=()):
    """Every secret value currently known to the shell (settings + environment + the given extras)."""
    found = set()
    for source in (os.environ, ENV_CONFIG):
        for name, value in list(source.items()):
            if isinstance(value, str) and SECRET_NAME.search(name) and len(value.strip()) >= MIN_SECRET_LENGTH:
                found.add(value.strip())
    for value in extra:
        if isinstance(value, str) and len(value.strip()) >= MIN_SECRET_LENGTH:
            found.add(value.strip())
    return sorted(found, key=len, reverse=True)      # longest first so a secret containing another is fully removed


def redact(text, extra=()):
    """``text`` with known secret values and secret-shaped strings replaced by [REDACTED]."""
    text = str(text)
    for value in secret_values(extra):
        text = text.replace(value, PLACEHOLDER)
    for pattern, replacement in _SHAPES:
        text = pattern.sub(replacement, text)
    return text


def shorten(text, limit):
    """Keeps the start and the end of long text (errors tend to be at the end) with a marker in the middle."""
    if len(text) <= limit:
        return text
    head = int(limit * 0.6)
    tail = limit - head
    omitted = len(text) - head - tail
    return f"{text[:head]}\n[... {omitted} characters omitted ...]\n{text[len(text) - tail:]}"
