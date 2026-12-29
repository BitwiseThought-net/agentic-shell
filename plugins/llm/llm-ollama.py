"""Local Ollama (native /api/chat, so an agent can work in multiple steps). The default backend: nothing
leaves your machine.

Settings (.env only, on purpose: the real OLLAMA_HOST variable is the Ollama *server's* bind address
and must not change how this client connects):
    OLLAMA_HOST (default localhost)   OLLAMA_PORT (11434)   OLLAMA_MODEL (llama3)   OLLAMA_TIMEOUT (120)
Per-agent options: model, timeout.
"""
import http.client
import json
import urllib.error
import urllib.request

from agentic_shell.llm.base import CONNECT_TIMEOUT, LLMProvider, as_messages
from agentic_shell.netutil import hostname_of, http_request, reserved_documentation_host, reserved_host_message
from agentic_shell.settings import number

DEFAULT_TIMEOUT = 120.0


class OllamaProvider(LLMProvider):
    name = "ollama"
    label = "local Ollama"
    description = "Local models served by Ollama (private, no API key)"
    local = True

    def setup(self):
        cfg = self.config
        self.host = str(cfg.get("OLLAMA_HOST", "localhost")).strip() or "localhost"
        self.port = str(cfg.get("OLLAMA_PORT", "11434")).strip() or "11434"
        self.model = str(cfg.get("OLLAMA_MODEL", "llama3", option="model")).strip()
        self.timeout = number(cfg.get("OLLAMA_TIMEOUT", "", option="timeout"), DEFAULT_TIMEOUT)
        self.url = f"http://{self.host}:{self.port}/api/chat"

    def chat(self, system_prompt, messages):
        host = hostname_of(self.url)
        if reserved_documentation_host(host):
            return f"ERROR_CONFIG: OLLAMA_HOST is invalid: {reserved_host_message(host)}."
        payload = {"model": self.model, "messages": [{"role": "system", "content": system_prompt}] + as_messages(messages),
                   "stream": False}
        try:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(self.url, data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                res_body = json.loads(response.read().decode("utf-8"))
                return str((res_body.get("message") or {}).get("content", "")).strip()
        except TimeoutError:
            return f"ERROR_TIMEOUT: Ollama at {self.url} did not answer within {self.timeout:g}s."
        except urllib.error.URLError as e:
            return f"ERROR_CONNECTION_FAILED: Could not reach Ollama at {self.url}. Is it running? ({e})"
        except Exception as e:
            return f"ERROR_PARSING: {str(e)}"

    def status_lines(self, check=True):
        lines = ["🔌 LLM backend: local Ollama", f"   Address  : http://{self.host}:{self.port}", f"   Model    : {self.model}"]
        if check:
            lines += self.probe()
        return lines

    def probe(self):
        try:
            status, body = http_request("GET", f"http://{self.host}:{self.port}/api/tags", {}, None,
                                        CONNECT_TIMEOUT, CONNECT_TIMEOUT)
        except ValueError as e:
            return [f"❌ OLLAMA_HOST/OLLAMA_PORT are invalid: {e}."]
        except (OSError, http.client.HTTPException) as e:
            return [f"❌ Cannot reach Ollama at http://{self.host}:{self.port} ({e}). Is `ollama serve` running?"]
        if not 200 <= status < 300:
            return [f"❌ Ollama answered /api/tags with HTTP {status}."]
        lines = [f"✅ Ollama is reachable (HTTP {status})."]
        try:
            names = [m["name"] for m in json.loads(body)["models"]]
        except (ValueError, KeyError, TypeError):
            return lines
        if not any(n == self.model or n.split(":")[0] == self.model for n in names):
            lines.append(f"⚠️ Model '{self.model}' is not pulled. Run: ollama pull {self.model}")
        return lines
