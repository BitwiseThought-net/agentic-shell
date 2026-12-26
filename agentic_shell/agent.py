"""One agent: an identity (role, prompt, tools, workspace) wired to three replaceable parts.

    LLM provider     ``agentic_shell.llm``      what answers (Ollama, LiteLLM, OpenAI, Anthropic, ...)
    ToolRunner       ``agentic_shell.sandbox``  what runs the single command the model may ask for
    memory provider  ``agentic_shell.agent_memory``   where the action log, the agent's own prompt and its facts live

The agent owns no storage and no HTTP code itself, so swapping a provider never touches this file.
"""
import datetime
import json
import os
import re

from . import llm as llm_factory
from . import agent_memory as memory_factory
from .sandbox import ToolRunner

MAX_REFINEMENT_CHARS = 1500   # cap on an agent's self-written prompt refinements
RECENT_ACTIONS_IN_CONTEXT = 5  # how many past log lines an agent is reminded of
MEMORY_TEXT_LIMIT = 4000       # one remembered fact, in characters

SELF_UPDATE_NOTICE = (
    "\n\nYou may improve how you work over time. To store a short, durable refinement of "
    "your working instructions, reply ONLY with JSON like "
    '{"update_prompt": "<up to %d characters>"}. The text REPLACES your previous refinements '
    "and is shown to you below your original instructions on every future request. It can never "
    "override your original rules, remove any functionality, or change what you are permitted to run."
) % MAX_REFINEMENT_CHARS
PERSIST_NOTICE = " Your refinement is kept in your own private memory and survives restarts."
SESSION_NOTICE = " Your refinement lasts only until this shell session ends."
REMEMBER_NOTICE = (
    '\n\nYou have a long-term memory. To store a fact worth keeping, reply with JSON like {"remember": "<fact>"}. '
    "The most relevant stored facts are shown to you below on each request."
)


def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def one_line(text, limit):
    """Collapses whitespace, neutralizes backticks, and truncates for single-line log entries."""
    flat = re.sub(r"\s+", " ", str(text)).replace("`", "'").strip()
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


class AgenticAI:
    def __init__(self, name, role, system_prompt, tools, working_directory, base_dir=None,
                 memory_dir=None, log_to_memory=False, self_update_prompt=False, tool_timeout=None,
                 memory=None, llm=None, persist_prompt_updates=True):
        self.name = name
        self.role = role
        self.system_prompt = system_prompt

        # Resolve and create the agent's unique sandbox directory path.
        # Relative paths resolve against base_dir (the config file's folder)
        # when given, otherwise against the current working directory.
        self.raw_workspace = working_directory or "./workspace/default"
        if base_dir:
            self.workspace_path = os.path.abspath(os.path.join(base_dir, self.raw_workspace))
        else:
            self.workspace_path = os.path.abspath(self.raw_workspace)
        os.makedirs(self.workspace_path, exist_ok=True)
        self.runner = ToolRunner(name, tools, self.workspace_path, self.raw_workspace, tool_timeout)

        # LLM backend: the agent's own "llm" setting, else the global default (see agentic_shell.llm).
        self.llm = llm_factory.create_provider(llm)
        self.model = self.llm.model
        self.timeout = self.llm.timeout

        # Memory: the agent's "memory" block, or (older configs) a file memory from the legacy switches.
        self.memory_error = ""
        spec = memory
        if spec in (None, "", {}) and (log_to_memory or self_update_prompt) and memory_dir:
            spec = {"provider": "file", "options": {"dir": memory_dir}}
        self.memory_spec = {}
        try:
            normalized = memory_factory.normalize_spec(spec)
            self.memory_spec = normalized or {}
            self.memory = memory_factory.build(normalized, name, base_dir or ".", memory_dir or "memory")
        except memory_factory.MemoryUnavailable as error:
            self.memory_error = str(error)
            self.memory = memory_factory.NullMemory()
            print(f"⚠️ @{name}: memory disabled ({error}).")
        self.log_enabled = bool(self.memory_spec.get("log", log_to_memory)) and self.memory.supports("events")
        self.recall_limit = self._parse_recall(self.memory_spec.get("recall")) if self.memory.supports("facts") else 0
        self.can_remember = bool(self.memory_spec.get("remember")) and self.memory.supports("facts")
        self.self_update = bool(self_update_prompt)
        self.persist_prompt = bool(persist_prompt_updates)
        self._session_history = []
        self.refinements = self.memory.load_prompt() if self.self_update else ""
        self._current_request = ""

    def _parse_recall(self, value):
        """How many remembered facts to inject per request. A bad value disables recall with a warning
        instead of failing the whole team."""
        try:
            return max(0, int(value or 0))
        except (TypeError, ValueError):
            print(f"⚠️ @{self.name}: memory \"recall\" must be a whole number (got {value!r}); recall is off.")
            return 0

    @property
    def tools(self):
        """Allowed commands (or ["all"]). Lives on the runner, so reassigning it can never leave stale permissions."""
        return self.runner.tools

    @tools.setter
    def tools(self, value):
        self.runner.tools = value

    @property
    def tool_timeout(self):
        return self.runner.tool_timeout

    # ------------------------------------------------------------------ memory: action log
    def _log(self, kind, line):
        """Appends one entry to this agent's action log. Never raises."""
        if not self.log_enabled:
            return
        before = self.memory.failure_count
        self.memory.append_event(kind, line)
        if self.memory.failure_count > before:
            print(f"⚠️ Could not write memory log for @{self.name}: {self.memory.errors[-1]}")

    def recent_actions(self, count=RECENT_ACTIONS_IN_CONTEXT):
        """Returns the last `count` log entries (oldest first), or [] if none."""
        return self.memory.recent_events(count) if self.log_enabled else []

    # ------------------------------------------------------------------ memory: the agent's own prompt
    def _store_prompt(self, text, action):
        """Persists a refinement if policy and provider allow. Returns (ok, persisted)."""
        if self.persist_prompt and self.memory.supports("prompt"):
            before = self.memory.failure_count
            self.memory.save_prompt(text, action)
            return self.memory.failure_count == before, True
        self._session_history.append({"ts": _now(), "action": action, "text": text})
        return True, False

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
        ok, persisted = self._store_prompt(text, "update")
        if not ok:
            return f"❌ Prompt Update Failed: could not save refinement ({self.memory.errors[-1]})."
        self.refinements = text
        self._log("prompt_update", f"- {_now()} | prompt_update | {len(text)} chars | "
                                   f"request: \"{one_line(self._current_request, 120)}\"")
        if persisted:
            return f"✅ Prompt refinement saved for @{self.name} ({len(text)} characters)."
        return f"✅ Prompt refinement applied for @{self.name}, for this session only ({len(text)} characters)."

    def reset_prompt_refinements(self):
        """Clears the agent's refinements (history is kept). Returns a status message."""
        if not self.self_update:
            return f"ℹ️ @{self.name} does not have self_update_prompt enabled."
        ok, _ = self._store_prompt("", "reset")
        if not ok:
            return f"❌ Prompt Reset Failed: {self.memory.errors[-1]}"
        self.refinements = ""
        self._log("prompt_reset", f"- {_now()} | prompt_reset | refinements cleared by user")
        return f"✅ Cleared prompt refinements for @{self.name}."

    def set_prompt_persistence(self, enabled):
        """Turns persistence of this agent's future prompt updates on or off (runtime switch)."""
        if not self.self_update:
            return f"ℹ️ @{self.name} does not have self_update_prompt enabled."
        self.persist_prompt = bool(enabled)
        if self.persist_prompt and not self.memory.supports("prompt"):
            return (f"⚠️ Persistence is ON for @{self.name}, but its memory ({self.memory.describe()}) cannot store prompts; "
                    "updates will last for this session only. Configure a memory provider (see README).")
        return (f"✅ @{self.name}'s prompt updates will " + ("now be saved to its private memory." if self.persist_prompt
                                                           else "now last for this session only."))

    def persist_prompt_now(self):
        """Saves the current session-only refinement to memory (promote it)."""
        if not self.self_update:
            return f"ℹ️ @{self.name} does not have self_update_prompt enabled."
        if not self.refinements:
            return "ℹ️ Nothing to save: there is no refinement."
        if not self.memory.supports("prompt"):
            return f"❌ @{self.name}'s memory ({self.memory.describe()}) cannot store prompts."
        before = self.memory.failure_count
        self.memory.save_prompt(self.refinements, "save")
        if self.memory.failure_count > before:
            return f"❌ Prompt Save Failed: {self.memory.errors[-1]}"
        return f"✅ Saved @{self.name}'s current refinement to its private memory."

    def describe_prompt(self):
        """Human-readable view of the agent's refinements and how many versions exist."""
        if not self.self_update:
            return f"ℹ️ @{self.name} does not have self_update_prompt enabled."
        stored = len(self.memory.prompt_history()) if self.memory.supports("prompt") else 0
        mode = "saved to memory" if (self.persist_prompt and self.memory.supports("prompt")) else "session only"
        shown = self.refinements if self.refinements else "(none)"
        return (f"Refinements for @{self.name} ({stored} saved version(s); persistence: {mode}; "
                f"memory: {self.memory.describe()}):\n{shown}")

    # ------------------------------------------------------------------ memory: facts
    def remember_fact(self, text):
        text = str(text).strip()
        if not text:
            return "❌ Nothing to remember: the text was empty."
        if not self.memory.supports("facts"):
            return f"❌ @{self.name} has no memory provider that stores facts."
        before = self.memory.failure_count
        memory_id = self.memory.remember(text[:MEMORY_TEXT_LIMIT], {"source": "agent", "request": one_line(self._current_request, 120)})
        if self.memory.failure_count > before:
            return f"❌ Could not store the memory: {self.memory.errors[-1]}"
        return f"✅ Remembered for @{self.name}" + (f" (id {memory_id})." if memory_id else ".")

    # ------------------------------------------------------------------ running things
    def execute_system_tool(self, command_string):
        """Runs one sandboxed command (see ToolRunner) and records the action in the agent's memory log."""
        output, status = self.runner.run(command_string)
        request = f' | request: "{one_line(self._current_request, 120)}"' if self._current_request else ""
        self._log("tool", f"- {_now()} | tool | `{one_line(command_string, 200)}` | {status} | {len(output)} chars{request}")
        return output

    def query_llm(self, system_prompt, prompt):
        """Sends the prompt to this agent's LLM provider."""
        return self.llm.complete(system_prompt, prompt)

    def _build_system_prompt(self, query=""):
        """Original prompt + refinements + notices + recalled facts + recent actions + workspace boundary."""
        prompt = self.system_prompt or ""
        if self.refinements:
            prompt += ("\n\nLearned refinements you wrote earlier (they never override the rules above):\n"
                       + self.refinements)
        if self.self_update:
            persists = self.persist_prompt and self.memory.supports("prompt")
            prompt += SELF_UPDATE_NOTICE + (PERSIST_NOTICE if persists else SESSION_NOTICE)
        if self.can_remember:
            prompt += REMEMBER_NOTICE
        if self.recall_limit and query:
            facts = self.memory.recall(query, self.recall_limit)
            if facts:
                prompt += "\n\nRelevant things you remembered earlier:\n" + "\n".join(f"- {one_line(f.text, 300)}" for f in facts)
        recent = self.recent_actions()
        if recent:
            prompt += "\n\nYour most recent logged actions (oldest first; outputs not shown):\n" + "\n".join(recent)
        # Append target workspace location to system instructions dynamically so the AI is aware of its limits
        return prompt + f"\n\nYour isolated workspace path is explicitly locked to: {self.workspace_path}. You cannot modify anything outside of it."

    def activate(self, user_query):
        """Passes context to the LLM, parses tool directives, or prints text responses."""
        print(f"\n🤖 [\033[1;32m@{self.name}\033[0m] thinking (Using Model: {self.model})...")

        self._current_request = user_query
        try:
            self._activate(user_query)
        finally:
            self._current_request = ""

    def _activate(self, user_query):
        ai_response = self.query_llm(self._build_system_prompt(user_query), user_query)

        if "ERROR_CONNECTION_FAILED" in ai_response or ai_response.startswith(llm_factory.ERROR_PREFIXES):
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
                fact = parsed_command.get("remember")
                if self.can_remember and isinstance(fact, str):
                    print(f"🧠 [\033[1;35mMemory\033[0m] {self.remember_fact(fact)}\n")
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
