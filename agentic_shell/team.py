"""The agent registry and the loader for agents.json."""
import json
import os

from .agent import AgenticAI
from .settings import setting

AI_AGENTS = {}   # name -> AgenticAI (mutated in place so every importer sees reloads)
DEFAULT_MEMORY_DIR = "memory"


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
        memory_dir = os.path.abspath(os.path.join(base_dir, setting("AGENT_MEMORY_DIR", DEFAULT_MEMORY_DIR)))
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
                max_steps=agent_data.get("max_steps"),
                max_output_chars=agent_data.get("max_output_chars"),
                history_turns=agent_data.get("history_turns"),
                memory=agent_data.get("memory"),
                llm=agent_data.get("llm"),
                persist_prompt_updates=bool(agent_data.get("persist_prompt_updates", True)),
            )
            print(f"  └─ Registered agent: @{name} (Workspace: {new_agents[name].raw_workspace})")

        AI_AGENTS.clear()
        AI_AGENTS.update(new_agents)
        print("Initialization complete. Use @<agent_name> <message> to summon them.\n")
    except Exception as e:
        print(f"⚠️ Warning: Failed to load agent configuration ({e}). Running without AI.\n")
