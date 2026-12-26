"""The interactive shell: command dispatch and the native-shell fall-through."""
import importlib
import os
import sys

import help_manager

from . import llm as llm_factory
from . import agent_memory as memory_factory
from . import platform_support as ps
from .settings import load_env_config
from .team import AI_AGENTS, load_agent_team

MEMORY_USAGE = "Usage: shell:memory <agent_name> [status | list [N] | search <text> | add <text> | forget <id> | clear yes]"
PROMPT_USAGE = "Usage: shell:prompt <agent_name> [show | reset | persist on|off | save]"


def _agent_arg(args):
    """(agent or None, name). Prints the 'not found' message itself."""
    name = args[0].lower().replace("@", "")
    agent = AI_AGENTS.get(name)
    if agent is None:
        print(f"❌ Agent @{name} not found.")
    return agent, name


def _print_plugins():
    llm_factory.registry.ensure_discovered()
    memory_factory.registry.ensure_discovered()
    print("LLM providers (plugins/llm/*.py):")
    print("\n".join(llm_factory.describe_plugins()) or "  (none)")
    print("Memory providers (plugins/agent_memory/*.py):")
    print("\n".join(memory_factory.describe_plugins()) or "  (none)")
    print("Plugin folders: " + ", ".join(llm_factory.registry.roots) + "\n")


def _show_llm(args):
    if args:
        agent, _ = _agent_arg(args)
        if agent is not None:
            print("\n".join(agent.llm.status_lines(True)) + "\n")
        return
    print("\n".join(llm_factory.status_lines(None, True)) + "\n")


def _memory_command(args):
    if not args:
        print(MEMORY_USAGE)
        return
    agent, _ = _agent_arg(args)
    if agent is None:
        return
    mem = agent.memory
    action = args[1].lower() if len(args) > 1 else "status"
    rest = " ".join(args[2:]).strip()
    if isinstance(mem, memory_factory.NullMemory) and action != "status":
        reason = agent.memory_error or 'add a "memory" block to its entry in agents.json'
        print(f"ℹ️ @{agent.name} has no memory configured ({reason}).")
        return
    errors_before = mem.failure_count

    def fail():
        if mem.failure_count > errors_before:
            print(f"⚠️ {mem.errors[-1]}")

    if action == "status":
        ok, message = mem.health()
        print(f"Memory for @{agent.name}: {mem.describe()}")
        print(f"  health : {'✅' if ok else '❌'} {message}")
        print(f"  log    : {'on' if agent.log_enabled else 'off'}   recall: {agent.recall_limit}   "
              f"agent may remember: {'yes' if agent.can_remember else 'no'}")
        if agent.memory_error:
            print(f"  ❌ {agent.memory_error}")
        for error in mem.errors[-3:]:
            print(f"  ⚠️ {error}")
    elif action == "list":
        limit = int(rest) if rest.isdigit() else 50
        records = mem.list_memories(limit)
        print("\n".join(f"  {r.id}  {r.text[:120]}" for r in records) or "  (no memories)")
        fail()
    elif action == "search" and rest:
        records = mem.recall(rest, 10)
        print("\n".join(f"  {r.id}  [{r.score:.2f}]  {r.text[:120]}" for r in records) or "  (no matches)")
        fail()
    elif action == "add" and rest:
        memory_id = mem.remember(rest, {"source": "user"})
        print(f"✅ Stored{f' (id {memory_id})' if memory_id else ''}." if mem.failure_count == errors_before else f"⚠️ {mem.errors[-1]}")
    elif action == "forget" and rest:
        print("✅ Forgotten." if mem.forget(rest) else "ℹ️ No such memory (or the provider cannot forget single items).")
        fail()
    elif action == "clear":
        if rest.lower() == "yes":
            mem.clear()
            print(f"✅ Cleared ALL memory held for @{agent.name} (log, prompt and facts).")
            agent.refinements = ""
            fail()
        else:
            print(f"This deletes ALL memory for @{agent.name} (log, prompt and facts). Run: shell:memory {agent.name} clear yes")
    else:
        print(MEMORY_USAGE)


def _prompt_command(args):
    if not args:
        print(PROMPT_USAGE)
        return
    agent, _ = _agent_arg(args)
    if agent is None:
        return
    action = args[1].lower() if len(args) > 1 else "show"
    if action == "show":
        print(agent.describe_prompt())
    elif action == "reset":
        print(agent.reset_prompt_refinements())
    elif action == "save":
        print(agent.persist_prompt_now())
    elif action == "persist" and len(args) > 2 and args[2].lower() in ("on", "off"):
        print(agent.set_prompt_persistence(args[2].lower() == "on"))
    else:
        print(PROMPT_USAGE)


def _startup_status():
    """Probe remote backends at startup (a local Ollama is not probed, as before)."""
    provider = llm_factory.create_provider(None)
    if not provider.local:
        print("\n".join(llm_factory.status_lines(None, True)) + "\n")
    if ps.resolve_native_shell()["kind"] != "system":
        print("\n".join(ps.native_shell_status_lines()) + "\n")


def main(argv=None):
    ps.prepare_windows_console()

    # Anchor config files to the startup directory so `cd` never breaks shell:reload.
    startup_dir = os.getcwd()
    env_path = os.path.join(startup_dir, ".env")
    agents_path = os.path.join(startup_dir, "agents.json")

    load_env_config(env_path)
    llm_factory.discover()
    memory_factory.discover()
    load_agent_team(agents_path)
    _startup_status()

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
                print("🔄 Re-scanning plugin folders...")
                llm_factory.discover()
                memory_factory.discover()
                print("🔄 Reloading agent configurations from disk...")
                load_agent_team(agents_path)
                _startup_status()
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
                print("\n".join(ps.native_shell_status_lines()) + "\n")
                continue

            if cmd == "shell:llm":
                _show_llm(args)
                continue

            if cmd == "shell:plugins":
                _print_plugins()
                continue

            if cmd == "shell:memory":
                _memory_command(args)
                continue

            if cmd == "shell:prompt":
                _prompt_command(args)
                continue

            if cmd.startswith("@"):
                agent_name = cmd[1:].lower()
                if agent_name in AI_AGENTS:
                    AI_AGENTS[agent_name].activate(user_input.split(None, 1)[1] if args else "")
                else:
                    print(f"❌ Agent @{agent_name} not found.")
                continue

            # Native Fall-Through Engine: anything not explicitly handled above is
            # forwarded to the configured native shell (see platform_support.resolve_native_shell()).
            try:
                ps.run_native_command(user_input)
            except Exception as e:
                print(f"Error: {e}", file=sys.stderr)

        except (EOFError, KeyboardInterrupt):
            print("\nExiting custom shell.")
            break
