"""Sandboxed execution of ONE command for an agent.

The command is parsed into an argument vector and run WITHOUT a shell, after three checks:
permission (the program must be in the agent's tool list; the "all" wildcard excludes shells and launchers),
sandbox (every argument must resolve inside the agent's workspace, symlinks included), and, on Windows,
executable policy (only .exe/.com programs resolved from PATH). See README "Security Boundaries".

``run`` returns ``(output_text, status)``; it never raises for expected problems.
"""
import os
import shutil
import subprocess

from . import platform_support as ps

DEFAULT_TOOL_TIMEOUT = 30.0  # seconds one agent command may run; per agent: "tool_timeout"

# Switches of Windows' own System32 tools, which would otherwise be read as paths ("/F" -> C:\F).
# Deliberately an allowlist: elsewhere "/x" can be a real path. Switches that recurse through links
# or read a file or folder list (findstr /S /F /G /D) are left out.
WINDOWS_TOOL_SWITCHES = {
    "tree": frozenset("fa"),
    "find": frozenset("vcni"),
    "findstr": frozenset("belrixvnmop"),
}


def validate_tool_timeout(value):
    """Seconds, > 0 and <= 86400; anything else (None, text, nan, inf, 0, negative) means the default."""
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return DEFAULT_TOOL_TIMEOUT
    return seconds if 0 < seconds <= 86400 else DEFAULT_TOOL_TIMEOUT


class ToolRunner:
    def __init__(self, name, tools, workspace_path, raw_workspace, tool_timeout=None):
        self.name = name
        self.tools = tools  # the agent's own list object: `shell:addtool` mutates it in place
        self.workspace_path = workspace_path
        self.raw_workspace = raw_workspace
        self.tool_timeout = validate_tool_timeout(tool_timeout)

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
        if os.path.splitext(resolved)[1].lower() not in ps.WINDOWS_RUNNABLE_EXTENSIONS:
            return (f"❌ Permission Denied: @{self.name} may only run .exe/.com programs on Windows "
                    f"('{name}' is a script or batch file that another shell would re-parse).")
        folder = os.path.normcase(os.path.dirname(os.path.abspath(resolved)))
        for unsafe in (self.workspace_path, os.getcwd()):
            if folder == os.path.normcase(os.path.abspath(unsafe)):
                return (f"❌ Permission Denied: '{name}' sits in the workspace or current directory, "
                        f"which Windows searches first; @{self.name} may only run programs installed on PATH.")
        return None

    def _is_windows_switch(self, program, arg):
        """True only for a listed switch of the matching tool in System32."""
        system_root = os.environ.get("SystemRoot")
        if not system_root:
            return False
        system32 = os.path.normcase(os.path.abspath(os.path.join(system_root, "System32")))
        if os.path.normcase(os.path.dirname(os.path.abspath(program))) != system32:
            return False
        name = ps.canonical_binary(os.path.basename(program))
        lowered = arg.lower()
        if name == "findstr" and lowered.startswith("/c:"):
            return True  # a literal search string, not a path
        return len(lowered) == 2 and lowered[0] == "/" and lowered[1] in WINDOWS_TOOL_SWITCHES.get(name, ())

    def _argument_violates_sandbox(self, arg):
        """Checks one argv element, including values embedded in options (--opt=VAL, -oVAL)."""
        if arg.startswith("-"):
            if "=" in arg:
                return self._escapes_workspace(arg.split("=", 1)[1])
            if not arg.startswith("--") and len(arg) > 2:
                return self._escapes_workspace(arg[2:])
            return False
        return self._escapes_workspace(arg)

    def run(self, command_string):
        """
        Returns (output, status). Validates permissions, sanitizes file paths, and executes ONE tool inside the
        agent's sandbox path. The command is parsed into an argument vector and run
        without a shell, so chaining, pipes, redirection and substitution are refused
        rather than interpreted.
        """
        if not command_string.strip():
            return "Error: Empty command provided.", "empty"

        try:
            argv, has_operators = ps.tokenize_command(command_string)
        except ValueError as e:
            return f"❌ Syntax Error: could not parse command ({e}).", "syntax_error"

        # 1. Base Binary Permission Check
        base_binary = argv[0]
        if ps.has_path_part(base_binary):
            return f"❌ Path Violation Blocked: @{self.name} must invoke tools by bare name, not path ('{base_binary}').", "path_blocked"

        if ps.canonical_binary(base_binary) in {ps.canonical_binary(t) for t in self.tools}:
            has_permission = True
        else:
            has_permission = "all" in self.tools and not ps.is_launcher(base_binary)

        if not has_permission:
            return f"❌ Permission Denied: @{self.name} is not authorized to run '{base_binary}'.", "permission_denied"

        resolved = shutil.which(base_binary)
        if not resolved:
            return f"❌ System Error: Command binary '{base_binary}' not found on this system.", "not_found"

        if ps.IS_WINDOWS:
            problem = self._windows_executable_problem(resolved)
            if problem:
                return problem, "permission_denied"
            argv = [resolved] + argv[1:]  # run exactly the file we vetted, never a second PATH/cwd lookup

        # 2. No shell syntax: one command at a time.
        if has_operators:
            return (f"❌ Shell Operator Blocked: @{self.name} may run a single command only "
                    f"(no chaining, pipes, redirection or substitution).", "operator_blocked")

        # 3. Strict Workspace Isolation: every argument must resolve inside the sandbox.
        if any(self._argument_violates_sandbox(arg) for arg in argv[1:]
               if not (ps.IS_WINDOWS and self._is_windows_switch(resolved, arg))):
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
