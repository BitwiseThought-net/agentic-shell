"""Platform support: Linux / macOS / Windows command parsing, program-name rules, and the
selectable native shell (system / PowerShell / bash).

All other modules read ``platform_support.IS_WINDOWS`` through this module at call time, so a single
monkeypatch of that attribute switches the whole code base to Windows rules in tests.
"""
import base64
import os
import shlex
import shutil
import subprocess
import sys

from .settings import ENV_CONFIG

# Launchers/shells that can run arbitrary nested commands. They defeat per-argument
# path checks, so the "all" wildcard does NOT cover them: they must be listed
# explicitly in an agent's allowed_tools to be usable.
LAUNCHER_BINARIES = frozenset({
    "sh", "bash", "dash", "zsh", "ksh", "csh", "tcsh", "fish", "busybox",
    "env", "sudo", "su", "doas", "xargs", "nohup", "exec", "eval", "chroot",
    "setsid", "timeout", "nice", "watch", "script", "pwsh", "powershell",
})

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


def canonical_binary(name, windows=None):
    """Name used to compare programs. Windows is case-insensitive and treats git == git.exe."""
    windows = IS_WINDOWS if windows is None else windows
    if not windows:
        return name
    lowered = name.lower()
    for ext in WINDOWS_EXECUTABLE_EXTENSIONS:
        if lowered.endswith(ext):
            return lowered[: -len(ext)]
    return lowered


def is_launcher(name, windows=None):
    windows = IS_WINDOWS if windows is None else windows
    canonical = canonical_binary(name, windows)
    return canonical in LAUNCHER_BINARIES or (windows and canonical in WINDOWS_LAUNCHER_BINARIES)


def has_path_part(name, windows=None):
    """True if a program name carries a directory part (agents must use bare names)."""
    windows = IS_WINDOWS if windows is None else windows
    return "/" in name or (windows and ("\\" in name or ":" in name))


def split_windows(command_string):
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


def tokenize_command(command_string, windows=None):
    """
    Splits a command into an argv list and reports whether it contains shell control
    syntax. Returns (argv, has_operators). Raises ValueError on unbalanced quotes.

    POSIX uses POSIX rules (shlex). Windows uses split_windows so that backslashes in
    paths (C:\\work\\repo) are NOT treated as escape characters.
    """
    windows = IS_WINDOWS if windows is None else windows
    if windows:
        return split_windows(command_string)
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


def prepare_windows_console():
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
