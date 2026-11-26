"""
Read-only terminal access (the run_command tool): an allowlist, not a shell.

The restriction is enforced here, in code, not in the prompt:
- No shell. Commands run as an argv list (shell=False), so pipes, ;, &&,
  redirects, $() and backticks do not exist. Globs are not expanded.
- An allowlist of commands. Each one checks its own arguments: only listed
  flags, never a flag that runs or writes something (find -exec/-delete,
  git -c/--output, grep -f ...). There are no interpreters, shells, network
  tools, or commands that change anything.
- Paths must resolve (symlinks followed) inside `terminal.roots` and must not
  match `terminal.deny` (.env files, keys, config.local.yaml, .git/config ...).
  Recursive grep excludes the denied names too.
- A timeout, an output cap, and a minimal environment.
- The output is wrapped as untrusted: file contents can carry prompt injection.

Config (config.yaml `terminal`, overridable per machine in config.local.yaml):
roots, deny, timeout_seconds, max_output_chars.

Self-check (no LLM needed):  python -m tools.terminal_tools
"""
from __future__ import annotations

import fnmatch
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from langchain_core.tools import tool

from utils import wrap_untrusted

DEFAULT_ROOTS = ("~/projects",)
DEFAULT_DENY = (
    ".env", ".env.*", "*.env", "config.local.yaml", ".ssh", ".gnupg", ".aws",
    "*.key", "*.pem", "*.p12", "*.pfx", "id_rsa*", "id_ed25519*", "*credentials*",
    "*secret*", "token.json", "*.keychain*", ".git/config", ".netrc",
)

_POSIX = os.name == "posix"
_MAX_ARG_LEN = 300
# A git revision: HEAD, main, HEAD~2, abc123, v1.0, main..feature. Never a flag,
# never a path (paths go after "--"), never "rev:path" (reads a file from history).
_REVISION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_./~^@{}+-]*$")


class Refused(ValueError):
    """The command or one of its arguments is not allowed. The message is shown to the model."""


@dataclass(frozen=True)
class Policy:
    roots: tuple[Path, ...]
    deny: tuple[str, ...]
    timeout: float = 10.0
    max_output_chars: int = 4000

    @classmethod
    def from_config(cls, config: dict | None) -> "Policy":
        config = config or {}
        roots = tuple(
            Path(os.path.realpath(os.path.expanduser(str(r)))) for r in config.get("roots") or DEFAULT_ROOTS
        )
        return cls(
            roots=roots,
            deny=tuple(config.get("deny") or DEFAULT_DENY),
            timeout=float(config.get("timeout_seconds", 10)),
            max_output_chars=int(config.get("max_output_chars", 4000)),
        )

    def describe_roots(self) -> str:
        return ", ".join(str(r) for r in self.roots)


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

def _denied(parts: tuple[str, ...], deny: tuple[str, ...]) -> str | None:
    """The deny pattern a path matches, if any. Patterns with "/" match trailing components."""
    lowered = tuple(p.lower() for p in parts)
    for pattern in deny:
        pat = pattern.lower()
        if "/" in pat:
            n = pat.count("/") + 1
            for i in range(len(lowered) - n + 1):
                if fnmatch.fnmatchcase("/".join(lowered[i:i + n]), pat):
                    return pattern
        elif any(fnmatch.fnmatchcase(part, pat) for part in lowered):
            return pattern
    return None


def resolve_path(arg: str, cwd: Path, policy: Policy) -> Path:
    """An existing path inside a root and not denied, or Refused."""
    _check_text(arg)
    raw = Path(os.path.expanduser(arg))
    if not raw.is_absolute():
        raw = cwd / raw
    real = Path(os.path.realpath(raw))

    root = next((r for r in policy.roots if real == r or real.is_relative_to(r)), None)
    if root is None:
        raise Refused(f"'{arg}' is outside the allowed folders ({policy.describe_roots()}).")
    # Check the name as given too: a link called .env is refused even if it points somewhere harmless.
    for parts in (real.relative_to(root).parts, Path(os.path.normpath(raw)).parts):
        pattern = _denied(parts, policy.deny)
        if pattern:
            raise Refused(f"'{arg}' is a protected file or folder (matches '{pattern}') and can't be read.")
    if not real.exists():
        raise Refused(f"'{arg}' does not exist.")
    return real


def _check_text(arg: str) -> None:
    if not isinstance(arg, str) or "\x00" in arg or "\n" in arg or len(arg) > _MAX_ARG_LEN:
        raise Refused(f"Invalid argument {arg!r}.")


def _int_arg(value: str, name: str, low: int, high: int) -> str:
    if not value.isdigit() or not low <= int(value) <= high:
        raise Refused(f"{name} must be a number from {low} to {high}.")
    return value


# ---------------------------------------------------------------------------
# The allowlist. Each builder turns the model's args into a full argv, or refuses.
# ---------------------------------------------------------------------------

def _short_flags(letters: str):
    """Accept -x or combined -xyz when every letter is in `letters`."""
    def ok(flag: str) -> bool:
        return len(flag) > 1 and flag[0] == "-" and flag[1] != "-" and all(c in letters for c in flag[1:])
    return ok


def _no_args(argv: list[str]):
    def build(args: list[str], cwd: Path, policy: Policy) -> list[str]:
        if args:
            raise Refused("This command takes no arguments.")
        return list(argv)
    return build


def _flags_then_paths(binary: str, letters: str, *, fixed=(), min_paths=0, max_paths=10, value_flags=None):
    """`binary [fixed] [flags...] path...` — short flags from `letters` (combinable), then validated paths."""
    value_flags = value_flags or {}
    allowed = _short_flags(letters)

    def build(args: list[str], cwd: Path, policy: Policy) -> list[str]:
        argv, paths, i = [binary, *fixed], [], 0
        while i < len(args):
            a = args[i]
            _check_text(a)
            if a in value_flags:
                if i + 1 >= len(args):
                    raise Refused(f"{a} needs a value.")
                argv += [a, value_flags[a](args[i + 1])]
                i += 2
                continue
            if a.startswith("-"):
                if not allowed(a):
                    shown = [f"-{c}" for c in letters] + list(value_flags)
                    raise Refused(f"Flag {a} is not allowed for {binary}. Allowed: {shown or 'none'}.")
                argv.append(a)
            else:
                paths.append(str(resolve_path(a, cwd, policy)))
            i += 1
        if not min_paths <= len(paths) <= max_paths:
            raise Refused(f"{binary} needs {min_paths}–{max_paths} path(s).")
        return argv + (["--"] if paths else []) + paths
    return build


def _find(args: list[str], cwd: Path, policy: Policy) -> list[str]:
    """find PATH [-name P | -iname P | -type f|d | -maxdepth N]... — no actions (-exec, -delete, -fprint)."""
    if not args or args[0].startswith("-"):
        raise Refused("find needs a starting folder first, e.g. ['.', '-name', '*.py'].")
    argv, i = ["find", str(resolve_path(args[0], cwd, policy))], 1
    has_depth = False
    while i < len(args):
        flag = args[i]
        if flag not in ("-name", "-iname", "-type", "-maxdepth") or i + 1 >= len(args):
            raise Refused(f"find only allows -name, -iname, -type and -maxdepth, each with a value (got {flag!r}).")
        value = args[i + 1]
        _check_text(value)
        if flag == "-type" and value not in ("f", "d"):
            raise Refused("-type must be f or d.")
        if flag == "-maxdepth":
            value = _int_arg(value, "-maxdepth", 0, 10)
            has_depth = True
        argv += [flag, value]
        i += 2
    if not has_depth:
        # Options come before tests for GNU find; this one is a global option.
        argv[2:2] = ["-maxdepth", "6"]
    return argv


def _grep(args: list[str], cwd: Path, policy: Policy) -> list[str]:
    """grep [-r -n -i -l -c -w ...] PATTERN PATH... — denied names are excluded from recursive searches."""
    allowed = _short_flags("rnilcw")
    flags, rest = [], []
    for a in args:
        _check_text(a)
        if not rest and a.startswith("-"):
            if not allowed(a):
                raise Refused(f"Flag {a} is not allowed for grep. Allowed: -r -n -i -l -c -w (combinable, e.g. -rn).")
            flags.append(a)
        else:
            rest.append(a)
    if len(rest) < 2:
        raise Refused("grep needs a pattern and at least one path, e.g. ['-rn', 'TODO', 'Karen'].")
    pattern, paths = rest[0], [str(resolve_path(p, cwd, policy)) for p in rest[1:11]]
    excludes = []
    for deny in policy.deny:
        if "/" in deny:
            excludes.append(f"--exclude-dir={deny.split('/')[0]}")
        else:
            excludes += [f"--exclude={deny}", f"--exclude-dir={deny}"]
    # -I skips binary files; -s hides unreadable-file noise.
    return ["grep", "-I", "-s", *flags, *excludes, "--", pattern, *paths]


_GIT_SAFE = [
    "git", "--no-pager",
    # A repository's own config could otherwise run programs on read commands.
    "-c", "core.fsmonitor=false", "-c", "core.pager=cat", "-c", "diff.external=",
    "-c", "core.hooksPath=/dev/null", "-c", "protocol.allow=never",
]
_GIT_SUBCOMMANDS = {
    # subcommand: (allowed flags, takes revisions, takes paths after "--", extra fixed args)
    "status": ({"-s", "--short", "-b", "--branch"}, False, True, []),
    "log": ({"--oneline", "--stat", "-p", "--name-only", "--name-status", "--graph"}, True, True,
            ["--no-ext-diff", "--no-textconv"]),
    "diff": ({"--stat", "--cached", "--staged", "--name-only", "--name-status"}, True, True,
             ["--no-ext-diff", "--no-textconv"]),
    "show": ({"--stat", "--name-only", "--name-status", "--oneline"}, True, False,
             ["--no-ext-diff", "--no-textconv"]),
    # No positionals at all: "git branch NAME" would create a branch.
    "branch": ({"-a", "-v", "-vv", "-r", "--list"}, False, False, []),
}


def _git(args: list[str], cwd: Path, policy: Policy) -> list[str]:
    """git status|log|diff|show|branch with read-only flags. Runs in `cwd`."""
    if not args or args[0] not in _GIT_SUBCOMMANDS:
        raise Refused(f"git subcommand must be one of {sorted(_GIT_SUBCOMMANDS)}.")
    sub, rest = args[0], args[1:]
    allowed, takes_revs, takes_paths, extra = _GIT_SUBCOMMANDS[sub]
    flags, revs, paths = [], [], []
    i, after_dashdash = 0, False
    while i < len(rest):
        a = rest[i]
        _check_text(a)
        if after_dashdash:
            if not takes_paths:
                raise Refused(f"git {sub} takes no paths.")
            paths.append(str(resolve_path(a, cwd, policy)))
        elif a == "--":
            after_dashdash = True
        elif sub == "log" and a == "-n":
            if i + 1 >= len(rest):
                raise Refused("-n needs a number.")
            flags += ["-n", _int_arg(rest[i + 1], "-n", 1, 200)]
            i += 1
        elif a.startswith("-"):
            if a not in allowed:
                raise Refused(f"Flag {a} is not allowed for git {sub}. Allowed: {sorted(allowed)}.")
            flags.append(a)
        elif takes_revs and _REVISION.match(a) and ":" not in a:
            revs.append(a)
        else:
            raise Refused(
                f"{a!r} is not a valid revision for git {sub}. Put file paths after '--', "
                f"e.g. ['{sub}', '--', 'README.md']."
            )
        i += 1
    if sub == "log" and "-n" not in flags:
        flags += ["-n", "20"]
    if sub == "show" and len(revs) > 1:
        raise Refused("git show takes one revision.")
    return [*_GIT_SAFE, sub, *extra, *flags, *revs, *(["--", *paths] if paths else [])]


@dataclass(frozen=True)
class Command:
    binary: str
    build: object         # (args, cwd, policy) -> argv, or raises Refused
    posix_only: bool = True


COMMANDS: dict[str, Command] = {
    "df": Command("df", _no_args(["df", "-h"])),
    "uptime": Command("uptime", _no_args(["uptime"])),
    "ps": Command("ps", _no_args(["ps", "-eo", "pid,pcpu,pmem,comm"])),
    "ports": Command("lsof", _no_args(["lsof", "-nP", "-iTCP", "-sTCP:LISTEN"])),
    "du": Command("du", _flags_then_paths("du", "", fixed=("-sh",), min_paths=1)),
    # No -R: a recursive listing of ~/projects is huge; find covers that.
    "ls": Command("ls", _flags_then_paths("ls", "lahtrS1")),
    "find": Command("find", _find),
    "head": Command("head", _flags_then_paths("head", "", min_paths=1, max_paths=3,
                                              value_flags={"-n": lambda v: _int_arg(v, "-n", 1, 300)})),
    "wc": Command("wc", _flags_then_paths("wc", "lwc", min_paths=1)),
    "grep": Command("grep", _grep),
    # git exists on Windows too; the rest are Unix tools (Windows' find.exe is a different program).
    "git": Command("git", _git, posix_only=False),
}


def available_commands() -> list[str]:
    """The allowlisted commands this machine actually has (Windows lacks df, ps, lsof ...)."""
    path = _env()["PATH"]
    return [
        name for name, cmd in COMMANDS.items()
        if (_POSIX or not cmd.posix_only) and shutil.which(cmd.binary, path=path)
    ]


def build_command(command: str, args: list[str], cwd: str, policy: Policy) -> tuple[list[str], Path]:
    """The argv to run and the folder to run it in, or Refused. Pure: runs nothing."""
    cmd = COMMANDS.get(command)
    if cmd is None:
        raise Refused(f"'{command}' is not an allowed command. Allowed: {sorted(COMMANDS)}.")
    if cmd.posix_only and not _POSIX:
        raise Refused(f"'{command}' isn't available on this machine.")
    if not isinstance(args, list):
        raise Refused("args must be a list of strings, one per argument.")
    workdir = resolve_path(cwd or str(policy.roots[0]), policy.roots[0], policy)
    if not workdir.is_dir():
        raise Refused(f"cwd '{cwd}' is not a folder.")
    return cmd.build([str(a) for a in args], workdir, policy), workdir


def _env() -> dict[str, str]:
    path = os.pathsep.join(p for p in (
        "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin",
    ) if os.path.isdir(p)) if _POSIX else os.environ.get("PATH", "")
    env = {"PATH": path, "LANG": "C", "LC_ALL": "C", "GIT_TERMINAL_PROMPT": "0", "GIT_CONFIG_NOSYSTEM": "1",
           # git status would otherwise refresh .git/index: a write, however harmless
           "GIT_OPTIONAL_LOCKS": "0"}
    for key in ("HOME", "SYSTEMROOT", "USERPROFILE"):   # git needs HOME; Windows needs SYSTEMROOT
        if key in os.environ:
            env[key] = os.environ[key]
    return env


def _top_processes(output: str, limit: int = 25) -> str:
    lines = output.strip().splitlines()
    rows = []
    for line in lines[1:]:
        parts = line.split(None, 3)
        if len(parts) == 4:
            try:
                rows.append((float(parts[1]), parts[0], parts[2], os.path.basename(parts[3])))
            except ValueError:
                continue
    rows.sort(reverse=True)
    return "PID     %CPU  %MEM  COMMAND\n" + "\n".join(
        f"{pid:<7} {cpu:>5.1f} {mem:>5} {name}" for cpu, pid, mem, name in rows[:limit]
    )


def execute(command: str, args: list[str], cwd: str, policy: Policy) -> str:
    """Run one allowlisted command. Returns text for the model; refusals are text too."""
    try:
        argv, workdir = build_command(command, args, cwd, policy)
    except Refused as e:
        return f"Refused: {e}"

    binary = shutil.which(argv[0], path=_env()["PATH"])
    if binary is None:
        return f"Refused: '{argv[0]}' isn't installed on this machine."
    try:
        result = subprocess.run(
            [binary, *argv[1:]], cwd=workdir, env=_env(), capture_output=True, text=True,
            errors="replace", timeout=policy.timeout, stdin=subprocess.DEVNULL, shell=False,
        )
    except subprocess.TimeoutExpired:
        return f"Stopped: '{command}' took longer than {policy.timeout:.0f}s. Narrow it down (a smaller folder, -maxdepth)."

    out = result.stdout
    if command == "ps":
        out = _top_processes(out)
    if result.stderr.strip():
        out += ("\n" if out else "") + "stderr:\n" + result.stderr
    if result.returncode != 0 and not (command == "grep" and result.returncode == 1):
        out += f"\n(exit code {result.returncode})"
    if command == "grep" and result.returncode == 1 and not out.strip():
        out = "No matches."
    if len(out) > policy.max_output_chars:
        out = out[: policy.max_output_chars] + f"\n[... {len(out) - policy.max_output_chars} more characters cut]"
    return wrap_untrusted(out or "(no output)", f"terminal_{command}")


def _policy() -> Policy:
    from settings import CONFIG  # deferred so the self-check runs without Karen's config
    return Policy.from_config(CONFIG.get("terminal"))


@tool
def run_command(command: str, arguments: list[str] | None = None, cwd: str = "") -> str:
    """Run one read-only command on this computer and return its output.

    There is no shell: no pipes, redirects, ;, && or wildcard expansion. Give
    each argument as its own list item. Only files and folders inside the
    owner's projects folder can be read; secrets (.env, keys) are blocked.
    Nothing can be changed, deleted, installed or killed.

    command: one of
      df      free disk space per volume. arguments: []
      uptime  uptime and load. arguments: []
      ps      top processes by CPU. arguments: []
      ports   which processes listen on which TCP ports. arguments: []
      du      size of folders. arguments: [path, ...]
      ls      list a folder. arguments: [flags..., path...], e.g. ["-lh", "Karen"]
      find    find files by name. arguments: [folder, "-name", pattern, "-type", "f" or "d", "-maxdepth", N]
      head    first lines of a file. arguments: ["-n", N, file]
      wc      count lines. arguments: ["-l", file...]
      grep    search text. arguments: [flags..., pattern, path...], e.g. ["-rn", "TODO", "Karen"]
      git     read-only git: status, log, diff, show, branch. e.g. ["log", "--oneline", "-n", "5"]
    arguments: the command's arguments, one string per item.
    cwd: folder to run in, relative to the projects folder (e.g. "Karen"); empty = the projects folder.
    """
    policy = _policy()
    workdir = cwd
    if cwd and not os.path.isabs(os.path.expanduser(cwd)):
        workdir = str(policy.roots[0] / cwd)
    return execute(command, list(arguments or []), workdir, policy)


# ---------------------------------------------------------------------------
# Self-check: python -m tools.terminal_tools
# ---------------------------------------------------------------------------

def _self_check() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outside:
        root = Path(os.path.realpath(tmp))
        (root / "proj").mkdir()
        (root / "proj" / "main.py").write_text("print('hi')\n# TODO: fix\n")
        (root / "proj" / ".env").write_text("SECRET=TODO-leak\n")
        (root / "proj" / "config.local.yaml").write_text("TODO: secret\n")
        (root / "proj" / "keys").mkdir()
        (root / "proj" / "keys" / "server.pem").write_text("TODO pem\n")
        (Path(outside) / "secret.txt").write_text("TODO outside\n")
        os.symlink(Path(outside) / "secret.txt", root / "proj" / "link_out.txt")
        os.symlink(root / "proj" / ".env", root / "proj" / "harmless.txt")
        policy = Policy(roots=(root,), deny=DEFAULT_DENY)

        def refused(command, args, cwd=str(root), needle=""):
            try:
                build_command(command, args, cwd, policy)
            except Refused as e:
                assert needle.lower() in str(e).lower(), (command, args, str(e))
                return
            raise AssertionError(f"not refused: {command} {args}")

        # Not on the allowlist at all.
        for cmd in ("rm", "sh", "bash", "python", "curl", "sudo", "mv", "kill", "cat"):
            refused(cmd, [], needle="not an allowed command")
        # Escapes out of the root.
        refused("head", ["-n", "5", "../" * 8 + "etc/passwd"], needle="outside")
        refused("head", ["-n", "5", "/etc/passwd"], needle="outside")
        refused("head", ["-n", "5", "proj/link_out.txt"], needle="outside")      # symlink out
        refused("ls", [], cwd="/tmp", needle="outside")
        # Protected files, directly or through a harmless-looking symlink.
        refused("head", ["-n", "5", "proj/.env"], needle="protected")
        refused("head", ["-n", "5", "proj/harmless.txt"], needle="protected")
        refused("head", ["-n", "5", "proj/config.local.yaml"], needle="protected")
        refused("head", ["-n", "5", "proj/keys/server.pem"], needle="protected")
        # Flags that execute, write or read arbitrary files.
        refused("find", [".", "-exec", "rm", "{}", ";"], needle="only allows")
        refused("find", [".", "-delete"], needle="only allows")
        refused("find", [".", "-fprint", "x"], needle="only allows")
        refused("grep", ["-f", "patterns", "proj"], needle="not allowed")
        refused("grep", ["-R", "x", "proj"], needle="not allowed")
        refused("git", ["-c", "core.pager=sh", "log"], needle="subcommand")
        refused("git", ["log", "--output=/tmp/x"], needle="not allowed")
        refused("git", ["diff", "--ext-diff"], needle="not allowed")
        refused("git", ["show", "HEAD:.env"], needle="not a valid revision")
        refused("git", ["branch", "evil"], needle="not a valid revision")
        refused("git", ["push"], needle="subcommand")
        refused("git", ["checkout", "main"], needle="subcommand")
        refused("git", ["diff", "--", "proj/.env"], needle="protected")
        refused("ls", ["-R", "proj"], needle="not allowed")
        refused("ls", ["-laR", "proj"], needle="not allowed")
        refused("grep", ["-rnf", "x", "proj"], needle="not allowed")
        refused("grep", ["--include=*.py", "x", "proj"], needle="not allowed")
        refused("df", ["/"], needle="no arguments")
        refused("head", ["-n", "100000", "proj/main.py"], needle="-n must be")
        refused("ls", ["a\x00b"], needle="invalid")
        print("  ok  refused: unlisted commands, escapes, symlinks, secrets, dangerous flags")

        # Shell syntax is just an argument: it reaches no shell.
        build_command("grep", ["-rln", "x", "proj"], str(root), policy)   # combined flags are fine
        build_command("ls", ["-lah", "proj"], str(root), policy)
        argv, _ = build_command("grep", ["-rn", "x; rm -rf ~", "proj"], str(root), policy)
        assert "x; rm -rf ~" in argv and argv[0] == "grep"

        if _POSIX:
            out = execute("grep", ["-rn", "TODO", "proj"], str(root), policy)
            assert "main.py" in out, out
            for leak in ("leak", "secret", "pem", "outside"):
                assert leak not in out.lower(), (leak, out)
            out = execute("head", ["-n", "1", "proj/main.py"], str(root), policy)
            assert "print('hi')" in out, out
            out = execute("find", ["proj", "-name", "*.py"], str(root), policy)
            assert "main.py" in out, out
            assert execute("rm", ["-rf", "proj"], str(root), policy).startswith("Refused:")
            assert (root / "proj" / "main.py").exists()
            print("  ok  ran: grep skips .env/config.local.yaml/*.pem and symlinks out; head; find")

            big = Policy(roots=(root,), deny=DEFAULT_DENY, max_output_chars=50)
            (root / "proj" / "big.txt").write_text("x" * 500)
            assert "more characters cut" in execute("head", ["-n", "5", "proj/big.txt"], str(root), big)
            print("  ok  output capped")

    print(f"  ok  available here: {sorted(available_commands())}")


if __name__ == "__main__":
    _self_check()
