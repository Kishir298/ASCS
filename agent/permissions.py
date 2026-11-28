"""Permission modes and command authorization for A.S.C.S.

Task modes (``PLAN`` / ``BUILD`` / ``AUTO``) answer *what the agent is doing*.
Permission modes answer *what it may do without asking*:

``ASK``
    Every terminal-command execution requires approval.  Workspace-mutating
    file tools also require approval.  Read-only inspection tools run.

``ALLOW_FOR_ME``
    Verified read-only operations run automatically, and commands matching an
    explicitly approved persistent rule run automatically.  Everything else
    requires approval.

``FULL_ACCESS``
    No interactive approvals inside the configured workspace.  Catastrophic
    host-destroying commands remain hard-denied, and workspace containment is
    still enforced by :class:`agent.workspace.Workspace`.

Command analysis inspects the executable, arguments, working directory and
shell composition.  It never classifies a command as safe merely because it
starts with an allowed word: chaining (``;`` ``&&`` ``||``), pipes,
redirection, command substitution, newlines and interpreter invocation make a
command *compound* or *opaque*, which always requires approval.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import shlex
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

PERMISSION_MODES = ("ASK", "ALLOW_FOR_ME", "FULL_ACCESS")
DEFAULT_PERMISSION_MODE = "FULL_ACCESS"
PERMISSION_RULES_PATH = "permission_rules.json"
MAX_COMMAND_LENGTH = 8192

# Tools that never change state and never execute arbitrary commands.
READ_ONLY_TOOLS = frozenset(
    {
        "list_directory",
        "read_file",
        "search_files",
        "inspect_environment",
        "git_status",
        "git_diff",
        "set_plan",
    }
)

# Tools that change the workspace or host.
SENSITIVE_TOOLS = frozenset(
    {
        "write_file",
        "apply_patch",
        "delete_file",
        "move_file",
        "copy_file",
        "run_command",
    }
)

INTERPRETERS = frozenset(
    {
        "python",
        "python3",
        "py",
        "node",
        "deno",
        "bun",
        "bash",
        "sh",
        "zsh",
        "fish",
        "powershell",
        "pwsh",
        "cmd",
        "perl",
        "ruby",
        "php",
    }
)

# Narrow read-only command surface for ALLOW_FOR_ME.
_READ_ONLY_EXECUTABLES = frozenset(
    {
        "ls",
        "dir",
        "pwd",
        "where",
        "which",
        "cat",
        "type",
        "head",
        "tail",
        "wc",
        "echo",
    }
)

_GIT_READ_ONLY_SUBCOMMANDS = frozenset(
    {"status", "diff", "log", "show", "rev-parse", "ls-files", "describe", "blame"}
)
_GIT_FLAGS_DENIED = frozenset(
    {"-c", "-C", "--exec-path", "--output", "--ext-diff", "--textconv"}
)

# Commands that remain denied even in FULL_ACCESS.  These destroy the host or
# escape every reasonable workspace boundary.
_CATASTROPHIC_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\brm\s+(-[a-zA-Z]*[rf][a-zA-Z]*\s+)+(/|~|\$HOME)(\s|$)",
        r"\brm\s+-rf\s+/\s*$",
        r"\bmkfs(\.\w+)?\b",
        r"\bdd\s+[^\n]*\bof=/dev/",
        r"\b(shutdown|reboot|halt|poweroff)\b",
        r"\bdiskpart\b",
        r"\bformat\s+[a-zA-Z]:",
        r"\bdel\s+/s\s+/q\s+[a-zA-Z]:\\",
        r"\brd\s+/s\s+/q\s+[a-zA-Z]:\\",
        r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:",
    )
)

_COMPOSITION_TOKENS = (";", "&&", "||", "|", "&", "\n", "\r")
_MAX_RULES = 256


class PermissionMode(str, Enum):
    ASK = "ASK"
    ALLOW_FOR_ME = "ALLOW_FOR_ME"
    FULL_ACCESS = "FULL_ACCESS"

    @classmethod
    def parse(cls, value: str) -> PermissionMode:
        normalized = str(value or "").strip().upper()
        if normalized == "SAFE":  # legacy approval overlay
            return cls.ASK
        if normalized not in PERMISSION_MODES:
            raise ValueError(
                f"permission mode must be one of {', '.join(PERMISSION_MODES)}"
            )
        return cls(normalized)


class Outcome(str, Enum):
    ALLOW = "allow"
    PROMPT = "prompt"
    DENY = "deny"


class Risk(str, Enum):
    READ_ONLY = "read_only"
    MUTATING = "mutating"
    OPAQUE = "opaque"
    CATASTROPHIC = "catastrophic"


@dataclass(frozen=True)
class CommandAnalysis:
    """Static analysis of a proposed shell command (never executed here)."""

    raw: str
    executable: str
    argv: tuple[str, ...]
    cwd: str
    risk: Risk
    compound: bool = False
    operators: tuple[str, ...] = ()
    substitution: bool = False
    redirection: bool = False
    interpreter: str = ""
    reasons: tuple[str, ...] = ()

    @property
    def simple(self) -> bool:
        return not (
            self.compound
            or self.substitution
            or self.redirection
            or self.interpreter
        )

    def display(self) -> str:
        args = " ".join(shlex.quote(part) for part in self.argv[1:])
        return f"{self.executable} {args}".strip()

    def to_dict(self) -> dict[str, object]:
        return {
            "raw": self.raw,
            "executable": self.executable,
            "argv": list(self.argv),
            "cwd": self.cwd,
            "risk": self.risk.value,
            "compound": self.compound,
            "operators": list(self.operators),
            "substitution": self.substitution,
            "redirection": self.redirection,
            "interpreter": self.interpreter,
            "reasons": list(self.reasons),
        }


def _scan_composition(command: str) -> tuple[bool, tuple[str, ...], bool, bool, bool]:
    """Return (compound, operators, substitution, redirection, newline)."""
    operators: list[str] = []
    substitution = False
    redirection = False
    in_single = False
    in_double = False
    index = 0
    length = len(command)
    while index < length:
        char = command[index]
        if char == "'" and not in_double:
            in_single = not in_single
            index += 1
            continue
        if char == '"' and not in_single:
            in_double = not in_double
            index += 1
            continue
        if in_single:
            index += 1
            continue
        if char == "\\":
            index += 2
            continue
        if char == "`":
            substitution = True
        elif char == "$" and index + 1 < length and command[index + 1] == "(":
            substitution = True
        elif char in ("<", ">"):
            redirection = True
        elif char == "&" and index + 1 < length and command[index + 1] == "&":
            operators.append("&&")
            index += 2
            continue
        elif char == "|" and index + 1 < length and command[index + 1] == "|":
            operators.append("||")
            index += 2
            continue
        elif char in (";", "|", "&", "\n", "\r"):
            operators.append(char)
        index += 1
    return bool(operators), tuple(operators), substitution, redirection, (
        "\n" in command or "\r" in command
    )


def _split(command: str) -> tuple[str, ...]:
    try:
        return tuple(shlex.split(command, posix=os.name != "nt"))
    except ValueError:
        return tuple(command.split())


def _basename(token: str) -> str:
    cleaned = token.strip().strip("\"'")
    name = re.split(r"[\\/]", cleaned)[-1].lower()
    for suffix in (".exe", ".cmd", ".bat", ".com"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name


def _git_is_read_only(argv: tuple[str, ...]) -> bool:
    if len(argv) < 2:
        return False
    subcommand = argv[1].lower()
    if subcommand not in _GIT_READ_ONLY_SUBCOMMANDS:
        return False
    for token in argv[2:]:
        if token.lower() in _GIT_FLAGS_DENIED:
            return False
    return True


def _python_is_version_only(argv: tuple[str, ...]) -> bool:
    return len(argv) == 2 and argv[1] in ("--version", "-V")


def _pytest_is_collect_only(argv: tuple[str, ...]) -> bool:
    return "--collect-only" in argv[1:] and not any(
        token.startswith("--rootdir") for token in argv[1:]
    )


def _read_only_argv(executable: str, argv: tuple[str, ...]) -> bool:
    if executable in ("ls", "dir", "pwd", "where", "which", "cat", "type", "head", "tail", "wc", "echo"):
        # `type` on Windows reads files; `echo` writes only to stdout.
        return True
    if executable == "git":
        return _git_is_read_only(argv)
    if executable in ("python", "python3", "py"):
        return _python_is_version_only(argv)
    if executable in ("pytest", "py.test"):
        return _pytest_is_collect_only(argv)
    return False


def analyze_command(command: str, cwd: str | Path | None = None) -> CommandAnalysis:
    """Analyse ``command`` without executing it."""
    raw = str(command or "")
    working_dir = str(cwd or os.getcwd())
    if not raw.strip():
        return CommandAnalysis(
            raw=raw, executable="", argv=(), cwd=working_dir,
            risk=Risk.OPAQUE, reasons=("empty command",),
        )
    if len(raw) > MAX_COMMAND_LENGTH:
        return CommandAnalysis(
            raw=raw[:MAX_COMMAND_LENGTH], executable="", argv=(), cwd=working_dir,
            risk=Risk.OPAQUE, reasons=("command is too long",),
        )
    for pattern in _CATASTROPHIC_PATTERNS:
        if pattern.search(raw):
            return CommandAnalysis(
                raw=raw, executable="", argv=(), cwd=working_dir,
                risk=Risk.CATASTROPHIC,
                reasons=("command matches a hard-denied destructive pattern",),
            )

    compound, operators, substitution, redirection, newline = _scan_composition(raw)
    argv = _split(raw)
    if not argv:
        return CommandAnalysis(
            raw=raw, executable="", argv=(), cwd=working_dir,
            risk=Risk.OPAQUE, reasons=("command could not be parsed",),
        )
    # A leading environment assignment (`FOO=bar cmd`) hides the executable.
    index = 0
    while index < len(argv) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", argv[index]):
        index += 1
    if index >= len(argv):
        return CommandAnalysis(
            raw=raw, executable="", argv=argv, cwd=working_dir,
            risk=Risk.OPAQUE, reasons=("command only sets environment variables",),
        )
    executable = _basename(argv[index])
    simple_context = not (compound or substitution or redirection or newline)
    resolution_only = simple_context and _read_only_argv(executable, argv[index:])
    interpreter = (
        executable
        if executable in INTERPRETERS and not resolution_only
        else ""
    )
    reasons: list[str] = []
    if index > 0:
        # Leading environment assignments can change loader/runtime behaviour.
        reasons.append("environment prefix")
    if compound:
        reasons.append("shell composition (chaining/pipe/background)")
    if substitution:
        reasons.append("command substitution")
    if redirection:
        reasons.append("redirection")
    if newline:
        reasons.append("multi-line command")
    if interpreter:
        reasons.append(f"interpreter invocation ({executable})")

    if not simple_context or interpreter or index > 0:
        risk = Risk.OPAQUE
    elif resolution_only:
        risk = Risk.READ_ONLY
    else:
        risk = Risk.MUTATING
        reasons.append("command may change state")
    return CommandAnalysis(
        raw=raw,
        executable=executable,
        argv=argv[index:],
        cwd=working_dir,
        risk=risk,
        compound=compound,
        operators=operators,
        substitution=substitution,
        redirection=redirection,
        interpreter=interpreter,
        reasons=tuple(reasons),
    )


@dataclass(frozen=True)
class PermissionRule:
    """A user-approved command rule with an explicit scope."""

    rule_id: str
    executable: str
    argv: tuple[str, ...] = ()
    cwd_prefix: str = ""
    scope: str = "persistent"
    created_at: float = field(default_factory=time.time)
    note: str = ""

    @classmethod
    def from_analysis(
        cls, analysis: CommandAnalysis, *, scope: str = "persistent", note: str = ""
    ) -> PermissionRule:
        return cls(
            rule_id=uuid.uuid4().hex[:12],
            executable=analysis.executable,
            argv=tuple(analysis.argv[1:]),
            cwd_prefix=analysis.cwd,
            scope=scope,
            note=note,
        )

    def matches(self, analysis: CommandAnalysis) -> bool:
        if analysis.compound or analysis.substitution or analysis.redirection:
            return False
        if analysis.executable != self.executable:
            return False
        if len(self.argv) != len(analysis.argv) - 1:
            return False
        for pattern, actual in zip(self.argv, analysis.argv[1:]):
            if not fnmatch.fnmatchcase(actual, pattern):
                return False
        if self.cwd_prefix:
            # Scope is the exact directory the rule was approved in; a rule
            # does not silently widen to subdirectories or siblings.
            if os.path.normcase(os.path.abspath(self.cwd_prefix)) != os.path.normcase(
                os.path.abspath(analysis.cwd)
            ):
                return False
        return True

    def to_dict(self) -> dict[str, object]:
        return {
            "rule_id": self.rule_id,
            "executable": self.executable,
            "argv": list(self.argv),
            "cwd_prefix": self.cwd_prefix,
            "scope": self.scope,
            "created_at": self.created_at,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: dict) -> PermissionRule:
        return cls(
            rule_id=str(data["rule_id"]),
            executable=str(data["executable"]),
            argv=tuple(str(item) for item in data.get("argv", [])),
            cwd_prefix=str(data.get("cwd_prefix", "")),
            scope=str(data.get("scope", "persistent")),
            created_at=float(data.get("created_at", time.time())),
            note=str(data.get("note", "")),
        )


def rules_path(custom: str | Path | None = None) -> Path:
    if custom:
        return Path(custom).expanduser()
    env = os.environ.get("AGENT_PERMISSION_RULES", "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".risa" / "ascs" / PERMISSION_RULES_PATH


class RuleStore:
    """Persistent, user-managed command rules (revocable by id)."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = rules_path(path)
        self._rules: list[PermissionRule] = []
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        entries = data.get("rules", []) if isinstance(data, dict) else []
        rules: list[PermissionRule] = []
        for entry in entries:
            if isinstance(entry, dict):
                try:
                    rules.append(PermissionRule.from_dict(entry))
                except (KeyError, TypeError, ValueError):
                    continue
        self._rules = rules[:_MAX_RULES]

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "rules": [rule.to_dict() for rule in self._rules]}
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        try:
            if os.name == "posix":
                temporary.chmod(0o600)
        except OSError:
            pass
        os.replace(temporary, self.path)

    def rules(self) -> tuple[PermissionRule, ...]:
        return tuple(self._rules)

    def add(self, rule: PermissionRule) -> PermissionRule:
        self._rules = [existing for existing in self._rules if existing.rule_id != rule.rule_id]
        self._rules.insert(0, rule)
        del self._rules[_MAX_RULES:]
        self._save()
        return rule

    def revoke(self, rule_id: str) -> bool:
        before = len(self._rules)
        self._rules = [rule for rule in self._rules if rule.rule_id != rule_id]
        if len(self._rules) != before:
            self._save()
            return True
        return False

    def clear(self) -> None:
        self._rules = []
        self._save()

    def match(self, analysis: CommandAnalysis) -> PermissionRule | None:
        for rule in self._rules:
            if rule.matches(analysis):
                return rule
        return None


@dataclass(frozen=True)
class Authorization:
    """The decision for one proposed action."""

    outcome: Outcome
    reason: str
    tool: str
    display: str = ""
    analysis: CommandAnalysis | None = None
    rule: PermissionRule | None = None

    @property
    def allowed(self) -> bool:
        return self.outcome is Outcome.ALLOW

    @property
    def needs_approval(self) -> bool:
        return self.outcome is Outcome.PROMPT


class PermissionManager:
    """Apply a permission mode to tool calls.

    The manager never prompts: it returns ``PROMPT`` and the caller asks the
    operator.  Callers record an approval with :meth:`approve` so the same
    action does not ask again in the session (or persistently).
    """

    def __init__(
        self,
        mode: PermissionMode | str = DEFAULT_PERMISSION_MODE,
        *,
        store: RuleStore | None = None,
        workspace: str | Path | None = None,
    ) -> None:
        self.mode = mode if isinstance(mode, PermissionMode) else PermissionMode.parse(mode)
        self.store = store if store is not None else RuleStore()
        self.workspace = str(workspace or os.getcwd())
        self._session: set[tuple[str, tuple[str, ...], str]] = set()

    @staticmethod
    def _session_key(analysis: CommandAnalysis) -> tuple[str, tuple[str, ...], str]:
        return (analysis.executable, analysis.argv, analysis.cwd)

    def approve(self, analysis: CommandAnalysis, *, persistent: bool = False) -> PermissionRule | None:
        """Record an operator approval for ``analysis``."""
        if persistent:
            return self.store.add(
                PermissionRule.from_analysis(analysis, scope="persistent")
            )
        self._session.add(self._session_key(analysis))
        return None

    def revoke_rule(self, rule_id: str) -> bool:
        return self.store.revoke(rule_id)

    def authorize(self, tool: str, arguments: dict | None = None) -> Authorization:
        arguments = arguments or {}
        if tool in READ_ONLY_TOOLS:
            return Authorization(Outcome.ALLOW, "read-only tool", tool)

        if tool != "run_command":
            display = self._describe_tool(tool, arguments)
            if self.mode is PermissionMode.FULL_ACCESS:
                return Authorization(Outcome.ALLOW, "FULL_ACCESS", tool, display)
            if tool in SENSITIVE_TOOLS:
                return Authorization(
                    Outcome.PROMPT,
                    f"{self.mode.value}: {tool} changes the workspace",
                    tool,
                    display,
                )
            return Authorization(Outcome.ALLOW, "non-sensitive tool", tool, display)

        command = str(arguments.get("command", ""))
        analysis = analyze_command(command, self.workspace)
        if analysis.risk is Risk.CATASTROPHIC:
            return Authorization(
                Outcome.DENY, "; ".join(analysis.reasons), tool,
                analysis.raw, analysis,
            )
        if self.mode is PermissionMode.FULL_ACCESS:
            return Authorization(
                Outcome.ALLOW, "FULL_ACCESS (hard deny list still applies)", tool,
                analysis.display(), analysis,
            )
        if self.mode is PermissionMode.ALLOW_FOR_ME and analysis.risk is Risk.READ_ONLY:
            return Authorization(
                Outcome.ALLOW, "verified read-only command", tool,
                analysis.display(), analysis,
            )
        rule = self.store.match(analysis)
        if rule is not None:
            return Authorization(
                Outcome.ALLOW, f"persistent rule {rule.rule_id}", tool,
                analysis.display(), analysis, rule,
            )
        if self._session_key(analysis) in self._session:
            return Authorization(
                Outcome.ALLOW, "approved earlier in this session", tool,
                analysis.display(), analysis,
            )
        reason = (
            f"{self.mode.value}: command requires approval"
            if self.mode is PermissionMode.ASK
            else f"{self.mode.value}: {', '.join(analysis.reasons) or 'not verified read-only'}"
        )
        return Authorization(
            Outcome.PROMPT, reason, tool, f"run_command: {analysis.display()}", analysis
        )

    @staticmethod
    def _describe_tool(tool: str, arguments: dict) -> str:
        parts = [f"{key}={arguments[key]!r}" for key in sorted(arguments)]
        return f"{tool} {' '.join(parts)}".strip()

    def display_for(self, tool: str, arguments: dict) -> str:
        """The actual action shown in an approval dialog."""
        if tool == "run_command":
            analysis = analyze_command(str(arguments.get("command", "")), self.workspace)
            return f"run_command: {analysis.display() or '(empty command)'}"
        return self._describe_tool(tool, arguments)


__all__ = [
    "Authorization",
    "CommandAnalysis",
    "DEFAULT_PERMISSION_MODE",
    "INTERPRETERS",
    "Outcome",
    "PERMISSION_MODES",
    "PermissionManager",
    "PermissionMode",
    "PermissionRule",
    "READ_ONLY_TOOLS",
    "Risk",
    "RuleStore",
    "SENSITIVE_TOOLS",
    "analyze_command",
    "rules_path",
]
