# ASCS Installation

A.S.C.S. installs as `ascs` (terminal application) and the legacy `risa`
alias. It is standalone: CORE, RESCS and a Raspberry Pi are not required.
Python 3.12+.

## pip / pipx

```bash
python -m pip install .
python -m pip install ".[tui]"     # windows-curses on Windows
pipx install .                     # globally available command
```

## Windows

- Primary validated platform.
- Windows 10 22H2 and Windows 11 (x64; ARM64 where wheels exist).
- PowerShell 5.1 is supported; WSL and Bash are not required.
- `windows-curses` is installed automatically on Windows for the TUI.

## macOS

- Intel and Apple Silicon.
- If `ascs` is not on `PATH`, add the pipx bin directory (`~/.local/bin`) or
  your Python `bin` directory to `~/.zshrc`.

## Linux

- x86_64 and ARM64 where wheels exist; development/CI platform.
- `~/.local/bin` must be on `PATH` for pipx/pip user installs.
- **Raspberry Pi (Linux ARM64):** the installed command takes a protected
  **headless, generation-only** path — text/code generation with resource
  admission, **no agent tools and no TUI** (experimental; see
  `docs/ASCS-Pi-Update-2026-11-06.md`). It requires Python 3.12+ (the Pi OS
  system interpreter may be older).

## Commands

The package installs two console entry points: `ascs` (primary) and the
legacy `risa` alias (same CLI and flags).

```bash
ascs --help
ascs setup        # private per-user state; offline, preserves existing values
ascs doctor       # read-only diagnostics
ascs              # interactive terminal interface
ascs --check      # Ollama connectivity/model check
risa --doctor     # legacy alias, same diagnostics
```

`ascs setup` never downloads a model and never contacts the network. State is
stored in the per-user config directory (`ascs doctor` prints the workspace
paths it uses).

## Models

ASCS runs against **Ollama locally** by default and also supports **OpenAI,
Anthropic, Grok, Google and DeepSeek** (plus OpenAI-compatible custom
endpoints) through explicit configuration — it is not Ollama-only. Providers
are never hard-coded; user-supplied API keys are read from the environment
and are not written into logs.

## CORE integration (declared metadata only)

CORE is optional and **not implemented at runtime**. `compatibility.json`
declares an optional `core_integration` block (protocol versions
`0.3.0`/`0.4.0`, credential env `ASCS_CORE_CREDENTIAL`, enable env
`ASCS_CORE_ENABLED`, offline fallback), but this release ships **no CORE
client**: ASCS does not connect to CORE, and no device verification,
authentication or CORE permission enforcement runs or is enforced — setting
`ASCS_CORE_ENABLED` has no effect. ASCS is standalone (`requires-core:
false`) and fully usable with or without CORE.

## Updating and uninstalling

Reinstall the package to update; configuration and state are preserved.
Uninstall with `pip uninstall coding-agent` or `pipx uninstall coding-agent`.
User data is not deleted automatically.

## Standalone executables

Release builds provide `ascs.exe` and POSIX `ascs` binaries. They include the
standard-library runtime; no Python installation is required.
