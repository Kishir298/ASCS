# ASCS Compatibility

Machine-readable source of truth: [`compatibility.json`](compatibility.json).

## Platforms

| OS | Architectures | Minimum | Status |
| --- | --- | --- | --- |
| Windows | x86_64, arm64 | 10 22H2 | Primary validated target; CI smoke on windows-latest; Win10 needs hardware validation |
| macOS | x86_64, arm64 | 12.0 | Development platform; CI smoke on macos-latest |
| Linux | x86_64, arm64 | glibc 2.28 | Development platform; CI tests on ubuntu-latest |
| Linux ARM64 (Raspberry Pi) | arm64 | glibc 2.28 | Headless **generation-only** path (resource admission, no agent tools, no TUI); experimental, hardware validation separate |

## Runtime

- Python 3.12+, console scripts `ascs` and `risa`.
- pip, pipx and standalone executables.
- Standalone: `requires-core: false`; CORE, RESCS and a Raspberry Pi are not
  required to run ASCS.

## Model providers

`ollama`, `openai`, `anthropic`, `grok`, `google`, `deepseek`, plus
OpenAI-compatible custom endpoints. No provider is hard-coded: non-Ollama
providers are selected only through explicit configuration.

## ASIS integration

Implemented: sessions export a structured handover state
(`AgentLoop.export_handover_state`) for ASIS continuation.

## CORE integration (declared metadata only)

`core_integration` in `compatibility.json` is **optional metadata only**
(`standalone: true`, `requires_core: false`). It records the intended
contract — protocol versions `0.3.0`/`0.4.0`, credential env
`ASCS_CORE_CREDENTIAL`, enable env `ASCS_CORE_ENABLED`, `offline_fallback:
true` — but **no runtime CORE client exists in this release**. ASCS does not
connect to CORE, and device verification, authentication, server validation
and permission enforcement are **not implemented and not enforced**; setting
`ASCS_CORE_ENABLED` has no runtime effect. ASCS runs fully standalone, with
or without CORE availability. Systems documentation elsewhere describes CORE
integration as planned/future work.

## Validation levels

1. Source compilation and tests: verified.
2. Package generation: release workflow.
3. Installer: not tested on physical Windows hardware.
4. Runtime: macOS local tests and CI smoke on Linux/Windows/macOS.
5. Physical hardware validation: **not performed** for Windows 10/ARM64 or
   macOS Intel.
