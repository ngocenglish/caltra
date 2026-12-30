<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/caltra-logo-dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/caltra-logo-light.png" />
    <img alt="Caltra Logo" src="assets/brand/caltra-logo-light.png" width="240" />
  </picture>
</p>

<h1 align="center">Caltra</h1>

<p align="center">
  <strong>Cross-Platform AI Agent Harness &amp; Desktop Studio</strong><br />
  Model-agnostic 4-Role Engineering Pipeline, Isolated Git Worktrees, MCP, LSP, Evals &amp; Production Observability
</p>

<p align="center">
  <a href="https://github.com/ngocenglish/caltra/actions/workflows/ci.yml"><img src="https://github.com/ngocenglish/caltra/actions/workflows/ci.yml/badge.svg" alt="CI Test Suite" /></a>
  <a href="https://github.com/ngocenglish/caltra/releases/latest"><img src="https://img.shields.io/github/v/release/ngocenglish/caltra" alt="Latest Release" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-black.svg" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-black.svg" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/Platforms-Windows%20%7C%20macOS%20%7C%20Linux-black.svg" alt="Platforms" />
</p>

---

## Overview

**Caltra** is a standalone AI coding agent harness and desktop studio (Windows, macOS, Linux) built on modern harness engineering principles from Anthropic (*Effective Harnesses for Long-Running Agents*, *Harness Design*, *Scaling Managed Agents*, *Building Effective Agents*), OpenAI Codex, and DeepSeek Harness.

It combines an interactive **Electron + FastAPI Studio UI**, a scriptable **CLI (`caltra`)**, and a headless **Agent Client Protocol (`caltra acp`)** server so you can build, verify, benchmark, and audit software across **Anthropic Claude**, **Google Gemini**, **OpenAI / custom self-hosted vLLM & Qwen endpoints**, and **Ollama**.

---

## Key Capabilities

- **4-Role Shift-Change Pipeline & Sprint Contract Negotiation:** `Planner` -> `Initializer` -> `Generator <-> Adversarial Evaluator` loop backed by `.harness/spec.md`, `.harness/feature_list.json`, `.harness/progress.md`, and 5-dimensional hard-floor QA rubrics.
- **Native SSE Streaming & Prompt Caching:** Real-time token/thinking streaming across Anthropic (`cache_control` breakpoints), OpenAI-compatible APIs (`cached_tokens`), and Gemini, with 10% cached token cost accounting.
- **SQLite Multi-Thread Chat Store, FTS5 Search & `/rewind`:** Searchable chat threads in `.harness/chat.db` with per-turn byte-exact file + conversation rollback.
- **Repo Map & Hybrid Codebase Search (`repo_map`, `semantic_search`):** Incremental SQLite AST dependency graph ranked with PageRank, blended with FTS5 BM25 and TF-IDF similarity.
- **Multi-Language LSP & Code Intelligence (`lsp_query`, `run_diagnostics`, `find_symbol`):** JSON-RPC 2.0 stdio client for Python (`pyright-langserver`/`pylsp`), TypeScript/JS, Rust, Go, and C/C++, with AST/regex fallback.
- **Isolated Git Worktree Subagents:** Single (`delegate_subagent`) and parallel (`delegate_parallel_subagents`, up to 4 concurrent workers) isolated worktree execution with serialized auto-merge.
- **Local & Remote MCP (`MCPStdioClient` + `MCPHttpClient`):** Connect stdio MCP subprocesses or remote Streamable HTTP/SSE servers (`Mcp-Session-Id` + Bearer token env).
- **Automatic Provider Failover & Hard Budget Cap:** Circuit-breaker fallback chain across providers plus hard `max_session_cost_usd` and `max_session_total_tokens` cutoffs.
- **Layered Sandboxing:** Credential scrubbing (`*_API_KEY`, `*_SECRET`, `*_TOKEN`, `CALTRA_SECRET_KEY`), optional Docker isolation (`--network=none`), and native OS sandboxes without Docker (**macOS Seatbelt**, **Linux `bwrap`**, **Windows Job Objects**).
- **Production Studio UI Features:**
  - Drag-and-drop & clipboard paste multimodal inputs (Images + PDFs + source files)
  - Hunk-level Git Diff accept (`stage`) / discard actions directly in the Diff inspector
  - Persistent WebSocket interactive terminal (POSIX PTY resize/`^C` + Windows PowerShell)
  - Cross-thread Auto-Memory (`.harness/MEMORY.md`) & background recurring `BackgroundScheduler`
  - OS Keychain (`electron.safeStorage`) / Windows DPAPI secret encryption (`secrets.json`)
  - Built-in desktop auto-updater (`electron-updater`) & OTLP/HTTP trace exporter (TTFT, TPS, Cache Hit %)
- **Eval Harness (`caltra eval`):** Automated benchmark runner measuring `pass@1`, latency, token usage, USD cost, and A/B regression diffs (`--compare`).

---

## Architecture

```text
User Goal + HARNESS.md / CLAUDE.md + Auto-Memory (.harness/MEMORY.md)
   │
   ▼
[1. PLANNER] ──► .harness/spec.md & .harness/feature_list.json (complexity + deps)
   │
   ▼
[2. INITIALIZER] ──► Scaffold project, verify test runner, Git root checkpoint
   │
   ▼
┌───────────────────── SHIFT-CHANGE SPRINT LOOP (Seq / Worktrees) ─────────────────────┐
│  1. Bidirectional Sprint Contract Negotiation  ──► .harness/sprint_contract.json     │
│  2. GENERATOR (Fresh Context + Repo Map + LSP + MCP + Lifecycle Hooks + Compaction)  │
│  3. ADVERSARIAL EVALUATOR / MULTI-JUDGE PANEL (Read-Only FS + Playwright + 5D Rubric) │
│     └──► PASS -> Atomic Git Checkpoint Commit | FAIL -> Fresh Fix Shift              │
└──────────────────────────────────────────────────────────────────────────────────────┘
   │
   ▼
Session & Observability Plane: .harness/logs/*.jsonl + telemetry.json + OTLP Exporter
```

### Module Layout

| Module | Responsibility |
| :--- | :--- |
| `src/harness/orchestrator.py` | 4-role pipeline orchestration, ComplexityRouter, Parallel Git Worktrees |
| `src/harness/core/loop.py` | Deterministic `AgentLoop`, compaction, thrashing guard, budget caps, TTFT/TPS |
| `src/harness/core/approvals.py` | Human-in-the-loop tool permission presets (`auto`, `ask_dangerous`, `ask_all`) |
| `src/harness/core/hooks.py` | Deterministic `PreToolUse` (exit 2 block), `PostToolUse`, `OnStop` shell hooks |
| `src/harness/core/scheduler.py` | Persistent recurring `BackgroundScheduler` & FastAPI lifespan ticker |
| `src/harness/llm/` | Providers for Anthropic, Gemini, OpenAI-compatible, Ollama, Mock & `FallbackLLMProvider` |
| `src/harness/memory/repo_index.py` | SQLite AST symbol graph, PageRank Repo Map & FTS5/TF-IDF hybrid search |
| `src/harness/memory/chat_db.py` | Multi-thread SQLite chat history, FTS5 search & per-turn workspace `/rewind` |
| `src/harness/memory/auto_memory.py` | Cross-thread preference/convention persistence & `.harness/MEMORY.md` sync |
| `src/harness/memory/git_ops.py` | Git checkpoints, worktrees, unified diff parser & single-hunk stage/discard |
| `src/harness/tools/shell.py` | Credential-scrubbed shell, Docker sandbox & native OS sandbox (Seatbelt/`bwrap`/Job Object) |
| `src/harness/tools/lsp_client.py` | Multi-language JSON-RPC 2.0 stdio LSP client (`definition`, `hover`, `references`) |
| `src/harness/tools/subagent.py` | `delegate_subagent` (`explorer`/`verifier`/`worker`) & `delegate_parallel_subagents` |
| `src/harness/mcp/client.py` | Local stdio (`MCPStdioClient`) & remote Streamable HTTP/SSE (`MCPHttpClient`) |
| `src/harness/evals/runner.py` | Isolated benchmark runner (`caltra eval`) & baseline comparison |
| `src/harness/session/events.py` & `otlp.py` | Durable JSONL replay logs, cost ledger, cache metrics & OTLP trace exporter |
| `src/harness/acp/server.py` | Headless Agent Client Protocol (ACP) JSON-RPC 2.0 stdio server (`caltra acp`) |
| `src/harness/web/` & `apps/desktop/` | FastAPI Studio backend, WebSocket terminal, encrypted `secrets.json` & Electron wrapper |

---

## Installation & Quick Start

### 1. Desktop App (Recommended)

Download the pre-built installer for your platform from [GitHub Releases](https://github.com/ngocenglish/caltra/releases/latest):

- **Windows:** `Caltra-<version>-Setup-win-x64.exe` (NSIS Installer) or `Caltra-<version>-Portable-win-x64.exe`
- **macOS:** `Caltra-<version>-mac-arm64.dmg`
- **Linux:** `Caltra-<version>-linux-x86_64.AppImage` or `Caltra-<version>-linux-amd64.deb`

### 2. CLI & Python Package

Requires **Python 3.11+** and **Git**.

```bash
git clone https://github.com/ngocenglish/caltra.git
cd caltra
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install -e ".[dev]"
```

Launch the Web UI Studio or run commands directly with `caltra` *(note: `harness` is kept as a backwards-compatible alias)*:

```bash
# Launch Studio UI at http://127.0.0.1:3080
caltra web

# Run the full autonomous 4-Role Pipeline
caltra run "Build a FastAPI task manager API with SQLite and pytest tests" -w ./my_project

# Step-by-step control
caltra plan "Build a URL shortener service" -w ./limiter
caltra bootstrap -w ./limiter
caltra step -w ./limiter --judges 3
caltra evaluate -w ./limiter --feature F-001
caltra status -w ./limiter
caltra telemetry -w ./limiter

# Run coding benchmark suite & compare against a baseline report
caltra eval --provider openai --model gpt-4.1-mini
caltra eval --provider anthropic --model claude-sonnet-4-6 --compare .harness/evals/baseline.json

# Start headless IDE / ACP JSON-RPC server or manage schedules
caltra acp -w ./my_project
caltra schedule add --name "Nightly Tests" --workspace-id default --prompt "Run pytest" --interval 1440
```

---

## Provider & Self-Hosted Endpoint Setup

Configure keys via the Desktop **Settings** modal (stored encrypted via Electron `safeStorage` / Windows DPAPI) or via environment variables / `.env`:

```bash
# Anthropic Claude
export ANTHROPIC_API_KEY="sk-ant-..."

# Google Gemini
export GEMINI_API_KEY="AIza..."

# OpenAI or any Self-Hosted OpenAI-Compatible Server (vLLM, Qwen, LiteLLM, OpenRouter)
export OPENAI_BASE_URL="https://qwen.example.vn/v1"
export OPENAI_API_KEY="your-api-key"

# Local Ollama
export OLLAMA_BASE_URL="http://localhost:11434/v1"
```

---

## Configuration (`harness.toml`)

Drop a `harness.toml` in your project root for per-role routing, failovers, budget limits, hooks, remote MCP servers, and OTLP observability:

```toml
[harness]
negotiate_sprint_contracts = true
enable_complexity_routing = true
parallel_worktree_workers = 2
evaluator_voting_judges = 3
enable_web_tools = true

[loop]
context_strategy = "hybrid_compaction"
max_session_cost_usd = 2.50
max_session_total_tokens = 200000

[sandbox]
use_os_sandbox = true
os_sandbox_block_network = true

[roles.generator]
provider = "anthropic"
model = "claude-sonnet-4-6"
fast_model = "claude-haiku-4-5"

[[roles.generator.fallbacks]]
provider = "openai"
model = "gpt-4.1-mini"

[telemetry]
otlp_endpoint = "http://localhost:4318/v1/traces"
service_name = "caltra-studio"

[[hooks]]
event = "PreToolUse"
matcher = "write_file|edit_file"
command = "ruff check ."

[[mcp_servers]]
name = "github"
transport = "http"
url = "https://api.githubcopilot.com/mcp/"
bearer_token_env = "GITHUB_TOKEN"
enabled = true
```

---

## Development & Packaging

```bash
# Run the full test suite
pytest -v

# Build the standalone Python backend binary (PyInstaller)
python scripts/generate_icons.py
python scripts/build_backend.py

# Package desktop installers (Node.js 22+)
cd apps/desktop
npm install
npm run dist:win   # or dist:mac / dist:linux
```

---

## License

- Released under the [MIT License](LICENSE).
- Third-party open-source attributions and license notices are documented in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
