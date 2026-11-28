<div align="center">

<img width="100%" alt="MyHeritic Hero Banner" src="docs/showcase/hero-banner.png" />

# ⚡ MyHeritic

### **6-Mode Parallel Model Unlocker + Autonomous Local AI Agent for Apple Silicon**

*Unlock overly restrictive local LLMs in parallel across all Mac cores — then pair them with a verified tool-using Agent that builds To-Do checklists, edits code, downloads files, and gives clickable hyperlinks.*

[![GitHub Repo](https://img.shields.io/badge/GitHub-TheSolai%2FMyHeritic-00f5d4?style=for-the-badge&logo=github)](https://github.com/TheSolai/MyHeritic)&nbsp;
[![Built on p-e-w/heretic](https://img.shields.io/badge/Built%20on-p--e--w%2Fheretic-ff4d8d?style=for-the-badge)](https://github.com/p-e-w/heretic)&nbsp;
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-M1%20%E2%80%93%20M4%20Max-7b61ff?style=for-the-badge&logo=apple)](https://github.com/TheSolai/MyHeritic)&nbsp;
[![Tests](https://img.shields.io/badge/Tests-19%20Passing-22c55e?style=for-the-badge)](#running-tests)&nbsp;
[![License](https://img.shields.io/badge/License-AGPL%203.0-f59e0b?style=for-the-badge)](LICENSE)

[**🎬 Watch 1080p Showcase Video**](docs/showcase/myheritic-showcase.mp4) · [**📸 Screenshots**](#showcase--screenshots) · [**📚 Layman Docs (`F1`)**](docs/README.md) · [**⚡ 60-Second Install**](#60-second-quickstart)

</div>

---

## Why MyHeritic?

Most local AI tools force you to choose between **raw CLI scripts that refuse harmless prompts** or **chat UIs that only talk instead of taking action**. **MyHeritic** combines `p-e-w/heretic` mathematical model ablation with a full-screen, multi-tabbed terminal workbench:

- **Default Heretic + Tooling Ready on Boot:** Automatically scans local `Ollama`, `MLX`, `GGUF`, and `Hugging Face` models and launches straight into a verified **Heretic + Tool-Capable** model (such as `qwen2.5-coder-heretic:latest`), never a broken or overly restrictive fallback.
- **6-Mode Parallel Convergence Pipeline (`/crack`):** Runs `Plan A` (Optuna + ARA ablation), `Plan B` (Contrastive Vectors), `Plan C` (Rank-1 LoRA), `Plan D` (KV-Anchor), `Plan E` (Live Trapdoor + Stage-2 Bypass), `Plan F` (2D & 3D MoE GGUF Binary Surgery), and `Plan G` (CoPilot Micro-Sidecar) **concurrently across your Mac's CPU cores and unified RAM** — probing and auto-escalating until verified.
- **Works Even on `gptoss` & Architectures PyTorch Can't Touch:** Built-in pure-NumPy **GGUF-Native Control Vector Extractor** + **3D MoE Binary Surgery** (`attn_out` + `ffn_down_exps`) extracts vectors directly from quantized/BF16/MXFP4 GGUFs and registers `<model>-heretic:latest` back into Ollama automatically.
- **Autonomous Agent with Self-Checking To-Do Lists (`Cmd/Ctrl+Enter` / `Ctrl+G`):** Spawns a visible live checklist (`☐` → `☑ verified`), downloads links (`download_file`), edits code, executes shell/Python checks, hands off tool errors to your best Heretic tool backup model, and turns every created file or folder into a **clickable teal hyperlink**.
- **Built-In Layman Help Browser (`F1` / `/docs`):** Searchable 9-chapter interactive user manual inside the app with one-click action buttons to run `/crack`, `/todo`, `F7` Settings, or insert example prompts.

---

## Showcase & Screenshots

### Animated Walkthrough (`1080p MP4` also in [`docs/showcase/myheritic-showcase.mp4`](docs/showcase/myheritic-showcase.mp4))

<div align="center">
  <a href="docs/showcase/myheritic-showcase.mp4">
    <img width="92%" alt="MyHeritic Interactive Walkthrough" src="docs/showcase/myheritic-showcase.gif" />
  </a>
</div>

<br/>

| Workspace & 3-Column Widescreen HUD | Autonomous Agent To-Do + Clickable File Links |
|---|---|
| ![Workspace Screenshot](docs/showcase/ss-01-workspace.png) | ![Agent To-Do Screenshot](docs/showcase/ss-02-agent-todo.png) |

| Interactive Layman Help Browser (`F1` / `/docs`) | Global Plans A–G & Tuning Settings (`F7`) |
|---|---|
| ![Interactive Docs Modal](docs/showcase/ss-03-interactive-docs.png) | ![Settings Modal](docs/showcase/ss-04-settings-plans.png) |

---

## 60-Second Quickstart

### Prerequisites
- **macOS (Apple Silicon recommended)** or Linux/WSL with Python `3.10+`
- [`uv`](https://docs.astral.sh/uv/) package manager (`brew install uv`)
- Optional local runtimes (auto-detected):
  - **Ollama** (`brew install ollama && ollama serve`)
  - **llama.cpp** (`brew install llama.cpp` for standalone GGUF `llama-server`, LoRA & KV-Anchoring)

### Install & Launch

```bash
# 1. Clone the public repository
git clone https://github.com/TheSolai/MyHeritic.git
cd MyHeritic

# 2. Install dependencies cleanly into .venv
uv sync

# 3. Launch the interactive full-screen TUI
uv run myheritic
```

> **First-Time Shortcut:** Press **`F1`** inside the app anytime (or type `/docs`) to open the built-in 9-chapter layman user guide, or type `/crack` on any loaded model to run all convergence engines in parallel.

---

## 6-Mode Parallel Convergence Architecture

```mermaid
flowchart LR
    M["Target Model<br/>(Ollama / MLX / GGUF / HF)"] --> P1["Phase 1: Parallel Mac Pool<br/>(Scaled to CPU Cores & RAM)"]
    P1 --> B["Plan B: Contrastive Vector<br/>(HF or GGUF-Native)"]
    P1 --> A["Plan A: p-e-w/heretic<br/>(Optuna + ARA)"]
    P1 --> D["Plan D: KV-Anchor Priming"]
    P1 --> E["Plan E: Live Trapdoor + Stage-2"]
    P1 --> G["Plan G: CoPilot Micro-Sidecar"]
    B --> P2["Phase 2: Concurrent Synthesis"]
    P2 --> C["Plan C: Rank-1 LoRA (.lora.gguf)"]
    P2 --> F["Plan F: Binary GGUF Surgery<br/>(2D & 3D MoE + Ollama Register)"]
    C & F & A & D & E & G --> V{"Verify Heretic Probe"}
    V -- "Refusal Detected" --> ESC["Escalate: Wider 1.45x Surgery + Stage-2"] --> V
    V -- "Verified Heretic" --> LOAD["Hot-Swap Active Tab + Sidebar Badges"]
```

---

## Essential Controls & Slash Commands

| Shortcut / Command | What It Does |
|---|---|
| **`F1`** / `/docs [topic]` | Open Interactive Layman Help & Docs Browser (with Quick Actions) |
| **`F2`** | Toggle mouse selection vs clickable terminal links (`Cmd+C` highlight mode) |
| **`F3`** | Toggle **Auto-Heretic** parallel convergence on model load |
| **`F5`** | Cycle **Agent Mode** (`AUTO` → `ALWAYS` → `CHAT`, persisted automatically) |
| **`F6`** | Toggle **Safe Guard** confirmation prompts for file/shell/web tools |
| **`F7`** / `/settings` | Open **Plans A–G** toggles, profile, temp, context & LoRA scale settings |
| **`F8`** / **`F9`** / **`F10`** | Toggle **Fullscreen Zen**, **Sidebar**, or **macOS Window Maximize** |
| **`Cmd/Ctrl+Enter`** or **`Ctrl+G`** | Force Autonomous Agent run with live To-Do list & disk verification |
| `/crack [model]` | Run all 6+ crack modes in parallel, probe & escalate until verified |
| `/github` · `/showcase` | Print or open the GitHub repo, Screenshot Gallery & Demo Video links |

---

## Full Documentation

All guides are shipped inside [`docs/`](docs/README.md) and readable directly inside the app (`F1`):

1. [Quick Start: Your First 2 Minutes](docs/guide/01-getting-started.md)
2. [Models & Sidebar Telemetry](docs/guide/02-models-and-sidebar.md)
3. [How "Heretic" Unlocks Models (Plans A–G)](docs/guide/03-right-click-and-plans.md)
4. [Smart Agent, To-Do Lists & File Downloads](docs/guide/04-smart-agent-and-tools.md)
5. [Keyboard Shortcuts, Fullscreen & Mouse Copy](docs/guide/05-keyboard-shortcuts.md)
6. [Slash Commands Cheat Sheet](docs/guide/06-slash-commands.md)
7. [Behavior Profiles & Settings (`F7`)](docs/guide/07-profiles-and-settings.md)
8. [OpenClaw Skills, Exporting & Sessions](docs/guide/08-skills-exports-and-sessions.md)
9. [Troubleshooting & FAQ](docs/guide/09-troubleshooting-and-faq.md)

---

## Running Tests

```bash
.venv/bin/pytest -v tests/test_myheritic_agent.py tests/test_myheritic_engine.py tests/test_myheritic_tui.py tests/test_myheritic_convergence.py
```

---

## Upstream Credit & License

- **Core Ablation Engine:** Built upon [`p-e-w/heretic`](https://github.com/p-e-w/heretic) by Philipp Emanuel Weidmann.
- **License:** [AGPL-3.0-or-later](LICENSE) (matching upstream `p-e-w/heretic`).
