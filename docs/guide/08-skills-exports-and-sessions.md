# OpenClaw Skills, Exporting Models & Saving Sessions

Everything you create or customize in MyHeritic can be reused, exported, or kept across restarts.

---

## 1. OpenClaw Playbooks (`/skills`)

Skills are plain Markdown cheat sheets (`SKILL.md`) stored in `MyHeritic/skills/` or `~/.openclaw/skills/`. They teach the Agent domain workflows (like `mac-admin`, `workspace-helper`, or `heretic-ops`).

- `/skills` — Lists every loaded skill and where it lives on disk.
- `/skill <name>` — Pins a skill directly into your current tab's Agent instructions.
- On automatic tool runs, matching skills are attached automatically whenever your task keywords match!

---

## 2. Exporting Converged Models

Once MyHeritic patches or adapts a model, you can use it anywhere — even outside MyHeritic:

- **Into Ollama:** Run `/export ollama my-model:latest` to register a patched model into your system's `ollama list` so terminal scripts or other apps can call it too! *(Note: `/crack` already registers `<name>-heretic:latest` automatically after GGUF Surgery on Ollama models!)*
- **As Portable GGUF:** Run `/export gguf ~/Desktop/my-heretic.gguf q8_0` to save a standalone quantized GGUF + `.cvec.gguf` bundle.

---

## 3. Sessions, Chat Exports & Disk Cache

- **Auto-Saved Tabs:** When you exit cleanly, MyHeritic remembers your open tabs, loaded models, and recent chat in `~/.cache/myheritic/sessions.json` and restores them next launch (run `/sessions save` anytime).
- **Export Conversations:** Press **`Ctrl + E`** (or `/export md ~/Desktop/notes.md`) to export both chat messages and full Agent tool logs.
- **Keep Your Drive Clean:**
  - `/cache` — Shows exact GB used across `ablated`, `cvectors`, and temporary `dequant` folders.
  - `/cache clean` — Safely deletes **only** large temporary PyTorch dequantization intermediates while keeping all final Heretic GGUFs, CVecs, and LoRAs!
  - `/cache purge` — Full reset of cached convergence artifacts (Ollama models themselves stay untouched).
