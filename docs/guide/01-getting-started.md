# Quick Start: Your First 2 Minutes with MyHeritic

Welcome! **MyHeritic** is your private, local AI workbench for Mac ([github.com/TheSolai/MyHeritic](https://github.com/TheSolai/MyHeritic), built on [p-e-w/heretic](https://github.com/p-e-w/heretic)). Everything runs on your own machine — your files, your chats, and your models stay completely local.

> **Install Anywhere on Mac:** `git clone https://github.com/TheSolai/MyHeritic.git && cd MyHeritic && uv sync && uv run myheritic`
> **Showcase & Video:** [Browse Screenshots & 1080p Demo Reel](https://github.com/TheSolai/MyHeritic#showcase--screenshots)

---

## 1. What Makes MyHeritic Different?

Most AI chat apps hit two annoying walls:
1. **Over-cautious refusals:** Helpful requests (creative writing, security labs, technical troubleshooting, blunt edits) get blocked with *"I'm sorry, I can't assist with that."*
2. **Talk instead of action:** Normal chat AI tells you *how* to do something, instead of actually creating files, downloading links, or checking folders for you.

MyHeritic solves **both** problems automatically:
- **Heretic Convergence (Plans A–G):** Removes unnecessary refusal reflexes using local weight patching, control vectors, LoRA adapters, GGUF binary surgery, and Trapdoor overrides.
- **Built-In Autonomous Agent:** Give it a goal with **`Cmd/Ctrl + Enter`** (or **`Ctrl + G`**) and it builds a live To-Do checklist, calls tools, downloads files, verifies results on disk, and gives you **clickable links** to open what it made.

---

## 2. Understanding the Screen

| Area | What It Does |
|---|---|
| **Left Sidebar** | Lists every local AI model found on your Mac (`Ollama`, `MLX`, `GGUF`), color-coded by what it is best at. |
| **Top Banner** | Shows the active model, running convergence engines, Agent status, and active Profile (`F4` toggles it, auto-animates for 5 seconds). |
| **Main Chat Window** | Displays replies, live Convergence logs, Agent To-Do progress, and clickable `📄` file / `📁` folder links. |
| **Prompt Box (Bottom)** | Type a message here. **`Enter`** = fast normal chat. **`Cmd/Ctrl + Enter`** (or **`Ctrl + G`**) = Agent AI with tools. **`Shift + Enter`** = new line. |
| **Bottom Key Bar** | Quick reminder of `F1` Help/Docs, `F2` Select Text, `F3` Auto-Heretic, `F7` Settings, `F8` Zen Fullscreen, and more. |

---

## 3. Your Default Model Works Out of the Box

On startup, MyHeritic automatically picks a **Heretic + Tooling** model first (for example `qwen2.5-coder-heretic:latest` or `llama-3.2-3b-instruct-heretic:latest`) so both **uncensored answers** and **tool execution** work right away.

### Try These First 3 Things:
1. **Chat normally:** Type a message in the box and press `Enter`.
2. **Use the Agent:** Type `"make a summary of today's tasks and save it to ~/Desktop/tasks.md"` and press `Ctrl+G` (or `Cmd/Ctrl+Enter`). Click the teal `📄` link afterward to open it!
3. **Unlock any stubborn model:** Click any model in the left sidebar and run `/crack` (or right-click it -> **Smart Converge A–G**).
