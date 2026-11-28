# Troubleshooting & Frequently Asked Questions

Stuck on something? Almost every hiccup has a quick 1-step fix right here.

---

## 1. "Why did a model still refuse my prompt?"
- Check that **Auto-Heretic (`F3`)** is `ON`, or run **`/crack`** to launch all 6+ modes concurrently with auto-verification and escalation (`1.45x` wider surgery).
- Open **`F7` Settings** and make sure **Plan E (Trapdoor)** and **Plan F (GGUF Surgery)** are turned **ON**.
- For Ollama models, make sure you switched to the generated `...-heretic:latest` variant (MyHeritic now hot-swaps automatically when convergence finishes).

## 2. "Why can't `llama-server` load an Ollama model like `gpt-oss:20b`?"
- Some newer architectures (such as `gptoss` 3D Mixture-of-Experts) are supported natively inside Ollama, while standalone `llama-server` reports `unknown model architecture`.
- MyHeritic handles this automatically via **GGUF-Native CVec Extraction + Engine 4 3D-MoE Binary Surgery** and imports the unlocked weights straight back into Ollama as `<name>-heretic:latest`.

## 3. "My default model didn't support Agent tools well!"
- MyHeritic now strictly picks a **Heretic + Tool-Capable** model on launch (like `qwen2.5-coder-heretic:latest` or `llama-3.2-3b-instruct-heretic:latest`).
- If you manually choose a model that struggles with tools, MyHeritic lets it try once, detects syntax errors (after CoPilot repair), and automatically routes the tool call to your best working Heretic tool model.

## 4. "I can't highlight text with my mouse to copy it!"
- Press **`F2`** (`Select Text`). That temporarily pauses clickable UI mouse tracking so you can highlight any lines in Terminal and press `Cmd+C`. Press **`F2`** again afterward to restore right-click menus and clickable file links!
- Even faster: press **`Ctrl + Y`** to copy the entire last AI reply in one keystroke.

## 5. "Ollama says connection refused or a model is missing"
- Make sure the Ollama app or `ollama serve` is running on your Mac.
- Run **`/backends`** in chat to verify Ollama, `llama-server`, MLX, and `heretic` health, then press **`Ctrl + R`** to refresh the sidebar list.

## 6. "How do I reset everything or open the Docs folder directly?"
- Run `/cache clean` to reclaim temporary disk space safely.
- Click **"Open Docs Folder"** in the action bar below to inspect or edit these guides right in Finder!
