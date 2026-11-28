# Slash Commands Cheat Sheet

Type any command starting with `/` directly into the prompt box and press **`Enter`**.

---

## Convergence & Model Unlocking

| Command | Plain-English Effect |
|---|---|
| `/crack [model]` | Runs **all 6+ crack modes in parallel** using all your Mac cores, verifies Heretic compliance, and auto-escalates until it passes. |
| `/converge-all [model]` | Alias for `/crack` — runs Plans A–G concurrently. |
| `/ablate [model] [profile]` | Runs Plan A (`p-e-w/heretic` weight ablation, default fast trials). |
| `/patch [model] [profile]` | Deeper Plan A optimization (`15` Optuna trials). |
| `/plan-b [model] [profile]` | Builds a `.cvec.gguf` contrastive vector (uses PyTorch or GGUF-native automatically). |
| `/plan-c [model]` | Synthesizes a Rank-1 LoRA adapter from the model's vector. |
| `/plan-d [model]` | Primes persistent KV-Anchor memory state. |
| `/plan-e [model]` | Checks/activates Trapdoor live refusal suppression. |
| `/plan-f [model]` | Direct GGUF Binary Surgery (`/surgery` alias). |
| `/plan-g [model]` | Starts/verifies the CoPilot micro-sidecar. |
| `/engines` | Prints live state of all 5 convergence engines + Plans A–G toggles. |

---

## Chat, Agent & Workspace

| Command | Plain-English Effect |
|---|---|
| `/docs [topic]` | Opens this interactive Layman Help & Docs browser (`F1`). |
| `/help` | Shows quick command summary + clickable link into Interactive Docs. |
| `/model <uri>` | Loads any `ollama://`, `mlx://`, `gguf://`, or `hf://` model in the current tab. |
| `ollama run <name>` | Same as loading an Ollama model right inside MyHeritic. |
| `/agent <goal>` | Runs the autonomous tool-using Agent on your goal. |
| `/todo [continue\|clear\|hide]` | Shows, resumes, clears, or hides the Agent To-Do checklist. |
| `/settings` | Opens global Settings (`F7`). |
| `/profile <name>` | Switches active Heretic behavior profile (run `/profiles` to list). |
| `/skills` / `/skill <name>` | Lists or pins an OpenClaw `SKILL.md` playbook. |
| `/set <param> <value>` | Changes `temperature`, `top_p`, `max_tokens`, or `ctx` on the fly. |
| `/params` | Displays active temperature, context size, Auto-Heretic, and profile. |
| `/backends` | Checks whether Ollama, MLX, `llama-server`, and `heretic` are ready. |
| `/zen` / `/fullscreen` | Toggles distraction-free Zen mode (`F8`). |
| `/sidebar` / `/maximize` | Toggles left model list (`F9`) or zooms Mac window (`F10`). |
| `/export [md\|json\|txt]` | Exports current chat + agent steps cleanly. |
| `/export ollama <name>` | Registers your patched/surgery GGUF right into Ollama. |
| `/export gguf [path] [q8_0\|f16]` | Exports weights + `.cvec.gguf` as portable GGUF. |
| `/cache [clean\|purge]` | Inspects cache size, cleans temp folders (`clean`), or wipes cache (`purge`). |
| `/sessions [save\|clear]` | Saves open workspace tabs or clears saved session state. |
| `/clear` / `/copy` / `/copy-all` | Clears current chat or copies replies cleanly to your clipboard. |
