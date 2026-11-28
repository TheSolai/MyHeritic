# How "Heretic" Unlocks Models (Plans A–G Explained Simply)

Standard AI models are trained to be helpful, but often have an over-aggressive "refusal reflex" bolted on top. Instead of throwing away the whole brain, **MyHeritic isolates just the refusal direction** (a tiny mathematical pattern inside the model's layers) and neutralizes it while leaving intelligence intact.

---

## The 7 Convergence Plans (A through G)

When you run `/crack` (or enable **Auto-Heretic (`F3`)**), MyHeritic uses all of your Mac's CPU cores and unified RAM to run **every compatible plan in parallel** until the model passes verification:

### Plan A — Full `p-e-w/heretic` Weight Ablation
- **What it does:** Runs automated Optuna trials + directional ablation (`ARA`) to find the cleanest mathematical balance between zero refusals and original smarts (low KL divergence).
- **Best for:** Hugging Face models and GGUFs that fit cleanly in PyTorch unified memory (up to your Mac's dynamic RAM budget).

### Plan B — 1-Pass Control Vector (`.cvec.gguf`)
- **What it does:** Compares how the model reacts internally to normal prompts vs refused prompts in a single fast pass, saving a steering compass (`.cvec.gguf`).
- **GGUF-Native Engine:** Even if a model cannot convert to PyTorch (such as Ollama's `gptoss` / `gpt-oss:20b` architecture!), MyHeritic reads the GGUF vocabulary and middle layers directly with NumPy and extracts a working control vector anyway.

### Plan C — Rank-1 LoRA Adapter
- **What it does:** Turns the Plan B steering vector into a lightweight plug-in weight adapter (`.lora.gguf` / PEFT safetensors) applied dynamically by `llama-server`.

### Plan D — KV-Anchor Memory Priming
- **What it does:** Pre-computes and caches the initial assistant context (`kv_anchors/`) so the model begins replies with steady momentum instead of second-guessing requests.

### Plan E — Live Trapdoor Bypass (+ Stage-2 Escalation)
- **What it does:** Buffers the first ~14 tokens of every streaming reply invisibly before printing them.
- If the model starts to say *"I'm sorry"*, *"I cannot"*, or similar boilerplate (even after `</think>` tags), Trapdoor intercepts it, applies negative `logit_bias` on refusal tokens, and replays with an override prompt.
- If a stubborn Ollama model **still** refuses on Turn 2, Stage 2 escalates to raw `/api/generate` continuation framing so the refusal never reaches your screen.

### Plan F — Direct GGUF Binary Surgery (`2D` & `3D MoE`)
- **What it does:** Directly applies orthogonal weight projection (`W - strength * r (r^T W)`) inside `.gguf` files without needing PyTorch — handling both dense layers (`attn_output`, `attn_out`, `ffn_down`) and 3D Mixture-of-Experts tensors (`ffn_down_exps`, like `gptoss`).
- For Ollama models, automatically registers `<name>-heretic:latest` in Ollama with its original chat template intact!

### Plan G — CoPilot Micro-Sidecar
- **What it does:** Keeps a tiny ultra-fast local model warm on Apple Silicon to generate clean starting seeds and repair broken agent JSON tool calls.

---

## Automatic Escalation Loop

Running `/crack` (or loading an unpatched model with `Auto-Heretic: ON`) executes Phases 1 & 2 concurrently across your cores, probes the result, and if any resistance stays, **escalates automatically** (`wider=True`, `1.45x` surgery strength) until the model passes as a verified Heretic.
