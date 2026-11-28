# Models & Sidebar Telemetry (Plain-English Guide)

Your left sidebar automatically scans your Mac for all local AI models and organizes them by **what job they do**, with color badges and live stats.

---

## 1. Where Your Models Come From (`Runtime Tags`)

- `[ol]` **Ollama:** Models managed by Ollama (`ollama list`). Fast, easy to switch, and supports custom Modelfiles.
- `[mlx]` **MLX:** Apple Silicon native format. Super fast memory sharing directly on M-series GPUs.
- `[gg]` **GGUF:** Standalone `.gguf` files on disk (including MyHeritic's patched `-surgery.gguf` and Plan A cache outputs).

---

## 2. Color-Coded Function Groups

Models are automatically grouped under colored headers so you immediately know which one to pick:

- **`TL` Cyan — TOOLS & CODING:** Best for agent automation, writing scripts, creating files, and tool calls.
- **`HR` Green — HERETIC / UNCENSORED:** Models already weight-ablated or built to answer directly without preachy refusals.
- **`TH` Purple — REASONING & THINKING:** Deep step-by-step thinkers (`gpt-oss`, `r1`, `qwq`, `thinking`).
- **`VL` Amber — VISION & MULTIMODAL:** Models that understand images/screenshots.
- **`IG` Pink — IMAGE & AUDIO GEN:** Diffusion / speech / embedding models.
- **`CH` Blue — GENERAL CHAT:** Everyday writing, Q&A, brainstorming.

---

## 3. Reading the 2-Line Model Card

Every model entry shows two compact lines of live telemetry:

```text
★ [ol] qwen2.5-coder-her... 4.7G [TL ok]
  P:ABCF ✓ 3x 48t/s 1m12s ✎ Best daily
```

Here is what every icon and number means:
- **`★`** Verified converged (`Plan A/F` weights + `Plan B` control vector ready).
- **`⚡`** Ready via fast `Plan B` steering or cached Heretic weights.
- **`✓` / `✗` / `·`** Past load result: Worked (`✓`), Failed (`✗`), or Untested (`·`).
- **`4.7G`** File size on disk (smaller = faster startup; `3B–14B` is the sweet spot on Mac).
- **`[TL ok]` / `[TL ✗]` / `[TL ?]`** Whether this model succeeded (`ok`), failed (`✗`), or hasn't been tested (`?`) at JSON tool calling.
- **`P:ABCF`** Which permanent/cached Convergence plans already exist on disk for this model (`A`, `B`, `C`, `F`).
- **`3x 48t/s 1m12s`** Loaded 3 times, averaging 48 tokens/second, 1m12s total active generation time.
- **`📌`** Pinned favorite (right-click -> `9`) — stays pinned at the very top of your sidebar!
- **`🏠`** Startup default model (right-click -> `0`). Note: By default MyHeritic strictly prioritizes **Heretic + Tooling** models first.
- **`✎ ...`** Your custom personal note (right-click -> `5` to write a reminder like `"great for python"`).

> **Tip:** Press **`I`** inside the right-click menu on any model to open its **Full Architecture & Telemetry Report** (exact layer count, context window, tokens used, peak speed, and disk paths).
