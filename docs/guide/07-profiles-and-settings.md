# Behavior Profiles & Tuning Settings (`F7`)

You can control both **how the AI talks** (Profiles) and **how MyHeritic runs** (Settings modal via `F7`).

---

## 1. Behavior Profiles (`/profile <name>`)

MyHeritic inherits customizable `config.<profile>.toml` templates from `p-e-w/heretic`:

- **`default`** — Balanced helpful tone with minimal intervention. Great starting choice.
- **`noslop`** — Removes robotic filler, corporate clichés (*"delve"*, *"tapestry"*, *"let's unpack"*), and preachy disclaimers.
- **`nosyco`** — Removes fake praise (*"That's a brilliant question!"*) and keeps responses honest and direct.
- **`terse`** — Forces short, punchy, straight-to-the-point answers without walls of text.
- **`nohumor`** — Serious, strictly technical mode without jokes or corny banter.
- **`emotions` / `classifier` / `piqa`** — Specialized evaluation & personality steering profiles.

Try typing `/profile noslop` or `/profile terse` right in chat — or set it permanently inside **`F7` Settings**!

---

## 2. Inside the Settings Modal (`F7`)

Press **`F7`** (or type `/settings`) anytime:
1. **Convergence Plans (`A`–`G`) Checkboxes:** Click or press `Enter` on any plan to turn it **ON** or **OFF** globally (`Plan A`, `Plan B`, `Plan C`, `Plan D`, `Plan E`, `Plan F`, `Plan G`). Keeping **all 7 ON** is recommended for maximum unlock success.
2. **Default Profile & Agent Mode:** Pick which profile loads at startup and whether Agent Mode defaults to `auto`, `on`, or `off`.
3. **Temperature & Top-P:** Lower temperature (`0.2`–`0.4`) = stricter, more accurate coding and tool calls. Higher (`0.7`–`0.9`) = more creative writing.
4. **Max Tokens, Context & LoRA Scale:** Tune how long replies can be (`max_tokens`), how much chat history the model remembers (`context_length`), and how strongly `Plan C` LoRA steers (`lora_scale`).
5. **Reset Defaults:** One click restores factory settings cleanly.
