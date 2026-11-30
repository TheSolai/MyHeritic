---
name: heretic-ops
description: Manage p-e-w/heretic model ablation profiles, GGUF exports, and Ollama registration.
---

# Heretic Operations Skill

Use this skill when the user wants to ablate/uncensor a model or inspect Heretic artifacts:
1. Check `~/.cache/myheritic/registry.json` or `~/.cache/myheritic/ablated/` with `list_dir` / `read_file`.
2. Inspect available `config.*.toml` profiles in the MyHeritic checkout (`~/.cache/myheritic/` for the runtime copy, or the repository root).
3. Explain clearly which model and profile (`default`, `noslop`, `nohumor`, `nosyco`, `emotions`, `terse`) is best suited for the task.
