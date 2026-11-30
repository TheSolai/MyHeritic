# Installing MyHeritic from this archive

## What you have

This is the MyHeritic source, the installer, and the guide. It is everything
except the environment, which is about 1.6 GB of PyTorch and would have made
this download unusable. `install.sh` builds it.

The source is public anyway — it is AGPL-3.0 on
[GitHub](https://github.com/TheSolAI/MyHeritic) and it stays there. This
archive buys you the archive, the install, and an email address when it
breaks.

## Install

```bash
tar xzf MyHeritic-1.0.0-macos-arm64.tar.gz
cd MyHeritic-1.0.0-macos-arm64
./install.sh
```

That builds the environment (the slow part), checks that it runs, and puts a
launcher in two places:

- `~/Desktop/MyHeritic.command` — double-click it
- `~/.local/bin/myheritic` — run `myheritic` from a terminal

If `myheritic` is not found, add it to your path:

```bash
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.zshrc
```

## What it needs

- macOS on Apple Silicon (M1–M4 Max), or Linux/WSL
- Python 3.10 or newer
- `uv` — the installer fetches it if you do not have it, or uses `pip`

## What it does not need

Nothing is downloaded except the Python packages themselves. **No models are
pulled.** MyHeritic finds the models you already have — your Ollama store,
your MLX models, your GGUF files, your Hugging Face cache.

If it finds no models:

```bash
ollama pull qwen2.5-coder:7b
```

`ollama`, `llama.cpp` and `vllm-mlx` are detected automatically. `ollama` is
where most models live.

## First run

```bash
myheritic health   # which backends are available
myheritic list     # the models it can find
myheritic          # the terminal
```

Inside the terminal, press `F1` for the built-in nine-chapter guide.

## If something goes wrong

```bash
cd MyHeritic-1.0.0-macos-arm64
uv sync --no-dev          # rebuild the environment
.venv/bin/myheritic health
```

Chapter 9 of the guide is the troubleshooting chapter. If it does not help,
email the address you bought from.

## Licence

MyHeritic is AGPL-3.0-or-later — see `LICENSE`.

It is a fork of [p-e-w/heretic](https://github.com/p-e-w/heretic) by Philipp
Emanuel Weidmann, used under AGPL-3.0-or-later. The upstream engine is
vendored and run unmodified; MyHeritic adds the agent, the convergence
pipeline and the interface around it.

The GGUF converters under `src/myheritic/llamacpp/` are from
[llama.cpp](https://github.com/ggml-org/llama.cpp) and are MIT licensed —
see `src/myheritic/llamacpp/LICENSE`.
