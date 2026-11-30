# Vendored: llama.cpp's GGUF converters

These are llama.cpp's `convert_hf_to_gguf.py` and `convert_lora_to_gguf.py`,
together with the `conversion/` package and `gguf-py/` that they import.

They are vendored so that a plain `uv sync` is enough: MyHeritic can turn a
model into GGUF without the buyer having a llama.cpp checkout somewhere on
their disk, and without setting an environment variable.

They are MIT licensed — see `LICENSE` in this directory. Copyright (c) 2023-2026
The ggml authors.

They are found in this order:

1. `MYHERITIC_LLAMA_CPP` — a directory holding a newer llama.cpp
2. this directory
3. the directory of `llama-server` on the PATH
4. the usual places a checkout ends up: `~/Projects/llama.cpp`, `~/llama.cpp`,
   `/opt/homebrew/opt/llama.cpp`, `/usr/local/opt/llama.cpp`
