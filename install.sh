#!/usr/bin/env bash
# MyHeritic - install.
#
# One command, from a fresh download to a running MyHeritic:
#
#     ./install.sh
#
# It checks what it needs, builds the environment, and installs a launcher on
# the Desktop and in ~/.local/bin.
#
# The slow part is the environment: MyHeritic's dependencies include PyTorch,
# which is about 1.6 GB of wheels. That is why it is not in the download.
#
# No models are pulled. MyHeritic finds the models you already have.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
VENV="$ROOT/.venv"

say()  { printf '\033[1;36m::\033[0m %s\n' "$1"; }
warn() { printf '\033[1;33m!!\033[0m %s\n' "$1"; }
die()  { printf '\033[1;31mxx\033[0m %s\n' "$1" >&2; exit 1; }

say "MyHeritic - installing into $ROOT"

# ── what it needs ──────────────────────────────────────────────────────────
case "$(uname -s)" in
  Darwin)
    if [ "$(uname -m)" != "arm64" ]; then
      warn "this is an Intel Mac. MyHeritic runs, but the model work will be slow."
    fi
    ;;
  Linux)
    warn "this is Linux. MyHeritic is tested on macOS; it should work, but tell me if it does not."
    ;;
  *)
    die "MyHeritic needs macOS or Linux. This is $(uname -s)."
    ;;
esac

command -v python3 >/dev/null 2>&1 || die "python3 is missing. Install Python 3.10 or newer."
python3 - <<'PY' || die "python3 is too old. MyHeritic needs Python 3.10 or newer."
import sys
raise SystemExit(0 if sys.version_info >= (3, 10) else 1)
PY

# uv is the fast way to build the environment. Without it, pip works too, just
# more slowly.
UV=""
if command -v uv >/dev/null 2>&1; then
  UV="uv"
elif command -v brew >/dev/null 2>&1; then
  say "installing uv with Homebrew"
  brew install uv >/dev/null 2>&1 || true
  command -v uv >/dev/null 2>&1 && UV="uv"
fi
if [ -z "$UV" ] && command -v curl >/dev/null 2>&1; then
  say "installing uv from https://docs.astral.sh/uv/"
  curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1 || true
  export PATH="$HOME/.local/bin:$PATH"
  command -v uv >/dev/null 2>&1 && UV="uv"
fi
if [ -z "$UV" ]; then
  warn "uv is missing - using python3 -m venv and pip instead. It works, but it is slower."
fi

# The backends are optional at install time and required at run time, so say
# so now rather than at 2am.
command -v ollama >/dev/null 2>&1 || warn "ollama is not on the PATH - MyHeritic will not see the models in your Ollama store."
command -v llama-server >/dev/null 2>&1 || warn "llama-server is not on the PATH - GGUF models will not be served locally."

# ── the environment ────────────────────────────────────────────────────────
if [ -x "$VENV/bin/python" ]; then
  say "the environment is already there"
elif [ -n "$UV" ]; then
  say "building the environment - about 1.6 GB of PyTorch, this takes a while"
  "$UV" sync --no-dev
else
  say "building the environment - about 1.6 GB of PyTorch, this takes a while"
  python3 -m venv "$VENV"
  "$VENV/bin/python" -m pip install --quiet --upgrade pip
  "$VENV/bin/python" -m pip install --quiet -e "$ROOT"
fi

[ -x "$VENV/bin/myheritic" ] || die "the environment was built but myheritic is not in it."

# ── does it run ────────────────────────────────────────────────────────────
say "checking that it runs"
if ! "$VENV/bin/myheritic" health >/tmp/myheritic-health.$$ 2>&1; then
  warn "the health check did not run cleanly - it still installed, but read the note below"
  cat /tmp/myheritic-health.$$
  warn "if that looks like a missing backend, install ollama and try again"
fi
rm -f /tmp/myheritic-health.$$

# ── the launcher ───────────────────────────────────────────────────────────
say "installing the launcher"
mkdir -p "$HOME/.local/bin" "$HOME/Desktop" 2>/dev/null || true

cat > "$HOME/.local/bin/myheritic" <<EOF
#!/usr/bin/env bash
# MyHeritic launcher - installed by install.sh
exec "$VENV/bin/myheritic" "\$@"
EOF
chmod +x "$HOME/.local/bin/myheritic" 2>/dev/null || true

cat > "$HOME/Desktop/MyHeritic.command" <<EOF
#!/usr/bin/env bash
# MyHeritic - installed by install.sh
cd "$ROOT" || exit 1
exec "$VENV/bin/myheritic" "\$@"
EOF
chmod +x "$HOME/Desktop/MyHeritic.command" 2>/dev/null || true

say "done."
echo
echo "  launcher:  ~/Desktop/MyHeritic.command"
echo "  command:   myheritic"
echo "  manual:    cd \"$ROOT\" && .venv/bin/myheritic"
echo
echo "  myheritic health   - which backends are available"
echo "  myheritic list     - the models it can find"
echo
echo "  If it finds no models, pull one first:"
echo "  ollama pull qwen2.5-coder:7b"
