#!/usr/bin/env bash
# MyHeritic - build the release archive.
#
#     ./scripts/make-release.sh [version]
#
# What it makes: a .tar.gz with the source, the vendored GGUF converters, the
# installer and the guide. What it cannot include: the virtualenv, which is
# 1.6 GB of PyTorch and does not fit in a download - install.sh builds it.
#
# The archive is what a buyer downloads, so it has to stand on its own: no
# git, no build directory, no virtualenv, no checkpoints.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VERSION="${1:-$(awk '/^version *=/{gsub(/"/,"",$3); print $3; exit}' "$ROOT/pyproject.toml")}"
VERSION="${VERSION:-1.0.0}"
ARCH="$(uname -m)"
NAME="MyHeritic-${VERSION}-macos-${ARCH}"
OUT="$ROOT/dist/$NAME"
ARCHIVE="$ROOT/dist/$NAME.tar.gz"

say()  { printf '\033[1;36m::\033[0m %s\n' "$1"; }
die()  { printf '\033[1;31mxx\033[0m %s\n' "$1" >&2; exit 1; }

cd "$ROOT"

say "staging $NAME"
rm -rf "$OUT"
mkdir -p "$OUT"

# The source, without the things that are not the source.
for item in pyproject.toml uv.lock LICENSE README.md install.sh src skills docs tests scripts site .gitattributes; do
  [ -e "$ROOT/$item" ] || continue
  cp -R "$ROOT/$item" "$OUT/"
done

# The ablation profiles live at the root and are part of the product.
cp "$ROOT"/config.*.toml "$OUT/" 2>/dev/null || true

# Nothing from the virtualenv, the build directory or the checkpoints.
rm -rf "$OUT/.venv" "$OUT/dist" "$OUT/checkpoints" "$OUT/.pytest_cache" "$OUT/.ruff_cache"
find "$OUT" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true
find "$OUT" -name '*.pyc' -delete 2>/dev/null || true
find "$OUT" -name '.DS_Store' -delete 2>/dev/null || true

# The showcase movie and its looping GIF are on GitHub; they are 9 MB of
# marketing video and do not belong in a download.
rm -f "$OUT/docs/showcase/myheritic-showcase.gif" "$OUT/docs/showcase/myheritic-showcase.mp4"

# Readable, and executable where it should be.
find "$OUT" -type f -exec chmod 644 {} +
chmod +x "$OUT/install.sh"
for s in "$OUT"/scripts/*.sh; do
  [ -e "$s" ] && chmod +x "$s"
done

# INSTALL.md is the archive instructions, renamed.
cp "$ROOT/scripts/INSTALL-FROM-ARCHIVE.md" "$OUT/INSTALL.md"

say "packing"
rm -f "$ARCHIVE"
tar -czf "$ARCHIVE" -C "$ROOT/dist" "$NAME"

say "done"
ls -lh "$ARCHIVE"
echo
echo "  archive: $ARCHIVE"
echo "  version: $VERSION"
echo "  files:  $(tar -tzf "$ARCHIVE" | wc -l | tr -d ' ')"
