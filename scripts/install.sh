#!/usr/bin/env bash
# Mastisk installer for macOS: Ollama + uv + Python env + models + day-0 knowledge.
#   ./scripts/install.sh            full install
#   ./scripts/install.sh --no-laya  skip the Laya decision model (avoids PyTorch, ~700 MB)
set -euo pipefail

cd "$(dirname "$0")/.."
WITH_LAYA=1
for arg in "$@"; do [[ "$arg" == "--no-laya" ]] && WITH_LAYA=0; done

say() { printf "\033[1;36m==>\033[0m %s\n" "$*"; }
die() { printf "\033[1;31merror:\033[0m %s\n" "$*" >&2; exit 1; }

[[ "$(uname)" == "Darwin" ]] || say "Not macOS: Mac-specific tools will be disabled."

# Models + PyTorch need roughly 6 GB (Qwen 2B 1.9 GB, Qwen 0.8B 1.0 GB, Laya ~0.8-1.7 GB, PyTorch ~0.5 GB, ONNX ~0.3 GB).
NEED_GB=$(( WITH_LAYA == 1 ? 7 : 4 ))
FREE_GB=$(df -Pk "$HOME" | awk 'NR==2 {print int($4/1048576)}')
say "Free disk space: ${FREE_GB} GB (need about ${NEED_GB} GB)"
if (( FREE_GB < NEED_GB )); then
  printf "\033[1;33mwarning:\033[0m only %s GB free. Free some space, or use --no-laya. Continue anyway? [y/N] " "$FREE_GB"
  read -r reply
  [[ "$reply" =~ ^[Yy]$ ]] || exit 1
fi

if [[ "$(uname)" == "Darwin" ]] && ! command -v brew >/dev/null 2>&1; then
  die "Homebrew is required: https://brew.sh (then re-run this script)"
fi

if ! command -v ollama >/dev/null 2>&1; then
  say "Installing Ollama"
  brew install ollama
fi
if ! curl -s --max-time 2 http://127.0.0.1:11434/api/tags >/dev/null; then
  say "Starting Ollama"
  if command -v brew >/dev/null 2>&1; then brew services start ollama >/dev/null || true; fi
  for _ in $(seq 1 20); do
    curl -s --max-time 1 http://127.0.0.1:11434/api/tags >/dev/null && break
    sleep 1
  done
  curl -s --max-time 2 http://127.0.0.1:11434/api/tags >/dev/null || (nohup ollama serve >/tmp/ollama.log 2>&1 & sleep 3)
fi

if ! command -v uv >/dev/null 2>&1; then
  say "Installing uv"
  if command -v brew >/dev/null 2>&1; then brew install uv; else curl -LsSf https://astral.sh/uv/install.sh | sh; fi
  export PATH="$HOME/.local/bin:$PATH"
fi

say "Creating Python 3.12 environment (.venv)"
uv venv --python 3.12 --quiet .venv
EXTRAS="dev"
[[ $WITH_LAYA == 1 ]] && EXTRAS="decision,dev"
say "Installing Mastisk ($EXTRAS)"
uv pip install --python .venv/bin/python --quiet -e ".[${EXTRAS}]"

say "Setting up models and day-0 knowledge"
.venv/bin/mastisk setup

mkdir -p "$HOME/.local/bin"
LINK="$HOME/.local/bin/mastisk"
OURS="$(pwd)/.venv/bin/mastisk"
EXISTING="$(command -v mastisk 2>/dev/null || true)"
if [[ -n "$EXISTING" && "$EXISTING" != "$LINK" && "$(readlink "$EXISTING" 2>/dev/null)" != "$OURS" ]]; then
  say "A different 'mastisk' command already exists at $EXISTING; not touching it."
  say "Run this one as: $OURS   (or add an alias)"
elif [[ -e "$LINK" && "$(readlink "$LINK" 2>/dev/null)" != "$OURS" ]]; then
  say "$LINK already exists and is not ours; not overwriting. Run: $OURS"
else
  ln -sf "$OURS" "$LINK"
  say "Linked mastisk -> $LINK (make sure ~/.local/bin is on your PATH)"
fi

if [[ "$(uname)" == "Darwin" ]]; then
  .venv/bin/mastisk service install || true
fi

say "Done. Try:  mastisk doctor   then   mastisk"
