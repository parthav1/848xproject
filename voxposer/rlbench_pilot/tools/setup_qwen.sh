#!/usr/bin/env bash
# Install environments only; no allocation, model download, or inference.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
export PIP_CACHE_DIR="$project_root/.cache/pip"
# Large CUDA wheels also use tempfile space, independently of pip's cache.
export TMPDIR="$project_root/.cache/tmp"
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"
mode="${1:-client}"
case "$mode" in
  client)
    "${CLIENT_PYTHON:-python3}" -m venv .venv-client
    .venv-client/bin/python -m pip install -r requirements-client.txt
    ;;
  server)
    llm_python="${LLM_PYTHON:-python3.11}"
    if [[ -z "${LLM_PYTHON:-}" && -x "$project_root/.envs/qwen-python/bin/python" ]]; then
      llm_python="$project_root/.envs/qwen-python/bin/python"
    fi
    if ! command -v "$llm_python" >/dev/null 2>&1; then
      echo "Python interpreter not found: $llm_python" >&2
      echo 'Create a project-local Python 3.11 environment first:' >&2
      echo '  conda create -p "$PWD/.envs/qwen-python" python=3.11 -y' >&2
      echo 'Then run: bash tools/setup_qwen.sh server' >&2
      echo 'If conda is not on PATH, use the full path to your Conda executable.' >&2
      exit 1
    fi
    "$llm_python" -m venv .venv-llm
    .venv-llm/bin/python -m pip install -r requirements-server.txt
    ;;
  *) echo 'Usage: bash tools/setup_qwen.sh [client|server]' >&2; exit 2 ;;
esac
# The simulator setup applies the remaining two patches to this checkout.
voxposer_revision=e3a4c9e57b6ecb45f91e19c80510091c8cbbcbce
if [[ ! -d VoxPoser ]]; then
  git clone https://github.com/huangwl18/VoxPoser.git VoxPoser
  git -C VoxPoser checkout --detach "$voxposer_revision"
fi
if [[ "$(git -C VoxPoser rev-parse HEAD)" != "$voxposer_revision" ]]; then
  echo "Expected VoxPoser revision $voxposer_revision in $project_root/VoxPoser" >&2
  exit 1
fi
if git -C VoxPoser apply --reverse --check ../patches/local-chat.patch 2>/dev/null; then
  echo 'Local chat hook already applied.'
elif git -C VoxPoser apply --check ../patches/local-chat.patch; then
  git -C VoxPoser apply ../patches/local-chat.patch
else
  echo 'VoxPoser differs from the expected revision; inspect patches/local-chat.patch.' >&2
  exit 1
fi
