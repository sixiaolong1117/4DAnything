#!/usr/bin/env bash
# Build PyTorch3D against the C++20 headers required by the Mac PyTorch runtime.
set -euo pipefail
cd "$(dirname "$0")/.."

a4d_revision=33824be3cbc87a7dd1db0f6a9a9de9ac81b2d0ba
a4d_python="${A4D_PYTHON:-.venv-mps/bin/python}"
a4d_build=$(mktemp -d "${TMPDIR:-/tmp}/a4d-pytorch3d.XXXXXX")
trap 'rm -rf "$a4d_build"' EXIT
if [ "$#" -gt 0 ]; then
  git -C "$1" archive "$a4d_revision" | tar -x -C "$a4d_build"
else
  git -C "$a4d_build" init -q
  git -C "$a4d_build" fetch -q --depth=1 https://github.com/facebookresearch/pytorch3d.git "$a4d_revision"
  git -C "$a4d_build" checkout -q --detach FETCH_HEAD
fi

"$a4d_python" - "$a4d_build/setup.py" <<'PY'
from pathlib import Path
import sys

setup = Path(sys.argv[1])
source = setup.read_text()
old = 'extra_compile_args = {"cxx": ["-std=c++17"]}'
if old not in source:
    raise SystemExit("Unexpected PyTorch3D build configuration")
setup.write_text(source.replace(old, 'extra_compile_args = {"cxx": ["-std=c++20"]}'))
PY

export PATH="$(dirname "$a4d_python"):$PATH"
MAX_JOBS="${MAX_JOBS:-3}" FORCE_CUDA=0 uv pip install --python "$a4d_python" --no-build-isolation "$a4d_build"
