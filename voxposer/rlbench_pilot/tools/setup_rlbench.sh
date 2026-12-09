#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
source tools/simulator_env.sh
export PIP_CACHE_DIR="$project_root/.cache/pip"
mkdir -p external .cache/downloads
archive=.cache/downloads/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04.tar.xz
if [[ ! -f "$COPPELIASIM_ROOT/libcoppeliaSim.so" ]]; then
  if [[ ! -f "$archive" ]]; then
    curl -fL --retry 3 -o "$archive.part" \
      https://downloads.coppeliarobotics.com/V4_1_0/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04.tar.xz
    mv "$archive.part" "$archive"
  fi
  echo '512de3a7347387fcc1b12fa675195a912265753f7901808382865bbf51a2a7f8  .cache/downloads/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04.tar.xz' | sha256sum -c -
  mkdir -p "$COPPELIASIM_ROOT"
  tar -xf "$archive" -C "$COPPELIASIM_ROOT" --strip-components=1
fi
if [[ ! -d external/PyRep/.git ]]; then
  git clone https://github.com/stepjam/PyRep.git external/PyRep
  git -C external/PyRep checkout 8f420be8064b1970aae18a9cfbc978dfb15747ef
fi
test -f external/PyRep/setup.py
if [[ ! -d RLBench ]]; then
  git clone https://github.com/stepjam/RLBench.git RLBench
  git -C RLBench checkout 02720bba4c73fe02eb75df946b8791b806028a9d
fi
test -f RLBench/setup.py
.venv-client/bin/python -m pip install -r requirements-sim.txt
.venv-client/bin/python -m pip install --no-build-isolation --no-deps ./external/PyRep
.venv-client/bin/python -m pip install --no-build-isolation --no-deps -e ./RLBench
if git -C VoxPoser apply --reverse --check ../patches/rlbench-headless.patch 2>/dev/null; then
  echo 'Headless environment hook already applied.'
else
  git -C VoxPoser apply --check ../patches/rlbench-headless.patch
  git -C VoxPoser apply ../patches/rlbench-headless.patch
fi
.venv-client/bin/python -m pip check
if ! git -C VoxPoser apply --reverse --check ../patches/rlbench-rotation-api.patch 2>/dev/null; then
  git -C VoxPoser apply --check ../patches/rlbench-rotation-api.patch
  git -C VoxPoser apply ../patches/rlbench-rotation-api.patch
fi
