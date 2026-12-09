#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/simulator_env.sh"
test -f "$COPPELIASIM_ROOT/libcoppeliaSim.so"
# Red Hat's wrapper can ask the X server to acquire the display atomically.
# Debian's -a implementation retries on collisions and lacks the -d option.
display_mode=-a
if [[ "$(xvfb-run --help)" == *"--auto-display"* ]]; then
    display_mode=-d
fi
exec xvfb-run "$display_mode" -s '-screen 0 1280x1024x24 +extension GLX' "$@"
