#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
  cat <<'USAGE'
Usage:
  run_rlbench_generic.sh --mode control_record --task <task_name>
  run_rlbench_generic.sh --mode control_record --config /path/to/config.json

Options:
  --mode <mode>               control | control_record (default: control_record)
  --conda-env <name>          Conda env name (default: rlbench)
  --task <task_name>          Sets ROBOSTREAM_BASE_TASK
  --config <path>             Load env from a config.json snapshot (uses its "env" field)
  --use-config-run-dir        Reuse RUN_ID/RUN_DIR from config (default: generate new run)
  --run-id <id>               Override RUN_ID
  --run-id-prefix <prefix>    Prefix for auto RUN_ID (default: ROBOSTREAM_BASE_TASK)
  --run-dir <dir>             Override RUN_DIR
  --vlm-backend <backend>     remote|qwen|gemma|openai (overrides config)
  --vlm-model <name-or-path>  Remote model name or local model path
  --model-path <path>         Local model path alias for --vlm-model
  --set KEY=VALUE             Extra env overrides (repeatable)
  --dry-run                   Print resolved env and exit
  --check                     Run offline environment preflight, then exit (no rollout/API call)
  -h, --help                  Show this help

Notes:
  - --task acts like --set ROBOSTREAM_BASE_TASK=...
  - By default, RUN_ID/RUN_DIR are regenerated even if config.json has them.
USAGE
}

MODE="control_record"
CONDA_ENV="rlbench"
CONFIG=""
TASK=""
RUN_ID=""
RUN_ID_PREFIX=""
RUN_DIR=""
VLM_BACKEND=""
VLM_MODEL=""
MODEL_PATH=""
USE_CONFIG_RUN_DIR=0
DRY_RUN=0
CHECK_ONLY=0
RLBENCH_LAUNCHER="$SCRIPT_DIR/simulation/rlbench/run_rlbench.sh"
EXTRA_ENV=()
RUN_ID_CLI=0
RUN_DIR_CLI=0
VLM_LOG_DIR_CLI=0
RUN_ID_CLI_VALUE=""
RUN_DIR_CLI_VALUE=""
ROBOSTREAM_ROOT_CLI=0
ROBOSTREAM_PACKAGE_ROOT_CLI=0
RLBENCH_ROOT_CLI=0

detect_default_project_root() {
  local candidate
  for candidate in \
    "$SCRIPT_DIR/RoboStream" \
    "${ROBOSTREAM_ROOT:-}"; do
    if [[ -n "$candidate" && -d "$candidate" ]]; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  printf '%s\n' "$SCRIPT_DIR/RoboStream"
}

print_env_preview() {
  env | sort | python3 -c '
import re
import sys

allowed = re.compile(r"^(ROBOSTREAM_|RUN_ID=|RUN_DIR=|DISPLAY=|OPENAI_|CONDA_ENV=)")
sensitive = ("KEY", "TOKEN", "SECRET", "PASSWORD", "AUTH")
for line in sys.stdin:
    line = line.rstrip("\n")
    if not allowed.match(line):
        continue
    key, sep, value = line.partition("=")
    if sep and any(marker in key.upper() for marker in sensitive):
        value = "<redacted>" if value else ""
        line = f"{key}={value}"
    print(line)
'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="$2"
      shift 2
      ;;
    --conda-env)
      CONDA_ENV="$2"
      shift 2
      ;;
    --config)
      CONFIG="$2"
      shift 2
      ;;
    --task)
      TASK="$2"
      shift 2
      ;;
    --run-id)
      RUN_ID="$2"
      RUN_ID_CLI_VALUE="$2"
      RUN_ID_CLI=1
      shift 2
      ;;
    --run-id-prefix)
      RUN_ID_PREFIX="$2"
      shift 2
      ;;
    --run-dir)
      RUN_DIR="$2"
      RUN_DIR_CLI_VALUE="$2"
      RUN_DIR_CLI=1
      shift 2
      ;;
    --vlm-backend)
      VLM_BACKEND="$2"
      shift 2
      ;;
    --vlm-model)
      VLM_MODEL="$2"
      shift 2
      ;;
    --model-path)
      MODEL_PATH="$2"
      shift 2
      ;;
    --use-config-run-dir)
      USE_CONFIG_RUN_DIR=1
      shift
      ;;
    --set)
      EXTRA_ENV+=("$2")
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --check)
      CHECK_ONLY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[Error] Unknown arg: $1" >&2
      usage
      exit 1
      ;;
  esac
done

case "$MODE" in
  control|control_record) ;;
  *)
    echo "[Error] Public RLBench launcher only supports control or control_record modes." >&2
    exit 1
    ;;
esac

if [[ -n "$CONFIG" ]]; then
  if [[ ! -f "$CONFIG" ]]; then
    echo "[Error] Config not found: $CONFIG" >&2
    exit 1
  fi
  # shellcheck disable=SC1090
  source <(python3 - "$CONFIG" <<'PY'
import json
import re
import shlex
import sys

path = sys.argv[1]
with open(path, "r", encoding="utf-8") as f:
    data = json.load(f)
env = data.get("env", {}) if isinstance(data, dict) else {}
sensitive_markers = ("KEY", "TOKEN", "SECRET", "PASSWORD", "AUTH")
allowed_exact = {
    "CUDA_VISIBLE_DEVICES",
    "DISPLAY",
    "GPT4O_TIMEOUT",
    "OPENAI_MODEL",
    "QT_QPA_PLATFORM",
    "RECORD_FPS",
    "RLBENCH_ROOT",
    "RUN_DIR",
    "RUN_ID",
}

for key, value in env.items():
    if not isinstance(key, str):
        continue
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
        continue
    if not key.startswith(("ROBOSTREAM_", "SIMPLERENV_")) and key not in allowed_exact:
        continue
    if any(marker in key.upper() for marker in sensitive_markers):
        continue
    if value is None:
        continue
    if isinstance(value, bool):
        value = "1" if value else "0"
    elif isinstance(value, (int, float)):
        value = str(value)
    elif isinstance(value, str):
        if value.startswith("<") and value.endswith(">"):
            continue
    else:
        continue
    print(f"export {key}={shlex.quote(str(value))}")
PY
)
fi

if [[ $RUN_ID_CLI -eq 1 ]]; then
  RUN_ID="$RUN_ID_CLI_VALUE"
fi
if [[ $RUN_DIR_CLI -eq 1 ]]; then
  RUN_DIR="$RUN_DIR_CLI_VALUE"
fi

if [[ $USE_CONFIG_RUN_DIR -eq 0 ]]; then
  if [[ $RUN_ID_CLI -eq 0 ]]; then
    RUN_ID=""
  fi
  if [[ $RUN_DIR_CLI -eq 0 ]]; then
    RUN_DIR=""
  fi
fi

for kv in "${EXTRA_ENV[@]}"; do
  if [[ "$kv" != *=* ]]; then
    echo "[Error] --set expects KEY=VALUE, got: $kv" >&2
    exit 1
  fi
  key="${kv%%=*}"
  val="${kv#*=}"
  export "$key=$val"
  case "$key" in
    RUN_ID)
      RUN_ID="$val"
      RUN_ID_CLI=1
      ;;
    RUN_DIR)
      RUN_DIR="$val"
      RUN_DIR_CLI=1
      ;;
    ROBOSTREAM_BASE_TASK)
      ROBOSTREAM_BASE_TASK="$val"
      ;;
    ROBOSTREAM_ROOT)
      ROBOSTREAM_ROOT="$val"
      ROBOSTREAM_ROOT_CLI=1
      ;;
    RLBENCH_ROOT)
      RLBENCH_ROOT="$val"
      RLBENCH_ROOT_CLI=1
      ;;
    ROBOSTREAM_VLM_LOG_DIR)
      ROBOSTREAM_VLM_LOG_DIR="$val"
      VLM_LOG_DIR_CLI=1
      ;;
    ROBOSTREAM_PACKAGE_ROOT)
      ROBOSTREAM_PACKAGE_ROOT="$val"
      ROBOSTREAM_PACKAGE_ROOT_CLI=1
      ;;
    CONDA_ENV)
      CONDA_ENV="$val"
      ;;
  esac
done

apply_vlm_overrides() {
  local backend_lc model_value
  backend_lc="${VLM_BACKEND:-${ROBOSTREAM_VLM_BACKEND:-}}"
  backend_lc="${backend_lc,,}"
  model_value="${MODEL_PATH:-${VLM_MODEL}}"

  if [[ -n "${VLM_BACKEND}" ]]; then
    export ROBOSTREAM_VLM_BACKEND="${VLM_BACKEND}"
    case "${backend_lc}" in
      remote|openai|api|qwen-api|qwen_api|yunwu)
        export ROBOSTREAM_VLM_API=1
        unset ROBOSTREAM_QWEN_MODEL_PATH
        unset ROBOSTREAM_GEMMA_MODEL_PATH
        unset ROBOSTREAM_VLM_MODEL_PATH
        ;;
      qwen|qwen-vl|qwen3|qwen3-vl|gemma)
        export ROBOSTREAM_VLM_API=0
        unset ROBOSTREAM_VLM_API_MODEL
        unset ROBOSTREAM_VLM_MODEL
        ;;
    esac
  fi

  if [[ -n "${model_value}" ]]; then
    case "${backend_lc}" in
      remote|openai|api|qwen-api|qwen_api|yunwu)
        export ROBOSTREAM_VLM_API_MODEL="${model_value}"
        export OPENAI_MODEL="${model_value}"
        ;;
      qwen|qwen-vl|qwen3|qwen3-vl)
        export ROBOSTREAM_QWEN_MODEL_PATH="${model_value}"
        export ROBOSTREAM_VLM_MODEL_PATH="${model_value}"
        ;;
      gemma)
        export ROBOSTREAM_GEMMA_MODEL_PATH="${model_value}"
        export ROBOSTREAM_VLM_MODEL_PATH="${model_value}"
        ;;
      *)
        if [[ -n "${MODEL_PATH}" ]]; then
          export ROBOSTREAM_VLM_MODEL_PATH="${MODEL_PATH}"
        elif [[ -n "${VLM_MODEL}" ]]; then
          export ROBOSTREAM_VLM_API_MODEL="${VLM_MODEL}"
          export ROBOSTREAM_VLM_MODEL="${VLM_MODEL}"
        fi
        ;;
    esac
  fi
}

apply_vlm_overrides

is_truthy() {
  case "${1,,}" in
    1|true|yes|on) return 0 ;;
    *) return 1 ;;
  esac
}

is_semantic_mode_bypass() {
  case "${1,,}" in
    1|true|yes|on|down|force) return 0 ;;
    *) return 1 ;;
  esac
}

assert_release_integrity() {
  local key value
  local forbidden_values=(
    ROBOSTREAM_REPLAY_PLAN_FILE
    ROBOSTREAM_FORCED_NEXT_STEPS_FILE
    ROBOSTREAM_FORCED_NEXT_STEPS_MODE
    ROBOSTREAM_TEXT_STEP_FILE
  )
  local forbidden_flags=(
    ROBOSTREAM_EXPERT_GT_ONLY
    ROBOSTREAM_AUTO_FORCED_STEPS_FROM_PLAN
    ROBOSTREAM_FIXED_SEQUENCE
    ROBOSTREAM_FORCE_GT_STEPS
    ROBOSTREAM_TEXT_STEPWISE
    ROBOSTREAM_DISABLE_VLM
    ROBOSTREAM_DISABLE_VQA
    ROBOSTREAM_BRIDGE_FORCE_PLAN
    ROBOSTREAM_UNSTACK_RULE
    ROBOSTREAM_FORCE_ATTACH_ON_PICK_FAIL
    ROBOSTREAM_FORCE_ATTACH_HARD
    ROBOSTREAM_INCLUDE_FIXED_STEP
    ROBOSTREAM_INCLUDE_LAYER_PRIORITY
    ROBOSTREAM_RESTRICT_VLM_OPTIONS
    ROBOSTREAM_VLM_ALLOW_REPAIR
    ROBOSTREAM_PRE_STEP_HOME
    ROBOSTREAM_POST_STEP_HOME
    ROBOSTREAM_SUCCESS_HOME_ON_REWARD
    ROBOSTREAM_SUCCESS_HOME_FORCE_SNAP
    ROBOSTREAM_RESET_TO_HOME
    ROBOSTREAM_CONTEXT_GUARD
    ROBOSTREAM_PLAN_ONLY
    ROBOSTREAM_PLAN_FALLBACK
    ROBOSTREAM_TARGET_ALLOW_FALLBACK
  )
  local forbidden_semantic_modes=(
    ROBOSTREAM_COVER_BOX_QUAT_MODE
  )

  for key in "${forbidden_values[@]}"; do
    value="${!key-}"
    if [[ -n "$value" ]]; then
      echo "[Error] Release launcher forbids $key because it bypasses model planning." >&2
      return 1
    fi
  done
  for key in "${forbidden_flags[@]}"; do
    value="${!key-}"
    if is_truthy "$value"; then
      echo "[Error] Release launcher forbids $key=$value because it compromises run integrity." >&2
      return 1
    fi
  done
  for key in "${forbidden_semantic_modes[@]}"; do
    value="${!key-}"
    if is_semantic_mode_bypass "$value"; then
      echo "[Error] Release launcher forbids $key=$value because it overrides task semantics." >&2
      return 1
    fi
  done
  if ! is_truthy "${ROBOSTREAM_PLAN_LOOP:-}"; then
    echo "[Error] Release launcher requires ROBOSTREAM_PLAN_LOOP=1." >&2
    return 1
  fi
  case "${ROBOSTREAM_CONTROL_MODE:-auto}" in
    auto|plan|vlm|vlm_plan) ;;
    *)
      echo "[Error] Release launcher forbids ROBOSTREAM_CONTROL_MODE=${ROBOSTREAM_CONTROL_MODE}." >&2
      return 1
      ;;
  esac
}

export ROBOSTREAM_RELEASE_MODE=1
# RLBench scene masks and object/target poses are benchmark-provided inputs.
# Planner-answer and controller-shortcut injection remains prohibited above.
if [[ $ROBOSTREAM_ROOT_CLI -eq 1 || $ROBOSTREAM_PACKAGE_ROOT_CLI -eq 1 || $RLBENCH_ROOT_CLI -eq 1 ]]; then
  echo "[Error] Release launcher does not allow runtime or RLBench code-root overrides." >&2
  exit 1
fi
assert_release_integrity

if [[ -n "$TASK" ]]; then
  export ROBOSTREAM_BASE_TASK="$TASK"
fi

DEFAULT_PROJECT_ROOT="$(detect_default_project_root)"
if [[ $ROBOSTREAM_ROOT_CLI -eq 0 ]]; then
  export ROBOSTREAM_ROOT="$DEFAULT_PROJECT_ROOT"
fi
if [[ $ROBOSTREAM_PACKAGE_ROOT_CLI -eq 0 ]]; then
  export ROBOSTREAM_PACKAGE_ROOT="${ROBOSTREAM_ROOT}/robostream"
fi
if [[ $RLBENCH_ROOT_CLI -eq 0 ]]; then
  export RLBENCH_ROOT="${SCRIPT_DIR}/simulation/rlbench"
fi

if [[ -z "${ROBOSTREAM_BASE_TASK:-}" ]]; then
  echo "[Error] RoboStream task is empty. Use --task or --set ROBOSTREAM_BASE_TASK=..." >&2
  exit 1
fi

if [[ -z "${RUN_ID:-}" ]]; then
  prefix="${RUN_ID_PREFIX:-${ROBOSTREAM_BASE_TASK}}"
  RUN_ID="${prefix}_$(date +%Y%m%d_%H%M%S)"
fi

if [[ -z "${RUN_DIR:-}" ]]; then
  RUN_DIR="${ROBOSTREAM_ROOT}/output/runs/${ROBOSTREAM_BASE_TASK}/${RUN_ID}"
fi

if [[ -z "${ROBOSTREAM_VLM_LOG_DIR:-}" || ($USE_CONFIG_RUN_DIR -eq 0 && $VLM_LOG_DIR_CLI -eq 0) ]]; then
  ROBOSTREAM_VLM_LOG_DIR="${RUN_DIR}/vlm"
fi

export RUN_ID RUN_DIR ROBOSTREAM_ROOT ROBOSTREAM_PACKAGE_ROOT RLBENCH_ROOT ROBOSTREAM_BASE_TASK ROBOSTREAM_VLM_LOG_DIR CONDA_ENV

echo "[Run] mode=$MODE task=$ROBOSTREAM_BASE_TASK run_id=$RUN_ID"
echo "[Run] conda_env=$CONDA_ENV"
echo "[Run] run_dir=$RUN_DIR"

if [[ $DRY_RUN -eq 1 ]]; then
  echo "[Dry-Run] Environment overrides:"
  print_env_preview
  exit 0
fi

validate_runtime() {
  local backend model_path
  if ! command -v conda >/dev/null 2>&1; then
    echo "[Error] conda is required to run the released RLBench environment." >&2
    return 1
  fi
  if [[ ! -x "$RLBENCH_LAUNCHER" ]]; then
    echo "[Error] Launcher not found or not executable: $RLBENCH_LAUNCHER" >&2
    return 1
  fi
  if [[ -z "${COPPELIASIM_ROOT:-}" || ! -d "${COPPELIASIM_ROOT}" ]]; then
    echo "[Error] COPPELIASIM_ROOT must point to a CoppeliaSim v4.1.0 installation." >&2
    return 1
  fi
  if [[ ! -x "${COPPELIASIM_ROOT}/coppeliaSim.sh" ]]; then
    echo "[Error] CoppeliaSim launcher is missing: ${COPPELIASIM_ROOT}/coppeliaSim.sh" >&2
    return 1
  fi
  if [[ -z "${DISPLAY:-}" ]]; then
    echo "[Error] DISPLAY must point to a live X11 server (for example Xvfb)." >&2
    return 1
  fi
  if command -v xdpyinfo >/dev/null 2>&1 && ! xdpyinfo -display "$DISPLAY" >/dev/null 2>&1; then
    echo "[Error] DISPLAY=$DISPLAY is not reachable." >&2
    return 1
  fi

  backend="${ROBOSTREAM_VLM_BACKEND:-}"
  backend="${backend,,}"
  case "$backend" in
    qwen|qwen-vl|qwen3|qwen3-vl)
      model_path="${ROBOSTREAM_VLM_MODEL_PATH:-${ROBOSTREAM_QWEN_MODEL_PATH:-}}"
      if [[ -z "$model_path" || ! -e "$model_path" ]]; then
        echo "[Error] Local Qwen model not found. Pass --model-path /path/to/model." >&2
        return 1
      fi
      if ! conda run -n "$CONDA_ENV" python -c \
        'import sys; from transformers import AutoConfig; AutoConfig.from_pretrained(sys.argv[1], local_files_only=True)' \
        "$model_path" >/dev/null 2>&1; then
        echo "[Error] Local Qwen model metadata could not be loaded from $model_path." >&2
        return 1
      fi
      ;;
    gemma)
      model_path="${ROBOSTREAM_VLM_MODEL_PATH:-${ROBOSTREAM_GEMMA_MODEL_PATH:-}}"
      if [[ -z "$model_path" || ! -e "$model_path" ]]; then
        echo "[Error] Local Gemma model not found. Pass --model-path /path/to/model." >&2
        return 1
      fi
      if ! conda run -n "$CONDA_ENV" python -c \
        'import sys; from transformers import AutoConfig; AutoConfig.from_pretrained(sys.argv[1], local_files_only=True)' \
        "$model_path" >/dev/null 2>&1; then
        echo "[Error] Local Gemma model metadata could not be loaded from $model_path." >&2
        return 1
      fi
      ;;
    remote|openai|api|qwen-api|qwen_api|yunwu)
      if [[ -z "${OPENAI_API_KEY:-${OPENAI_KEY:-}}" || -z "${OPENAI_BASE_URL:-${OPENAI_API_BASE:-}}" ]]; then
        if [[ -z "${ROBOSTREAM_OPENAI_ENV:-}" || ! -f "${ROBOSTREAM_OPENAI_ENV}" ]] || \
          ! python3 - "${ROBOSTREAM_OPENAI_ENV}" <<'PY'
import sys

values = {}
with open(sys.argv[1], "r", encoding="utf-8") as handle:
    for raw_line in handle:
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
has_key = bool(values.get("OPENAI_API_KEY") or values.get("OPENAI_KEY"))
has_base = bool(
    values.get("OPENAI_BASE_URL")
    or values.get("OPENAI_API_BASE")
    or values.get("OPENAI_API_URL")
)
raise SystemExit(0 if has_key and has_base else 1)
PY
        then
        echo "[Error] Remote VLM requires OPENAI_API_KEY and OPENAI_BASE_URL." >&2
        return 1
        fi
      fi
      if [[ -z "${ROBOSTREAM_VLM_API_MODEL:-${OPENAI_MODEL:-}}" ]]; then
        echo "[Error] Remote VLM requires a model name (use --vlm-model)." >&2
        return 1
      fi
      ;;
    *)
      echo "[Error] Unsupported or empty ROBOSTREAM_VLM_BACKEND: ${backend:-<empty>}" >&2
      return 1
      ;;
  esac

  if ! conda run -n "$CONDA_ENV" python -c \
    "import gymnasium, numpy, pyrep, rlbench, torch, transformers" >/dev/null 2>&1; then
    echo "[Error] RLBench imports failed in conda env '$CONDA_ENV'." >&2
    return 1
  fi
}

if [[ $CHECK_ONLY -eq 1 ]]; then
  validate_runtime
  echo "[Check] RLBench offline preflight passed (no rollout or remote API request was made)."
  exit 0
fi

mkdir -p "$RUN_DIR"

if [[ ! -x "$RLBENCH_LAUNCHER" ]]; then
  echo "[Error] Launcher not found or not executable: $RLBENCH_LAUNCHER" >&2
  exit 1
fi

"$RLBENCH_LAUNCHER" "$MODE"
