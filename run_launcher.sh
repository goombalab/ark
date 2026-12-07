#!/usr/bin/env bash
set -euo pipefail
trap 'echo "[ERROR] ${BASH_SOURCE[0]}:${LINENO}: ${BASH_COMMAND}" >&2' ERR

if [[ ${1:-} == -h || ${1:-} == --help ]]; then
  echo "Usage: $0 <param_size: 400M|800M|1B> <model_config_json>"
  exit 0
fi
if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <param_size: 400M|800M|1B> <model_config_json>" >&2
  exit 1
fi

PARAM_SIZE="$1"
MODEL_CONFIG="${2:-}"

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=${REPO_ROOT:-$script_dir}
export ARK_PYTHON=${ARK_PYTHON:-python3}

if [[ -z ${SLURM_JOB_ID:-} || -z ${SLURM_JOB_NODELIST:-} ]]; then
  echo "Run this launcher within a Slurm allocation." >&2
  exit 1
fi

if [[ -z ${MASTER_ADDR:-} ]]; then
  nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
  MASTER_ADDR=${nodes%%$'\n'*}
fi
export MASTER_ADDR
export MASTER_PORT=${MASTER_PORT:-29500}
export NNODE=${NNODE:-${SLURM_NNODES:-1}}
if [[ -z ${NGPU:-} ]]; then
  NGPU=$("$ARK_PYTHON" -c 'import torch; print(torch.cuda.device_count())')
fi
if [[ ! $NGPU =~ ^[1-9][0-9]*$ ]]; then
  echo "No CUDA devices detected. Check the Slurm GPU allocation or set NGPU." >&2
  exit 1
fi
export NGPU

# ----------------- SIZE-SPECIFIC HYPERPARAMS -----------------
case "$PARAM_SIZE" in
  400M)
    SEQ_LEN_DEFAULT=2048
    STEPS_DEFAULT=30720
    WARMUP_DEFAULT=1024
    BATCH_DEFAULT=16
    GRAD_ACCUM_DEFAULT=2
    CKPT_DEFAULT=512
    ;;
  800M)
    SEQ_LEN_DEFAULT=4096
    STEPS_DEFAULT=29000
    WARMUP_DEFAULT=1024
    BATCH_DEFAULT=4
    GRAD_ACCUM_DEFAULT=8
    CKPT_DEFAULT=512
    ;;
  1B|1000M)
    SEQ_LEN_DEFAULT=4096
    STEPS_DEFAULT=48000
    WARMUP_DEFAULT=2048
    BATCH_DEFAULT=4
    GRAD_ACCUM_DEFAULT=16
    CKPT_DEFAULT=512
    ;;
  *)
    echo "Unsupported PARAM_SIZE '$PARAM_SIZE'. Use 400M, 800M, or 1B." >&2
    exit 1
    ;;
esac

BATCH=${BATCH:-$BATCH_DEFAULT}                          # per-GPU batch
GRAD_ACCUM=${GRAD_ACCUM:-$GRAD_ACCUM_DEFAULT}           # gradient_accumulation_steps
TRAIN_SEQ_LEN=${TRAIN_SEQ_LEN:-$SEQ_LEN_DEFAULT}
TRAIN_STEPS=${TRAIN_STEPS:-$STEPS_DEFAULT}
LR_WARMUP=${LR_WARMUP:-$WARMUP_DEFAULT}
CHECKPOINT_INTERVAL=${CHECKPOINT_INTERVAL:-$CKPT_DEFAULT}
TRAIN_NUM_WORKERS=${TRAIN_NUM_WORKERS:-32}
TRAIN_PREFETCH_FACTOR=${TRAIN_PREFETCH_FACTOR:-2}
COMM_INIT_TIMEOUT_SECONDS=${COMM_INIT_TIMEOUT_SECONDS:-1800}
COMM_TRAIN_TIMEOUT_SECONDS=${COMM_TRAIN_TIMEOUT_SECONDS:-1800}
ENABLE_COMPILE=${ENABLE_COMPILE:-1}

# ----------------- PATHS / NAMES -----------------
if [[ -z ${CONFIG_FILE:-} ]]; then
  CONFIG_FILE=$(PYTHONPATH="${FLAME_DIR:+$FLAME_DIR:}${PYTHONPATH:-}" "$ARK_PYTHON" - <<'CONFIG'
from importlib.util import find_spec
from pathlib import Path

flame = find_spec("flame")
directories = (flame.submodule_search_locations or ()) if flame else ()
for directory in directories:
    config = Path(directory) / "models" / "fla.toml"
    if config.is_file():
        print(config.resolve())
        break
else:
    raise SystemExit("Flame's models/fla.toml is unavailable. Set CONFIG_FILE to a Flame job TOML.")
CONFIG
  )
fi
DUMP_ROOT=${DUMP_ROOT:-${ARK_CACHE_DIR:-"$repo_root/exp"}}

# ----------------- POST-TRAIN EVAL -----------------
POST_TRAIN_EVAL=${POST_TRAIN_EVAL:-1}
EVAL_SCRIPT=${EVAL_SCRIPT:-"$repo_root/scripts/eval_all_models.py"}
EVAL_METADATA=${EVAL_METADATA:-'{"max_seq_lengths":[1024,2048,4096,8192]}'}
# Space-separated task:batch entries. Override to evaluate a different task set.
EVAL_TASK_BATCHES=${EVAL_TASK_BATCHES:-"swde:32 fda:32 squad_completion:32 niah_single_1:64 niah_single_2:64 niah_single_3:64"}
EVAL_PYTHON=${EVAL_PYTHON:-$ARK_PYTHON}

CFG_NAME=$(basename -- "${MODEL_CONFIG}" .json)

train_args=(
  --job.config_file "$CONFIG_FILE"
  --model.config "$MODEL_CONFIG"
  --job.dump_folder "$DUMP_ROOT/$CFG_NAME"
  --training.batch_size "$BATCH"
  --training.gradient_accumulation_steps "$GRAD_ACCUM"
  --comm.init_timeout_seconds "$COMM_INIT_TIMEOUT_SECONDS"
  --comm.train_timeout_seconds "$COMM_TRAIN_TIMEOUT_SECONDS"
  --checkpoint.interval "$CHECKPOINT_INTERVAL"
  --checkpoint.keep_latest_k 2
  --metrics.log_freq 1
  --metrics.enable_wandb
  --metrics.enable_ark_router_stats
  --training.seq_len "$TRAIN_SEQ_LEN"
  --training.steps "$TRAIN_STEPS"
  --training.max_norm 1.0
  --training.skip_nan_inf
  --training.dataset "${TRAIN_DATASET:-cerebras/SlimPajama-627B}"
  --training.dataset_name default
  --training.dataset_split train
  --training.streaming
  --training.num_workers "$TRAIN_NUM_WORKERS"
  --training.prefetch_factor "$TRAIN_PREFETCH_FACTOR"
  --training.seed 42
  --training.tensor_parallel_degree 1
  --training.disable_loss_parallel
  --optimizer.name AdamW
  --optimizer.eps 1e-15
  --optimizer.lr 4e-4
  --lr_scheduler.warmup_steps "$LR_WARMUP"
  --lr_scheduler.lr_min 0.1
  --lr_scheduler.decay_type cosine
)
if [[ $ENABLE_COMPILE == 1 ]]; then
  train_args+=(--training.compile)
fi

if command -v dcgmi >/dev/null && dcgmi profile --pause; then
  trap 'dcgmi profile --resume || true' EXIT
fi

bash "$repo_root/train.sh" "${train_args[@]}"

if [[ "${POST_TRAIN_EVAL}" == "1" ]]; then
  echo "TRAINING PIPELINE DONE; RUNNING POST-TRAIN EVAL FOR ${CFG_NAME}"
  read -r -a eval_entries <<< "$EVAL_TASK_BATCHES"
  for entry in "${eval_entries[@]}"; do
    task="${entry%%:*}"
    batch="${entry##*:}"
    echo "Evaluating ${CFG_NAME} on ${task} with batch_size=${batch}"
    ARK_CACHE_DIR="$DUMP_ROOT" "${EVAL_PYTHON}" "${EVAL_SCRIPT}" \
      --model "${CFG_NAME}" \
      --no_progress \
      --tasks "${task}" \
      --batch_size "${batch}" \
      --device cuda:0 \
      --max_length 70000 \
      --metadata "${EVAL_METADATA}"
  done
fi
