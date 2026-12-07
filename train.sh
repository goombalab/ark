#!/usr/bin/env bash
set -eo pipefail

if [[ $# -eq 0 || $1 == -h || $1 == --help ]]; then
  cat <<'USAGE'
Usage: bash train.sh --job.config_file <flame.toml> [Flame options]
       bash train.sh --job.dump_folder <dir> --model.config <config> --training.steps <steps> [Flame options]

Run with an active Python environment containing PyTorch and Flame.
Set ARK_PYTHON to use a different interpreter, or FLAME_DIR to use a local checkout.
Set NNODE, NGPU, LOG_RANK, MASTER_ADDR, and MASTER_PORT for distributed training.
USAGE
  exit 0
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python_bin=${ARK_PYTHON:-python3}
export PYTHONPATH="$script_dir${FLAME_DIR:+:$FLAME_DIR}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export MASTER_ADDR=${MASTER_ADDR:-localhost}
export MASTER_PORT=${MASTER_PORT:-0}
export WANDB_PROJECT=${WANDB_PROJECT:-fla}

# Extract the options needed for run metadata and checkpoint conversion.
# Forward the original argument array to Flame.
path= steps= config= job_config_file= tokenizer=
args=("$@")
for ((i=0; i<${#args[@]}; i++)); do
  option=${args[i]%%=*}
  case "$option" in
    --job.dump_folder) field=path ;;
    --training.steps) field=steps ;;
    --model.config) field=config ;;
    --job.config_file) field=job_config_file ;;
    --model.tokenizer_path) field=tokenizer ;;
    *) continue ;;
  esac
  if [[ ${args[i]} == *=* ]]; then
    value=${args[i]#*=}
  else
    i=$((i + 1))
    value=${args[i]:-}
  fi
  if [[ -z $value || $value == --* ]]; then
    printf 'Missing value for %s\n' "$option" >&2
    exit 2
  fi
  printf -v "$field" '%s' "$value"
done

metadata=$("$python_bin" - "$job_config_file" "$path" "$steps" "$config" "$tokenizer" <<'PY'
import sys
from pathlib import Path

job_file, path, steps, config, tokenizer = sys.argv[1:]
job = {}
if job_file:
    try:
        import tomllib
    except ModuleNotFoundError:
        try:
            import tomli as tomllib
        except ModuleNotFoundError:
            sys.exit("Install tomli to read the Flame job TOML under Python 3.10.")
    with Path(job_file).open("rb") as stream:
        job = tomllib.load(stream)
path = path or job.get("job", {}).get("dump_folder")
steps = steps or job.get("training", {}).get("steps")
model = job.get("model", {})
config = config or model.get("config")
tokenizer = tokenizer or model.get("tokenizer_path") or "fla-hub/transformer-1.3B-100B"
if not all((path, steps, config)):
    sys.exit("Provide job.dump_folder, training.steps, and model.config via Flame options or the job TOML.")
print(path, steps, config, tokenizer, sep="\n")
PY
)
mapfile -t run_metadata <<< "$metadata"
path=${run_metadata[0]}
steps=${run_metadata[1]}
config=${run_metadata[2]}
tokenizer=${run_metadata[3]}

mkdir -p -- "$path"
model=$("$python_bin" - "$config" "$path" <<'PY'
import sys

import fla
from transformers import AutoConfig

config = AutoConfig.from_pretrained(sys.argv[1])
config.save_pretrained(sys.argv[2])
print(config.model_type)
PY
)
if [[ -n $job_config_file && ! $job_config_file -ef "$path/$(basename -- "$job_config_file")" ]]; then
  cp -- "$job_config_file" "$path/"
fi
{
  printf '%q ' "$@"
  printf '\n'
} > "$path/train_config.txt"

run_name="$model-$(basename -- "$path")"
export WANDB_RESUME=allow
export WANDB_NAME=${WANDB_NAME:-$run_name}
export WANDB_RUN_ID=${WANDB_RUN_ID:-"$run_name-${date:-$(date +%Y%m%d%H%M)}"}

if PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True} \
  "$python_bin" -m torch.distributed.run \
  --nnodes="${NNODE:-1}" \
  --nproc_per_node="${NGPU:-8}" \
  --rdzv_backend c10d \
  --rdzv_endpoint "${MASTER_ADDR}:${MASTER_PORT}" \
  --local-ranks-filter "${LOG_RANK:-0}" \
  --role rank \
  --tee 3 \
  --log-dir "$path/logs" \
  "$script_dir/train.py" "$@"; then
  echo "Training complete. Converting the DCP checkpoint to Hugging Face format."
else
  status=$?
  echo "Training failed with exit code $status. Checkpoint conversion skipped." >&2
  exit "$status"
fi

"$python_bin" -m flame.utils.convert_dcp_to_hf \
  --path "$path" \
  --step "$steps" \
  --config "$config" \
  --tokenizer "$tokenizer"
