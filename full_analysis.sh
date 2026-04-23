#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

source .venv/bin/activate

DEVICE="${DEVICE:-auto}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/full_analysis}"
DATA_DIR="${DATA_DIR:-data}"
SEED="${SEED:-42}"
NUM_WORKERS="${NUM_WORKERS:-4}"
SSL_EPOCHS="${SSL_EPOCHS:-200}"
LINEAR_PROBE_EPOCHS="${LINEAR_PROBE_EPOCHS:-100}"
SUPERVISED_EPOCHS="${SUPERVISED_EPOCHS:-200}"
KNN_EVERY="${KNN_EVERY:-5}"
DOWNLOAD_FLAG="${DOWNLOAD_FLAG:-true}"

if [[ -z "${BATCH_SIZE_GRID:-}" ]]; then
  candidates=(1024 512 256 128 64)
  supported=""
  for candidate in "${candidates[@]}"; do
    if python -m simclr_analysis.recipes.full_analysis --device "${DEVICE}" --probe-batch-size "${candidate}" >/dev/null 2>&1; then
      supported="${candidate}"
      break
    fi
  done
  if [[ -z "${supported}" ]]; then
    echo "Unable to find a supported batch size in 1024 512 256 128 64." >&2
    exit 1
  fi
  grid=()
  for candidate in "${candidates[@]}"; do
    if (( candidate <= supported )); then
      grid+=("${candidate}")
    fi
  done
  BATCH_SIZE_GRID="$(IFS=,; echo "${grid[*]}")"
fi

extra_args=()
if [[ "${FORCE_RERUN:-0}" == "1" ]]; then
  extra_args+=(--force-rerun)
fi
if [[ "${DOWNLOAD_FLAG}" == "false" ]]; then
  extra_args+=(--no-download)
fi

exec python -u -m simclr_analysis.recipes.full_analysis \
  --output-root "${OUTPUT_ROOT}" \
  --data-dir "${DATA_DIR}" \
  --device "${DEVICE}" \
  --seed "${SEED}" \
  --num-workers "${NUM_WORKERS}" \
  --batch-size-grid "${BATCH_SIZE_GRID}" \
  --ssl-epochs "${SSL_EPOCHS}" \
  --linear-probe-epochs "${LINEAR_PROBE_EPOCHS}" \
  --supervised-epochs "${SUPERVISED_EPOCHS}" \
  --knn-every "${KNN_EVERY}" \
  "${extra_args[@]}"
