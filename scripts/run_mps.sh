#!/usr/bin/env bash
# Run a CUDA client through the server's existing NVIDIA MPS daemon.
set -euo pipefail

if (( $# == 0 )); then
    printf 'Usage: bash scripts/run_mps.sh <command> [arguments...]\n' >&2
    exit 2
fi

export CUDA_MPS_PIPE_DIRECTORY="${CUDA_MPS_PIPE_DIRECTORY:-/tmp/nvidia-mps}"

# Preserve a caller-supplied GPU selection. UUIDs avoid MPS index remapping.
if [[ ! -v CUDA_VISIBLE_DEVICES ]]; then
    CUDA_VISIBLE_DEVICES="$(nvidia-smi --id=0 --query-gpu=uuid --format=csv,noheader)"
    export CUDA_VISIBLE_DEVICES
fi

if [[ ! -S "${CUDA_MPS_PIPE_DIRECTORY}/control" ]]; then
    printf 'MPS control socket not found: %s/control\nSet CUDA_MPS_PIPE_DIRECTORY to the server daemon directory.\n' "${CUDA_MPS_PIPE_DIRECTORY}" >&2
    exit 1
fi

printf 'CUDA_VISIBLE_DEVICES=%s CUDA_MPS_PIPE_DIRECTORY=%s\n' \
    "${CUDA_VISIBLE_DEVICES}" "${CUDA_MPS_PIPE_DIRECTORY}" >&2
exec "$@"
