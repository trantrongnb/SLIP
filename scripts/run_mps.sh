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

# A socket can remain present while the controller no longer answers clients.
# Check the controller before Python reaches a potentially blocking CUDA init.
MPS_STARTUP_TIMEOUT="${MPS_STARTUP_TIMEOUT:-10}"
if [[ ! "${MPS_STARTUP_TIMEOUT}" =~ ^[1-9][0-9]*$ ]]; then
    printf 'MPS_STARTUP_TIMEOUT must be a positive integer (seconds).\n' >&2
    exit 2
fi
if ! command -v timeout >/dev/null || ! command -v nvidia-cuda-mps-control >/dev/null; then
    printf 'MPS startup check requires timeout and nvidia-cuda-mps-control in PATH.\n' >&2
    exit 1
fi
printf 'Checking MPS controller (timeout %ss)...\n' "${MPS_STARTUP_TIMEOUT}" >&2
if timeout --signal=TERM --kill-after=2s "${MPS_STARTUP_TIMEOUT}s" \
    nvidia-cuda-mps-control <<< 'get_server_list' >/dev/null; then
    printf 'MPS controller responded.\n' >&2
else
    MPS_CHECK_STATUS=$?
    printf 'MPS controller check failed (exit %s): %s/control\n' \
        "${MPS_CHECK_STATUS}" "${CUDA_MPS_PIPE_DIRECTORY}" >&2
    printf 'Training has not started. Ask the server administrator to check the MPS service/logs; a stale socket is not a healthy daemon.\n' >&2
    exit "${MPS_CHECK_STATUS}"
fi

printf 'CUDA_VISIBLE_DEVICES=%s CUDA_MPS_PIPE_DIRECTORY=%s\n' \
    "${CUDA_VISIBLE_DEVICES}" "${CUDA_MPS_PIPE_DIRECTORY}" >&2
exec "$@"
