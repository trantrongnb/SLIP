#!/usr/bin/env bash
# Fixed-protocol Phase A ablations; run from any working directory.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash ablation_study/run.sh CASE [SEED=42] [all|train|test|dry-run]
Cases: a0_full a1_no_reg a2_no_cov a3_no_cue_margin a4_no_separation
       b1_no_inv b2_no_var b3_last2 b4_mean_joint b5_no_warmup b6_no_discrimination
all: train 50 epochs, calibrate on live, then test (default).
train: train only. test: evaluate an already trained last.pth.
dry-run: print commands only; no training or output directories created.
Activate manta first. PYTHON_BIN can override the Python executable.
EOF
}
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if (( $# < 1 || $# > 3 )); then usage >&2; exit 2; fi
case_id=$1
run_seed=${2:-42}
mode=${3:-all}
if [[ ! $run_seed =~ ^(0|[1-9][0-9]{0,9})$ ]] || (( run_seed > 4294967295 )); then
  echo 'Seed must be an integer from 0 to 4294967295.' >&2; exit 2
fi
case "$mode" in all|train|test|dry-run) ;; *) usage >&2; exit 2 ;; esac
overrides=()
case "$case_id" in
  a0_full) ;;
  a1_no_reg) overrides=(--invariance-weight 0 --variance-weight 0 --covariance-weight 0) ;;
  a2_no_cov) overrides=(--covariance-weight 0) ;;
  a3_no_cue_margin) overrides=(--cue-margin-weight 0) ;;
  a4_no_separation) overrides=(--separation-weight 0) ;;
  b1_no_inv) overrides=(--invariance-weight 0) ;;
  b2_no_var) overrides=(--variance-weight 0) ;;
  b3_last2) overrides=(--backbone-mode last2 --backbone-learning-rate 1e-6) ;;
  b4_mean_joint) overrides=(--topk-fraction 1) ;;
  b5_no_warmup) overrides=(--warmup-epochs 0) ;;
  b6_no_discrimination) overrides=(--cue-margin-weight 0 --separation-weight 0) ;;
  *) echo "Unknown case: $case_id" >&2; usage >&2; exit 2 ;;
esac

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$repo_root"
python_bin=${PYTHON_BIN:-python}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
# Use the direct-CUDA configuration of the reference run by default.
export CUDA_MPS_PIPE_DIRECTORY=${ABLATION_MPS_PIPE_DIRECTORY:-/tmp/stage-no-mps}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2}
run_name="${case_id}_s${run_seed}"
run_dir="checkpoints/ablations/$run_name"
result_dir="results/ablations/$run_name"
log_dir="logs/ablations/$run_name"
train_cmd=("$python_bin" -u cue_jepa_train.py
  --split-dir splits/cue --device cuda --epochs 50 --batch-size 8 --workers 0
  --seed "$run_seed" --backbone-mode frozen --learning-rate 1e-4
  --backbone-learning-rate 1e-6 --image-size 224 --adapter-dim 64 --prompt-tokens 4
  --ema 0.996 --warmup-epochs 5 --temperature 0.1 --topk-fraction 0.1
  --margin 0.1 --variance-target 0.1
  --invariance-weight 1 --variance-weight 1 --covariance-weight 0.01
  --cue-margin-weight 0.25 --separation-weight 1
  --output-dir "$run_dir" "${overrides[@]}")
eval_cmd=("$python_bin" -u cue_jepa_eval.py --mode all --device cuda
  --split-dir splits/cue --checkpoint "$run_dir/last.pth"
  --batch-size 8 --workers 0 --seed "$run_seed" --alpha 0.01
  --output-dir "$result_dir")
print_command() { printf '%q ' "$@"; printf '\n'; }
if [[ $mode == dry-run ]]; then
  printf 'CUDA_VISIBLE_DEVICES=%s CUDA_MPS_PIPE_DIRECTORY=%s\n' "$CUDA_VISIBLE_DEVICES" "$CUDA_MPS_PIPE_DIRECTORY"
  print_command "${train_cmd[@]}"
  print_command "${eval_cmd[@]}"
  exit 0
fi
command -v "$python_bin" >/dev/null || { echo 'Activate manta or set PYTHON_BIN first.' >&2; exit 2; }
if [[ $mode == all || $mode == train ]]; then
  if [[ -e $run_dir || -e $result_dir ]]; then
    echo "Output already exists: $run_dir or $result_dir. No overwrite or automatic training resume." >&2
    exit 1
  fi
else
  [[ -f $run_dir/last.pth ]] || { echo "Missing $run_dir/last.pth" >&2; exit 1; }
  if [[ -e $result_dir/test_metrics.json || -e $result_dir/test_predictions.csv ]]; then
    echo "Test output already exists: $result_dir. Inspect it before rerunning." >&2; exit 1
  fi
  if [[ -f $result_dir/calibration.json ]]; then
    eval_cmd+=(--mode test --calibration "$result_dir/calibration.json")
  fi
fi
mkdir -p -- "$CUDA_MPS_PIPE_DIRECTORY" "$log_dir"
{
  date -Is
  printf 'case=%s seed=%s mode=%s\n' "$case_id" "$run_seed" "$mode"
  git rev-parse HEAD
  git status --short
  printf 'CUDA_VISIBLE_DEVICES=%s CUDA_MPS_PIPE_DIRECTORY=%s\n' "$CUDA_VISIBLE_DEVICES" "$CUDA_MPS_PIPE_DIRECTORY"
  "$python_bin" --version
} >> "$log_dir/launch.txt"
if [[ $mode == all || $mode == train ]]; then
  print_command "${train_cmd[@]}" | tee -a "$log_dir/launch.txt"
  "${train_cmd[@]}" 2>&1 | tee -a "$log_dir/train.log"
fi
if [[ $mode == all || $mode == test ]]; then
  print_command "${eval_cmd[@]}" | tee -a "$log_dir/launch.txt"
  "${eval_cmd[@]}" 2>&1 | tee -a "$log_dir/test.log"
fi
