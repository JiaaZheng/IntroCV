#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$PROJECT_ROOT"
export CV_ROOT="$PROJECT_ROOT"
export CV_STORAGE="${CV_STORAGE:-$PROJECT_ROOT/artifacts}"
export TORCH_HOME="$CV_STORAGE/weights/torch"
export HF_HOME="$CV_STORAGE/weights/huggingface"
export PYTHONUNBUFFERED=1
mkdir -p "$CV_STORAGE/logs"
PY="$PROJECT_ROOT/.venv/bin/python"
"$PY" -m pytest tests -q
"$PY" -m introcv.prepare_data
for stage in extract dino template autoencoder clip random25 coreset multi nomask norotation extract_dark robust_dark extract_blur robust_blur; do
  echo "START ${stage} $(date -Is)"
  "$PY" -m introcv.launch "$stage"
  echo "FINISH ${stage} $(date -Is)"
done
"$PY" -m introcv.validate_inference
"$PY" -m introcv.validate_clip
"$PY" -m introcv.run_fusion
CUDA_VISIBLE_DEVICES=0 "$PY" -m introcv.benchmark_efficiency
"$PY" -m introcv.analyze_results
"$PY" -m introcv.audit_results
echo "ALL_EXPERIMENTS_COMPLETE $(date -Is)"
