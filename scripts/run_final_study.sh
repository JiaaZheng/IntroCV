#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"

# Select an available GPU externally, e.g. CUDA_VISIBLE_DEVICES=1 bash ...
# Large caches and model predictions remain under ignored CV_STORAGE/artifacts.
if (( $# > 1 )) || [[ -n "${1:-}" && "$1" != "--reuse-runs" ]]; then
  echo "Usage: bash scripts/run_final_study.sh [--reuse-runs]" >&2
  exit 2
fi
if [[ "${1:-}" == "--reuse-runs" ]]; then
  .venv/bin/python -m introcv.domain_robustness --analyze-only
else
  .venv/bin/python -m introcv.run_crop_study
  .venv/bin/python -m introcv.run_crop_ablation
  .venv/bin/python -m introcv.extract_features --corruption dark
  .venv/bin/python -m introcv.extract_features --corruption blur
  .venv/bin/python -m introcv.domain_robustness
  .venv/bin/python -m introcv.study_instance_pooling --output results/instance_pooling
fi
.venv/bin/python -m introcv.final_analysis --repeats 200
.venv/bin/python -m introcv.final_visuals
if [[ "${1:-}" != "--reuse-runs" ]]; then
  .venv/bin/python -m introcv.study_crop_blur --output results/crop_blur
  .venv/bin/python -m introcv.study_crop_blur --matched-calibration --output results/crop_blur
fi
.venv/bin/python -m introcv.study_crop_blur --summarize-only --output results/crop_blur
.venv/bin/python -m introcv.analyze_crop_blur_sizes
.venv/bin/python -m introcv.plot_crop_blur
.venv/bin/python -m introcv.audit_final_study
.venv/bin/python -m introcv.plot_inspection_pipeline --from-cache
.venv/bin/python -m introcv.plot_model_architecture
.venv/bin/python -m introcv.selective_inspection
.venv/bin/python -m introcv.build_final_report
tex_tool="${CV_STORAGE:-artifacts}/tools/tectonic"
if [[ -x "$tex_tool" ]]; then
  SOURCE_DATE_EPOCH=0 "$tex_tool" report/main.tex
elif command -v tectonic >/dev/null 2>&1; then
  SOURCE_DATE_EPOCH=0 tectonic report/main.tex
else
  printf '%s\n' 'Report LaTeX is ready. Install Tectonic to compile report/main.tex.'
fi
