#!/usr/bin/env bash
# Master end-to-end deterministic reproduction script (Stages 11-16)
# Usage: bash code/run_all.sh
set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONHASHSEED=42

PROJ_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PROJ_DIR}/.venv/bin/python"
cd "${PROJ_DIR}"

echo "=== [1/6] Stage 11: Multi-Cohort QC, Probe Annotation & Batch Audit ==="
"${PY}" -u code/Python/step11_preprocess_and_qc.py 2>&1 | tee code/logs/step11_preprocess.log

echo "=== [2/6] Stage 12: Discovery Age/Sex-Adjusted DEGs, ORA & GSEA ==="
"${PY}" -u code/Python/step12_deg_and_enrichment.py 2>&1 | tee code/logs/step12_deg_enrichment.log

echo "=== [3/6] Stage 13: ssGSEA Immune Profiling, Signed WGCNA & STRING PPI ==="
"${PY}" -u code/Python/step13_network_immune_hubs.py 2>&1 | tee code/logs/step13_network_immune.log

echo "=== [4/6] Stage 14: Zero-Leakage 7-Algorithm 5x5 CV, Panel Freezing & SHAP ==="
"${PY}" -u code/Python/step14_ml_modeling_shap.py 2>&1 | tee code/logs/step14_ml_shap.log

echo "=== [5/6] Stage 15: Zero-Retraining Five-Dimensional External Validation ==="
"${PY}" -u code/Python/step15_five_dim_external_validation.py 2>&1 | tee code/logs/step15_external_val.log

echo "=== [6/6] Stage 16: Publication-Grade Master Figure Suite (Fig 1-6 + Fig S1) ==="
"${PY}" -u code/Python/step16_publication_figures.py 2>&1 | tee code/logs/step16_pub_figures.log

echo "=== ALL 6 PIPELINE STAGES COMPLETED DETERMINISTICALLY (SEED=42) ==="
