# Pediatric RSV Host-Response 7-Gene Severity Model — Reproducibility Package

## 1. Environment Setup (Python 3.12)
```bash
python3.12 -m venv .venv
.venv/bin/pip install -r code/sessionInfo/requirements_locked.txt
```

## 2. Public Data Availability (NCBI GEO)
All 8 public transcriptomic cohorts (n = 1,734 samples; SHA-256 verified in `08-SCI数据集纳入排除与下载记录器/输出/数据下载与校验表.csv`) are downloadable from NCBI GEO:
- **Discovery (Sole Training Set)**: `GSE246622` (GPL31262, whole blood RNA-seq, n=533)
- **External Validation (Zero Retraining, n=1,201)**: `GSE188427` (GPL25336, n=353), `GSE105450` (GPL10558, n=127), `GSE77087` (GPL10558, n=104), `GSE38900` (GPL6884 n=205 & GPL10558 n=36), `GSE97741` (GPL10558 whole blood, n=166), `GSE97742` (GPL10558 nasopharyngeal swabs, n=166), `GSE69606` (GPL570 PBMC, n=43).

## 3. Execution Order (Deterministic, `SEED = 42`)
Run all 6 stages end-to-end via:
```bash
bash code/run_all.sh
```
1. `code/Python/step11_preprocess_and_qc.py` — Clean GeneSymbol matrices, GSE105450 batch correction, GSE77087 batch-confounding audit.
2. `code/Python/step12_deg_and_enrichment.py` — Age/sex-adjusted monotonic DEGs (634 robust), prior-marker rebuttal, ORA & GSEA Hallmark (`GSE246622` ONLY).
3. `code/Python/step13_network_immune_hubs.py` — ssGSEA (18 immune sets), signed WGCNA (β=16, 6 modules), STRING v12 PPI (247 edges), 50 novel candidate hubs (`GSE246622` ONLY).
4. `code/Python/step14_ml_modeling_shap.py` — 7-algorithm 5×5 repeated stratified CV, zero-leakage nested parsimony curve, frozen 7-gene L2-Ridge model (`RETN, RORA, RTN3, ARG1, EOMES, HP, IL1R2`) & exact SHAP (`GSE246622` ONLY).
5. `code/Python/step15_five_dim_external_validation.py` — Zero-retraining five-dimensional validation across all 7 independent external GEO cohorts.
6. `code/Python/step16_publication_figures.py` — Unified 300 DPI PNG + vector PDF publication figures (`Fig 1–Fig 6` + `Fig S1`).
