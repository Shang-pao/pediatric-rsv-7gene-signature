#!/usr/bin/env python3
"""Stage 15: Zero-Retraining Five-Dimensional External Validation & Comprehensive Sensitivity Audits
of Frozen 7-Gene RSV Severity Panel (RSV_SevPanel_v1.0_frozen_stage14) across 7 independent public
GEO cohorts (n = 1,200 external samples; n = 1,733 total with GSE246622).

Revisions implemented (Major Revision Closure R1-R9 & S1-S6):
  - R1: Uses strictly label-blind GSE105450 (unsupervised batch correction) and uncontaminated GSE77087
  - R2: Loads true Stage 14 OOF discovery logits/probabilities (GSE246622_oof_predictions.csv) for
        discovery multivariable aOR, age/sex stratification, and incremental value tests
  - R3: Full head-to-head comparison vs 5 frozen prior benchmarks (CD79A+GADD45A, TCN2+LY6E, IFI27,
        Type I IFN 4-gene, and OLFM4) with exact paired bootstrap delta-AUC 95% CIs across all 4 tasks
  - R4: Complete calibration audit (CITL, calibration slope, Brier, Null Brier, BSS), 1-parameter
        intercept recalibration, DCA threshold ranges, frozen OOF Youden thresholded metrics, AND
        strictly single-sample cohort-free score (mean(M3) - mean(M4) on raw log2 expression)
  - R6: Incremental value over Age + Sex alone (AUC, delta-AUC 95% CI, LRT p), inferred bulk NLR
        deconvolution sensitivity, all-comer n=257 model external AUC sensitivity, and leave-one-gene-out
        (including RTN3 ablation) sensitivity
  - R9/S1/S2: SAGER sex-stratified AUCs, racial composition summary, exact paired Wilcoxon signed-rank
        tests on matched longitudinal subjects, unique participant counts, and GSE97742 per-gene NP breakdown
"""
from __future__ import annotations

import csv
import datetime
import json
import pathlib
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)

PROJ = pathlib.Path("/home/antigravity/projects/儿童呼吸道合胞病毒感染_SCI论文")
MAT_DIR = PROJ / "code/output/clean_matrices"
OUT14 = PROJ / "code/output/stage14"
OUT15 = PROJ / "code/output/stage15"
S15 = PROJ / "15-SCI外部验证与实验验证规划器"
FIG_DIR = PROJ / "code/figures"
for d in [OUT15, S15 / "输入", S15 / "输出", S15 / "过程记录", S15 / "质量核查", FIG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# 1. Load Frozen Stage 14 Model Spec (ZERO RETRAINING!)
spec = json.loads((OUT14 / "frozen_model_spec.json").read_text(encoding="utf-8"))
MODEL_VERSION = spec["model_version"]
PANEL_GENES = spec["panel_genes"]
INTERCEPT = float(spec["intercept"])
COEFS = np.array([spec["coefficients_standardized"][g] for g in PANEL_GENES], dtype=np.float64)
OOF_YOUDEN_THR = float(spec["oof_youden_threshold"])
M3_UP_GENES = [g for g, c in zip(PANEL_GENES, COEFS) if c > 0]
M4_DN_GENES = [g for g, c in zip(PANEL_GENES, COEFS) if c < 0]

print(f">>> Loaded Frozen Model: {MODEL_VERSION}")
print(f"    Panel ({len(PANEL_GENES)} genes): {PANEL_GENES}")
print(f"    M3 Up ({len(M3_UP_GENES)}): {M3_UP_GENES} | M4 Down ({len(M4_DN_GENES)}): {M4_DN_GENES}")
print(f"    Intercept: {INTERCEPT:.5f}, Coefs: {np.round(COEFS, 4)}, OOF Youden Thr: {OOF_YOUDEN_THR:.4f}")


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def score_frozen_linear(
    expr_df: pd.DataFrame,
    sample_ids: list[str],
    genes: list[str],
    coefs: np.ndarray,
    intercept: float,
    ref_sample_ids: list[str] | None = None,
):
    """Apply frozen linear model using strictly UNSUPERVISED within-cohort gene Z-score standardization."""
    avail_mask = [g in expr_df.index for g in genes]
    avail_genes = [g for g, ok in zip(genes, avail_mask) if ok]
    avail_coefs = coefs[np.array(avail_mask, dtype=bool)]
    ref_ids = ref_sample_ids if ref_sample_ids is not None else sample_ids
    sub_ref = expr_df.loc[avail_genes, ref_ids].to_numpy(dtype=np.float64)
    mu = sub_ref.mean(axis=1, keepdims=True)
    sd = sub_ref.std(axis=1, keepdims=True) + 1e-8
    sub_x = expr_df.loc[avail_genes, sample_ids].to_numpy(dtype=np.float64)
    z = (sub_x - mu) / sd
    scale_adj = (np.abs(coefs).sum() / (np.abs(avail_coefs).sum() + 1e-12)) if len(avail_genes) < len(genes) else 1.0
    logit = intercept + scale_adj * (avail_coefs @ z)
    prob = sigmoid(logit)
    return logit, prob, len(avail_genes)


def score_single_sample_cohort_free(expr_df: pd.DataFrame, sample_ids: list[str]) -> np.ndarray:
    """Strictly single-sample, cohort-free relative score requiring ZERO external cohort statistics:
    S_raw = mean(raw log2 expression of M3 up genes) - mean(raw log2 expression of M4 down genes).
    """
    up_av = [g for g in M3_UP_GENES if g in expr_df.index]
    dn_av = [g for g in M4_DN_GENES if g in expr_df.index]
    up_mean = expr_df.loc[up_av, sample_ids].to_numpy(dtype=np.float64).mean(axis=0)
    dn_mean = expr_df.loc[dn_av, sample_ids].to_numpy(dtype=np.float64).mean(axis=0)
    return up_mean - dn_mean


def score_inferred_nlr(expr_df: pd.DataFrame, sample_ids: list[str]) -> np.ndarray:
    """Canonical whole-blood transcriptomic Neutrophil-to-Lymphocyte Ratio (NLR) proxy:
    mean Z(neutrophil lineage markers) - mean Z(T-cell lineage markers), strictly unsupervised.
    """
    neut_markers = [g for g in ["CSF3R", "FCGR3B", "CXCR2", "S100A8", "S100A9", "MME"] if g in expr_df.index]
    lymph_markers = [g for g in ["CD3D", "CD3E", "CD3G", "CD8A", "IL7R", "TCF7"] if g in expr_df.index]
    sub_n = expr_df.loc[neut_markers, sample_ids].to_numpy(dtype=np.float64)
    sub_l = expr_df.loc[lymph_markers, sample_ids].to_numpy(dtype=np.float64)
    zn = (sub_n - sub_n.mean(axis=1, keepdims=True)) / (sub_n.std(axis=1, keepdims=True) + 1e-8)
    zl = (sub_l - sub_l.mean(axis=1, keepdims=True)) / (sub_l.std(axis=1, keepdims=True) + 1e-8)
    return zn.mean(axis=0) - zl.mean(axis=0)


def fast_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true == 1
    n1 = int(pos.sum())
    n0 = len(y_true) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = stats.rankdata(y_score)
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def bootstrap_auc_ci(y_true: np.ndarray, y_score: np.ndarray, n_boot: int = 1000, seed: int = SEED):
    rng = np.random.default_rng(seed)
    aucs = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        a = fast_auc(y_true[idx], y_score[idx])
        if not np.isnan(a):
            aucs.append(a)
    aucs = np.array(aucs)
    return float(roc_auc_score(y_true, y_score)), float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def bootstrap_auc_diff(y_true: np.ndarray, s1: np.ndarray, s2: np.ndarray, n_boot: int = 2000, seed: int = SEED):
    """Paired two-sided bootstrap test for AUC(s1) - AUC(s2), returning (obs_diff, ci_lo, ci_hi, p_val)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y_true[idx]
        a1 = fast_auc(yb, s1[idx])
        if np.isnan(a1):
            continue
        a2 = fast_auc(yb, s2[idx])
        diffs.append(a1 - a2)
    diffs = np.array(diffs)
    obs = float(roc_auc_score(y_true, s1) - roc_auc_score(y_true, s2))
    lo = float(np.percentile(diffs, 2.5))
    hi = float(np.percentile(diffs, 97.5))
    sd = float(diffs.std(ddof=1)) + 1e-12
    z = obs / sd
    p = float(2 * stats.norm.sf(abs(z)))
    return obs, lo, hi, p


def compute_dca(y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray):
    n = len(y_true)
    prev = float(y_true.mean())
    nb_m, nb_a = [], []
    for pt in thresholds:
        pred = (y_prob >= pt).astype(int)
        tp = float(((pred == 1) & (y_true == 1)).sum())
        fp = float(((pred == 1) & (y_true == 0)).sum())
        w = pt / (1.0 - pt)
        nb_m.append(tp / n - fp / n * w)
        nb_a.append(prev - (1.0 - prev) * w)
    return np.array(nb_m), np.array(nb_a)


def compute_calibration_audit(y_true: np.ndarray, y_logit: np.ndarray, thr: float = OOF_YOUDEN_THR) -> dict:
    """Compute raw and 1-parameter intercept-recalibrated calibration metrics + thresholded metrics + DCA benefit range."""
    y_t = np.asarray(y_true, dtype=float)
    lp = np.asarray(y_logit, dtype=float)
    p_raw = sigmoid(lp)
    prev = float(y_t.mean())
    brier_raw = float(brier_score_loss(y_t, p_raw))
    brier_null = float(prev * (1.0 - prev))
    bss_raw = float(1.0 - brier_raw / brier_null) if brier_null > 0 else np.nan
    try:
        fit_sl = sm.Logit(y_t, sm.add_constant(lp)).fit(disp=False)
        cal_slope = float(fit_sl.params[1])
        cal_slope_se = float(fit_sl.bse[1])
    except Exception:
        cal_slope, cal_slope_se = np.nan, np.nan
    try:
        fit_ci = sm.GLM(y_t, np.ones((len(y_t), 1)), family=sm.families.Binomial(), offset=lp).fit(disp=False)
        citl = float(fit_ci.params[0])
        citl_se = float(fit_ci.bse[0])
    except Exception:
        citl, citl_se = 0.0, np.nan

    # 1-parameter intercept-only recalibration (zero refitting of gene weights or slope!)
    p_recal = sigmoid(lp + citl)
    brier_recal = float(brier_score_loss(y_t, p_recal))
    bss_recal = float(1.0 - brier_recal / brier_null) if brier_null > 0 else np.nan

    # DCA net-benefit superiority ranges (where NB_model > max(NB_all, 0))
    grid = np.linspace(0.05, 0.90, 86)
    nb_raw, nb_all = compute_dca(y_t, p_raw, grid)
    nb_rec, _ = compute_dca(y_t, p_recal, grid)
    win_raw = grid[nb_raw > np.maximum(nb_all, 0.0) + 1e-6]
    win_rec = grid[nb_rec > np.maximum(nb_all, 0.0) + 1e-6]
    rng_raw = f"{win_raw[0]:.2f}-{win_raw[-1]:.2f}" if len(win_raw) > 0 else "none"
    rng_rec = f"{win_rec[0]:.2f}-{win_rec[-1]:.2f}" if len(win_rec) > 0 else "none"

    # Frozen OOF Youden thresholded metrics
    pred_bin = (p_raw >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_t.astype(int), pred_bin, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    spec_v = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    ppv = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    npv = tn / (tn + fn) if (tn + fn) > 0 else np.nan

    return {
        "Prevalence": round(prev, 4),
        "Null_Brier": round(brier_null, 4),
        "Raw_Brier": round(brier_raw, 4),
        "Raw_BSS": round(bss_raw, 4),
        "CITL": round(citl, 4),
        "CITL_SE": round(citl_se, 4) if not np.isnan(citl_se) else np.nan,
        "Cal_Slope": round(cal_slope, 4) if not np.isnan(cal_slope) else np.nan,
        "Cal_Slope_SE": round(cal_slope_se, 4) if not np.isnan(cal_slope_se) else np.nan,
        "Recal_Brier": round(brier_recal, 4),
        "Recal_BSS": round(bss_recal, 4),
        "DCA_Raw_Superior_Range": rng_raw,
        "DCA_Recal_Superior_Range": rng_rec,
        "Sens_at_OOF_Youden": round(float(sens), 4),
        "Spec_at_OOF_Youden": round(float(spec_v), 4),
        "PPV_at_OOF_Youden": round(float(ppv), 4) if not np.isnan(ppv) else np.nan,
        "NPV_at_OOF_Youden": round(float(npv), 4) if not np.isnan(npv) else np.nan,
    }


def load_cohort(name: str):
    e = pd.read_pickle(MAT_DIR / f"{name}_gene_expr.pkl")
    p = pd.read_csv(MAT_DIR / f"{name}_pheno.csv").set_index("GSM")
    return e, p


# 2. Load Discovery Cohort GSE246622 ONLY to fit identical frozen published competitor baselines
e_246, p_246 = load_cohort("GSE246622")
sev_col_246 = "disease classification at rsv visit based on resvinet score"
p_246["age_days"] = pd.to_numeric(p_246["age in days"], errors="coerce")
p_246["is_male"] = (p_246["gender / sex"].astype(str).str.lower() == "male").astype(int)
p_246_prim = p_246[(p_246["visit"] == "RSV visit") & (p_246[sev_col_246].isin(["2 - Mild", "4 - Severe"]))].copy()
y_246_prim = (p_246_prim[sev_col_246] == "4 - Severe").astype(int).to_numpy()

# Load TRUE Stage 14 OOF discovery predictions (fixes R2 in-sample discovery leak!)
oof_246_df = pd.read_csv(OUT14 / "GSE246622_oof_predictions.csv").set_index("GSM").loc[p_246_prim.index]
oof_logit_246 = oof_246_df["OOF_Logit"].to_numpy(dtype=np.float64)
oof_prob_246 = oof_246_df["OOF_Prob"].to_numpy(dtype=np.float64)

# Load All-Comer n=257 frozen sensitivity spec
allcomer_spec = json.loads((OUT14 / "allcomer_n257_model_spec.json").read_text(encoding="utf-8"))
ALLCOMER_INTERCEPT = float(allcomer_spec["intercept"])
ALLCOMER_COEFS = np.array([allcomer_spec["coefficients_standardized"][g] for g in PANEL_GENES], dtype=np.float64)

PUBLISHED_BASELINES = {
    "Prior_CD79A_GADD45A": ["CD79A", "GADD45A"],
    "Prior_TCN2_LY6E": ["TCN2", "LY6E"],
    "Prior_IFI27_only": ["IFI27"],
    "Prior_TypeI_IFN_4gene": ["IFI27", "IFI44", "IFITM3", "ISG15"],
    "Prior_OLFM4_only": ["OLFM4"],
}
frozen_baselines = {}
for bname, bgenes in PUBLISHED_BASELINES.items():
    Xb = e_246.loc[bgenes, p_246_prim.index].T.to_numpy(dtype=np.float64)
    sc_b = StandardScaler().fit(Xb)
    clf_b = LogisticRegression(
        l1_ratio=0.0, solver="lbfgs", C=0.25, class_weight="balanced", max_iter=2000, random_state=SEED
    ).fit(sc_b.transform(Xb), y_246_prim)
    frozen_baselines[bname] = {
        "genes": bgenes,
        "coefs": clf_b.coef_.ravel(),
        "intercept": float(clf_b.intercept_[0]),
    }

# Load all 7 external GEO cohorts
e_188, p_188 = load_cohort("GSE188427")
e_105, p_105 = load_cohort("GSE105450")
e_770, p_770 = load_cohort("GSE77087")
e_389a, p_389a = load_cohort("GSE38900-GPL6884")
e_389b, p_389b = load_cohort("GSE38900-GPL10558")
e_977b, p_977b = load_cohort("GSE97741")
e_977n, p_977n = load_cohort("GSE97742")
e_696, p_696 = load_cohort("GSE69606")

# ==============================================================================
# COHORT DEMOGRAPHICS & UNIQUE PARTICIPANT AUDIT (S1 / R9)
# ==============================================================================
p188_subj = p_188["title"].str.split("_").str[0]
p696_subj = p_696["title"].str.replace(r"^(acute|recovery)-", "", regex=True)
demo_rows = [
    {
        "Cohort": "GSE246622", "Total_Samples": len(p_246),
        "Unique_Participants_Note": "533 samples (56 healthy, 266 acute [257 graded + 9 ungraded], 211 convalescence; subject-level linkage IDs not publicly released in GEO)",
        "Female_Count_Pct": f"{int((p_246['gender / sex'].astype(str).str.lower()=='female').sum())}/{len(p_246)} ({100.0*(p_246['gender / sex'].astype(str).str.lower()=='female').mean():.1f}%)",
        "Acute_Female_Count_Pct": f"{int((p_246_prim['gender / sex'].astype(str).str.lower()=='female').sum())}/{len(p_246_prim)} primary ({int(((p_246['visit']=='RSV visit')&(p_246[sev_col_246].isin(['2 - Mild','3 - Moderate','4 - Severe']))&(p_246['gender / sex'].astype(str).str.lower()=='female')).sum())}/257 all graded acute)",
        "Race_Ancestry_Metadata": "Not reported in GEO",
    },
    {
        "Cohort": "GSE188427", "Total_Samples": len(p_188),
        "Unique_Participants_Note": f"{p188_subj.nunique()} unique participants (IN={p188_subj[p_188['arm']=='IN'].nunique()}, OUT={p188_subj[p_188['arm']=='OUT'].nunique()}, HC={p188_subj[p_188['arm']=='HC'].nunique()})",
        "Female_Count_Pct": "Not reported in GEO",
        "Acute_Female_Count_Pct": "Not reported in GEO",
        "Race_Ancestry_Metadata": "Not reported in GEO",
    },
    {
        "Cohort": "GSE105450", "Total_Samples": len(p_105),
        "Unique_Participants_Note": f"{len(p_105)} unique cross-sectional children",
        "Female_Count_Pct": f"{int((p_105['gender'].astype(str).str.lower()=='female').sum())}/{len(p_105)} ({100.0*(p_105['gender'].astype(str).str.lower()=='female').mean():.1f}%)",
        "Acute_Female_Count_Pct": f"{int((p_105[p_105['condition'].isin(['RSV Inpatient','RSV Outpatient'])]['gender'].astype(str).str.lower()=='female').sum())}/89 ({100.0*(p_105[p_105['condition'].isin(['RSV Inpatient','RSV Outpatient'])]['gender'].astype(str).str.lower()=='female').mean():.1f}%)",
        "Race_Ancestry_Metadata": "; ".join(f"{k}:{v}" for k, v in p_105["race"].value_counts().items()),
    },
    {
        "Cohort": "GSE77087", "Total_Samples": len(p_770),
        "Unique_Participants_Note": f"{len(p_770)} unique cross-sectional children",
        "Female_Count_Pct": f"{int((p_770['Sex'].astype(str).str.lower()=='female').sum())}/{len(p_770)} ({100.0*(p_770['Sex'].astype(str).str.lower()=='female').mean():.1f}%)",
        "Acute_Female_Count_Pct": f"{int((p_770[p_770['group'].isin(['Inpatient','Outpatient'])]['Sex'].astype(str).str.lower()=='female').sum())}/81 ({100.0*(p_770[p_770['group'].isin(['Inpatient','Outpatient'])]['Sex'].astype(str).str.lower()=='female').mean():.1f}%)",
        "Race_Ancestry_Metadata": "; ".join(f"{k}:{v}" for k, v in p_770["race"].value_counts().items()),
    },
    {
        "Cohort": "GSE38900 (2 platforms)", "Total_Samples": len(p_389a) + len(p_389b),
        "Unique_Participants_Note": f"241 samples (GPL6884 n=205 incl. 21 follow-up; GPL10558 n=36 cross-sectional)",
        "Female_Count_Pct": f"{int((p_389a['gender'].astype(str).str.lower()=='female').sum() + (p_389b['gender'].astype(str).str.lower()=='female').sum())}/{len(p_389a)+len(p_389b)}",
        "Acute_Female_Count_Pct": "Available in GEO",
        "Race_Ancestry_Metadata": "Not reported in GEO",
    },
    {
        "Cohort": "GSE97741 / GSE97742", "Total_Samples": len(p_977b) + len(p_977n),
        "Unique_Participants_Note": "83 unique hospitalized Vietnamese children (paired acute + discharge whole blood & paired NP swabs; 332 total profiles)",
        "Female_Count_Pct": f"{int((p_977b.iloc[0::2]['Sex'].astype(str).str.lower()=='f').sum())}/83 ({100.0*(p_977b.iloc[0::2]['Sex'].astype(str).str.lower()=='f').mean():.1f}%)",
        "Acute_Female_Count_Pct": f"{int((p_977b.iloc[0::2]['Sex'].astype(str).str.lower()=='f').sum())}/83",
        "Race_Ancestry_Metadata": "Vietnamese pediatric cohort (Ho Chi Minh City)",
    },
    {
        "Cohort": "GSE69606", "Total_Samples": len(p_696),
        "Unique_Participants_Note": f"{p696_subj.nunique()} unique Dutch infants (9 mild acute, 11 moderate [9 acute + 9 recovery], 8 severe paired acute+recovery)",
        "Female_Count_Pct": "Not reported in GEO",
        "Acute_Female_Count_Pct": "Not reported in GEO",
        "Race_Ancestry_Metadata": "Not reported in GEO (Netherlands)",
    },
]
pd.DataFrame(demo_rows).to_csv(OUT15 / "Cohort_Unique_Participants_and_Demographics.csv", index=False, encoding="utf-8-sig")

# ==============================================================================
# DIMENSION 1: Cross-Platform External Whole-Blood Severity/Hospitalization Validation
# ==============================================================================
print("\n=== DIMENSION 1: Cross-Platform Whole-Blood External Severity/Hospitalization Validation ===")
p_188_d1 = p_188[(p_188["day"] == "Day 1") & (p_188["arm"].isin(["IN", "OUT"]))].copy()
y_188 = (p_188_d1["arm"] == "IN").astype(int).to_numpy()

p_105_ac = p_105[p_105["condition"].isin(["RSV Inpatient", "RSV Outpatient"])].copy()
y_105 = (p_105_ac["condition"] == "RSV Inpatient").astype(int).to_numpy()

p_770_ac = p_770[p_770["group"].isin(["Inpatient", "Outpatient"])].copy()
y_770 = (p_770_ac["group"] == "Inpatient").astype(int).to_numpy()
p_770_b15 = p_770_ac[p_770_ac["batch"] == 2015].copy()
y_770_b15 = (p_770_b15["group"] == "Inpatient").astype(int).to_numpy()

dim1_tasks = [
    ("GSE188427_Day1_IN_vs_OUT", "Affymetrix (GPL25336)", e_188, p_188_d1.index.tolist(), y_188, p_188_d1.index.tolist()),
    ("GSE105450_IN_vs_OUT", "Illumina (GPL10558, Unsupervised Batch)", e_105, p_105_ac.index.tolist(), y_105, p_105_ac.index.tolist()),
    ("GSE77087_Full_IN_vs_OUT", "Illumina (GPL10558, Uncorrected Mixed Batch)", e_770, p_770_ac.index.tolist(), y_770, p_770_ac.index.tolist()),
    ("GSE77087_Batch2015_Sensitivity", "Illumina (GPL10558, Uncorrected Batch 2015 Only)", e_770, p_770_b15.index.tolist(), y_770_b15, p_770_b15.index.tolist()),
]

dim1_rows = []
head2head_rows = []
cal_rows = []
cohort_free_rows = []
sens_model_rows = []
nlr_rows = []
ext_roc_store = {}
ext_prob_store = {}
ext_logit_store = {}

# Add Discovery OOF to calibration audit first
cal_246 = compute_calibration_audit(y_246_prim, oof_logit_246)
cal_246.update({"cohort_task": "GSE246622_Discovery_OOF", "n_total": len(y_246_prim), "n_case": int(y_246_prim.sum()), "n_ctrl": int((1 - y_246_prim).sum())})
cal_rows.append(cal_246)

# Discovery single-sample cohort-free score
cf_246 = score_single_sample_cohort_free(e_246, p_246_prim.index.tolist())
cf_a246, cf_lo246, cf_hi246 = bootstrap_auc_ci(y_246_prim, cf_246)
diff_cf246, dlo246, dhi246, pcf246 = bootstrap_auc_diff(y_246_prim, cf_246, oof_prob_246)
cohort_free_rows.append({
    "cohort_task": "GSE246622_Discovery (vs OOF)", "n_total": len(y_246_prim), "n_case": int(y_246_prim.sum()),
    "ZScore_Frozen_AUC": round(float(roc_auc_score(y_246_prim, oof_prob_246)), 4),
    "CohortFree_Raw_AUC": round(cf_a246, 4), "CohortFree_CI95": f"[{cf_lo246:.4f}, {cf_hi246:.4f}]",
    "Delta_AUC_CF_minus_Z": round(diff_cf246, 4), "Delta_CI95": f"[{dlo246:+.4f}, {dhi246:+.4f}]", "p_paired_bootstrap": round(pcf246, 4),
})

for cname, plat, edf, sids, y_true, ref_ids in dim1_tasks:
    logit_our, prob_our, n_av = score_frozen_linear(edf, sids, PANEL_GENES, COEFS, INTERCEPT, ref_sample_ids=ref_ids)
    auc_o, lo_o, hi_o = bootstrap_auc_ci(y_true, prob_our)
    ap_o = float(average_precision_score(y_true, prob_our))
    br_o = float(brier_score_loss(y_true, prob_our))
    fpr_o, tpr_o, _ = roc_curve(y_true, prob_our)
    ext_roc_store[cname] = (fpr_o, tpr_o, auc_o, lo_o, hi_o)
    ext_prob_store[cname] = (y_true, prob_our)
    ext_logit_store[cname] = logit_our

    # Calibration & Recalibration audit
    cal_c = compute_calibration_audit(y_true, logit_our)
    cal_c.update({"cohort_task": cname, "n_total": len(y_true), "n_case": int(y_true.sum()), "n_ctrl": int((1 - y_true).sum())})
    cal_rows.append(cal_c)

    # Single-sample cohort-free score audit
    cf_s = score_single_sample_cohort_free(edf, sids)
    cf_a, cf_lo, cf_hi = bootstrap_auc_ci(y_true, cf_s)
    dcf, dlo, dhi, pcf = bootstrap_auc_diff(y_true, cf_s, prob_our)
    cohort_free_rows.append({
        "cohort_task": cname, "n_total": len(y_true), "n_case": int(y_true.sum()),
        "ZScore_Frozen_AUC": round(auc_o, 4),
        "CohortFree_Raw_AUC": round(cf_a, 4), "CohortFree_CI95": f"[{cf_lo:.4f}, {cf_hi:.4f}]",
        "Delta_AUC_CF_minus_Z": round(dcf, 4), "Delta_CI95": f"[{dlo:+.4f}, {dhi:+.4f}]", "p_paired_bootstrap": round(pcf, 4),
    })

    # All-Comer n=257 frozen model sensitivity
    _, prob_ac257, _ = score_frozen_linear(edf, sids, PANEL_GENES, ALLCOMER_COEFS, ALLCOMER_INTERCEPT, ref_sample_ids=ref_ids)
    a_ac, lo_ac, hi_ac = bootstrap_auc_ci(y_true, prob_ac257)
    dac, dlo_ac, dhi_ac, pac = bootstrap_auc_diff(y_true, prob_ac257, prob_our)
    sens_model_rows.append({
        "cohort_task": cname, "Sensitivity_Variant": "AllComer_n257_Frozen_7Gene",
        "Baseline_7Gene_AUC": round(auc_o, 4), "Variant_AUC": round(a_ac, 4), "Variant_CI95": f"[{lo_ac:.4f}, {hi_ac:.4f}]",
        "Delta_AUC_Variant_minus_Primary": round(dac, 4), "Delta_CI95": f"[{dlo_ac:+.4f}, {dhi_ac:+.4f}]", "p_paired_bootstrap": round(pac, 4),
    })

    # Leave-One-Gene-Out ablation (especially drop RTN3!)
    for drop_g in PANEL_GENES:
        keep_mask = [g != drop_g for g in PANEL_GENES]
        keep_g = [g for g, ok in zip(PANEL_GENES, keep_mask) if ok]
        keep_c = COEFS[np.array(keep_mask, dtype=bool)]
        _, prob_drop, _ = score_frozen_linear(edf, sids, keep_g, keep_c, INTERCEPT, ref_sample_ids=ref_ids)
        a_dr, lo_dr, hi_dr = bootstrap_auc_ci(y_true, prob_drop)
        ddr, dlo_dr, dhi_dr, pdr = bootstrap_auc_diff(y_true, prob_drop, prob_our)
        sens_model_rows.append({
            "cohort_task": cname, "Sensitivity_Variant": f"Drop_{drop_g}_6Gene",
            "Baseline_7Gene_AUC": round(auc_o, 4), "Variant_AUC": round(a_dr, 4), "Variant_CI95": f"[{lo_dr:.4f}, {hi_dr:.4f}]",
            "Delta_AUC_Variant_minus_Primary": round(ddr, 4), "Delta_CI95": f"[{dlo_dr:+.4f}, {dhi_dr:+.4f}]", "p_paired_bootstrap": round(pdr, 4),
        })

    # Inferred Bulk NLR deconvolution sensitivity
    nlr_s = score_inferred_nlr(edf, sids)
    a_nlr, lo_nlr, hi_nlr = bootstrap_auc_ci(y_true, nlr_s)
    dnlr, dlo_nlr, dhi_nlr, pnlr = bootstrap_auc_diff(y_true, prob_our, nlr_s)
    lg_sd_c = (logit_our - logit_our.mean()) / (logit_our.std() + 1e-8)
    nlr_sd_c = (nlr_s - nlr_s.mean()) / (nlr_s.std() + 1e-8)
    corr_nlr = float(stats.spearmanr(logit_our, nlr_s).statistic)
    try:
        fit_nlr = sm.Logit(y_true, sm.add_constant(pd.DataFrame({"Score_7Gene": lg_sd_c, "Inferred_NLR": nlr_sd_c}))).fit(disp=False)
        b_n = float(fit_nlr.params["Score_7Gene"]); se_n = float(fit_nlr.bse["Score_7Gene"]); p_n = float(fit_nlr.pvalues["Score_7Gene"])
        or_n, or_lo, or_hi = float(np.exp(b_n)), float(np.exp(b_n - 1.96 * se_n)), float(np.exp(b_n + 1.96 * se_n))
    except Exception:
        or_n, or_lo, or_hi, p_n = np.nan, np.nan, np.nan, np.nan
    nlr_rows.append({
        "cohort_task": cname, "n_total": len(y_true), "Spearman_r_7Gene_vs_NLR": round(corr_nlr, 4),
        "AUC_7Gene": round(auc_o, 4), "AUC_Inferred_NLR": round(a_nlr, 4), "NLR_CI95": f"[{lo_nlr:.4f}, {hi_nlr:.4f}]",
        "Delta_AUC_7Gene_minus_NLR": round(dnlr, 4), "Delta_CI95": f"[{dlo_nlr:+.4f}, {dhi_nlr:+.4f}]", "p_AUC_diff": round(pnlr, 4),
        "NLR_Adjusted_OR_perSD": round(or_n, 3) if not np.isnan(or_n) else np.nan,
        "NLR_Adj_OR_CI95": f"[{or_lo:.3f}, {or_hi:.3f}]" if not np.isnan(or_n) else "NA",
        "NLR_Adj_p": p_n,
    })

    dim1_rows.append({
        "cohort_task": cname, "platform": plat, "n_total": len(y_true),
        "n_case_severe_or_IN": int(y_true.sum()), "n_ctrl_mild_or_OUT": int((1 - y_true).sum()),
        "panel_coverage": f"{n_av}/{len(PANEL_GENES)}",
        "model_name": "Frozen_7Gene_Panel (Ours)",
        "ROC_AUC": round(auc_o, 4), "AUC_CI95": f"[{lo_o:.4f}, {hi_o:.4f}]",
        "PR_AUC": round(ap_o, 4), "Brier_Score": round(br_o, 4),
        "delta_AUC_Ours_minus_Comp": 0.0, "delta_AUC_CI95": "[0.0000, 0.0000]",
        "p_paired_bootstrap_vs_Ours": np.nan,
    })

    for bname, bspec in frozen_baselines.items():
        _, prob_b, nb_av = score_frozen_linear(edf, sids, bspec["genes"], bspec["coefs"], bspec["intercept"], ref_sample_ids=ref_ids)
        auc_b, lo_b, hi_b = bootstrap_auc_ci(y_true, prob_b)
        ap_b = float(average_precision_score(y_true, prob_b))
        br_b = float(brier_score_loss(y_true, prob_b))
        diff_auc, dlo_b, dhi_b, p_diff = bootstrap_auc_diff(y_true, prob_our, prob_b)
        head2head_rows.append({
            "cohort_task": cname, "platform": plat, "n_total": len(y_true),
            "n_case_severe_or_IN": int(y_true.sum()), "n_ctrl_mild_or_OUT": int((1 - y_true).sum()),
            "panel_coverage": f"{nb_av}/{len(bspec['genes'])}",
            "model_name": bname,
            "ROC_AUC": round(auc_b, 4), "AUC_CI95": f"[{lo_b:.4f}, {hi_b:.4f}]",
            "PR_AUC": round(ap_b, 4), "Brier_Score": round(br_b, 4),
            "delta_AUC_Ours_minus_Comp": round(diff_auc, 4),
            "delta_AUC_CI95": f"[{dlo_b:+.4f}, {dhi_b:+.4f}]",
            "p_paired_bootstrap_vs_Ours": float(p_diff),
        })

# Also add Discovery OOF to NLR audit
nlr_246 = score_inferred_nlr(e_246, p_246_prim.index.tolist())
a_nlr246, lo_nlr246, hi_nlr246 = bootstrap_auc_ci(y_246_prim, nlr_246)
dnlr246, dlo_nlr246, dhi_nlr246, pnlr246 = bootstrap_auc_diff(y_246_prim, oof_prob_246, nlr_246)
fit_nlr246 = sm.Logit(y_246_prim, sm.add_constant(pd.DataFrame({
    "Score_7Gene": (oof_logit_246 - oof_logit_246.mean()) / (oof_logit_246.std() + 1e-8),
    "Inferred_NLR": (nlr_246 - nlr_246.mean()) / (nlr_246.std() + 1e-8),
}))).fit(disp=False)
b_n2 = float(fit_nlr246.params["Score_7Gene"]); se_n2 = float(fit_nlr246.bse["Score_7Gene"]); p_n2 = float(fit_nlr246.pvalues["Score_7Gene"])
nlr_rows.insert(0, {
    "cohort_task": "GSE246622_Discovery_OOF", "n_total": len(y_246_prim),
    "Spearman_r_7Gene_vs_NLR": round(float(stats.spearmanr(oof_logit_246, nlr_246).statistic), 4),
    "AUC_7Gene": round(float(roc_auc_score(y_246_prim, oof_prob_246)), 4),
    "AUC_Inferred_NLR": round(a_nlr246, 4), "NLR_CI95": f"[{lo_nlr246:.4f}, {hi_nlr246:.4f}]",
    "Delta_AUC_7Gene_minus_NLR": round(dnlr246, 4), "Delta_CI95": f"[{dlo_nlr246:+.4f}, {dhi_nlr246:+.4f}]", "p_AUC_diff": round(pnlr246, 4),
    "NLR_Adjusted_OR_perSD": round(float(np.exp(b_n2)), 3),
    "NLR_Adj_OR_CI95": f"[{np.exp(b_n2 - 1.96 * se_n2):.3f}, {np.exp(b_n2 + 1.96 * se_n2):.3f}]",
    "NLR_Adj_p": p_n2,
})

dim1_all_df = pd.concat([pd.DataFrame(dim1_rows), pd.DataFrame(head2head_rows)], ignore_index=True)
dim1_all_df.to_csv(OUT15 / "Dim1_External_Severity_Head2Head_Validation.csv", index=False, encoding="utf-8-sig")
cal_df = pd.DataFrame(cal_rows)
cal_df.to_csv(OUT15 / "Dim1_Calibration_and_Recalibration_Audit.csv", index=False, encoding="utf-8-sig")
cf_df = pd.DataFrame(cohort_free_rows)
cf_df.to_csv(OUT15 / "Dim1_SingleSample_CohortFree_Sensitivity.csv", index=False, encoding="utf-8-sig")
sens_mod_df = pd.DataFrame(sens_model_rows)
sens_mod_df.to_csv(OUT15 / "Dim1_AllComer_and_GeneAblation_Sensitivity.csv", index=False, encoding="utf-8-sig")
nlr_df = pd.DataFrame(nlr_rows)
nlr_df.to_csv(OUT15 / "Dim2_Inferred_NLR_Deconvolution_Sensitivity.csv", index=False, encoding="utf-8-sig")

print(dim1_all_df[["cohort_task", "model_name", "n_total", "ROC_AUC", "AUC_CI95", "delta_AUC_Ours_minus_Comp", "delta_AUC_CI95", "p_paired_bootstrap_vs_Ours"]].to_string(index=False))
print("\n=== Calibration & Recalibration Audit ===")
print(cal_df[["cohort_task", "Prevalence", "Null_Brier", "Raw_Brier", "Raw_BSS", "CITL", "Cal_Slope", "Recal_Brier", "Recal_BSS", "DCA_Raw_Superior_Range", "DCA_Recal_Superior_Range"]].to_string(index=False))
print("\n=== Single-Sample Cohort-Free Raw Score Sensitivity ===")
print(cf_df.to_string(index=False))
print("\n=== Inferred Bulk NLR Deconvolution Sensitivity ===")
print(nlr_df[["cohort_task", "Spearman_r_7Gene_vs_NLR", "AUC_7Gene", "AUC_Inferred_NLR", "Delta_AUC_7Gene_minus_NLR", "p_AUC_diff", "NLR_Adjusted_OR_perSD", "NLR_Adj_OR_CI95", "NLR_Adj_p"]].to_string(index=False))

# Check single-gene expression direction consistency across Discovery + 3 External Whole-Blood Cohorts + PBMC
print("\n=== Single-Gene Direction Consistency of 7 Locked Panel Genes ===")
gene_dir_rows = []
for g in PANEL_GENES:
    row_g = {"GeneSymbol": g, "Frozen_Coef": round(float(spec["coefficients_standardized"][g]), 4)}
    v1 = e_246.loc[g, p_246_prim.index[y_246_prim == 1]]
    v0 = e_246.loc[g, p_246_prim.index[y_246_prim == 0]]
    row_g["GSE246622_dZ"] = round(float((v1.mean() - v0.mean()) / (e_246.loc[g, p_246_prim.index].std() + 1e-8)), 3)
    for cname, _, edf, sids, y_true, _ in dim1_tasks[:3]:
        s_ser = edf.loc[g, sids]
        v1 = s_ser.iloc[y_true == 1]; v0 = s_ser.iloc[y_true == 0]
        row_g[f"{cname.split('_')[0]}_dZ"] = round(float((v1.mean() - v0.mean()) / (s_ser.std() + 1e-8)), 3)
    p_696_ac = p_696[p_696["acute or recovery"] == "acute"]
    if g in e_696.index:
        s_p = e_696.loc[g, p_696_ac.index]
        v1 = s_p[p_696_ac["disease"] == "severe"]; v0 = s_p[p_696_ac["disease"] == "mild"]
        row_g["GSE69606_PBMC_dZ"] = round(float((v1.mean() - v0.mean()) / (s_p.std() + 1e-8)), 3)
    else:
        row_g["GSE69606_PBMC_dZ"] = np.nan
    gene_dir_rows.append(row_g)
gene_dir_df = pd.DataFrame(gene_dir_rows)
gene_dir_df.to_csv(OUT15 / "Panel_7Genes_CrossCohort_Direction_Consistency.csv", index=False, encoding="utf-8-sig")
print(gene_dir_df.to_string(index=False))

# Count exact concordance across 35 gene-cohort cells
dz_cols_chk = ["GSE246622_dZ", "GSE188427_dZ", "GSE105450_dZ", "GSE77087_dZ", "GSE69606_PBMC_dZ"]
n_conc = 0
for idx_g, g in enumerate(PANEL_GENES):
    sgn = np.sign(COEFS[idx_g])
    for col in dz_cols_chk:
        if np.sign(gene_dir_df.loc[idx_g, col]) == sgn:
            n_conc += 1
print(f"Exact directional concordance across 35 gene-cohort cells: {n_conc}/35 ({100.0 * n_conc / 35.0:.1f}%)")

# ==============================================================================
# DIMENSION 2: Age Stratification, SAGER Sex Stratification, Multivariable OR & Incremental Value
# ==============================================================================
print("\n=== DIMENSION 2: Age/Sex Stratification, Multivariable OR & Incremental Value over Age+Sex ===")
age_strat_rows = []
sex_strat_rows = []
mv_rows = []
incr_rows = []

# Note: GSE246622 strictly uses TRUE Stage 14 OOF logits & probabilities (R2 leak fix!)
age_cohorts = [
    ("GSE246622 (Discovery OOF)", p_246_prim["age_days"].to_numpy() / 30.4375, p_246_prim["is_male"].to_numpy(), y_246_prim, oof_logit_246, oof_prob_246),
    ("GSE105450 (External)", pd.to_numeric(p_105_ac["age (mos)"], errors="coerce").to_numpy(), (p_105_ac["gender"].astype(str).str.lower() == "male").astype(int).to_numpy(), y_105, ext_logit_store["GSE105450_IN_vs_OUT"], ext_prob_store["GSE105450_IN_vs_OUT"][1]),
    ("GSE77087 (External)", pd.to_numeric(p_770_ac["age (mos)"], errors="coerce").to_numpy(), (p_770_ac["Sex"].astype(str).str.lower() == "male").astype(int).to_numpy(), y_770, ext_logit_store["GSE77087_Full_IN_vs_OUT"], ext_prob_store["GSE77087_Full_IN_vs_OUT"][1]),
]

for cname, age_m, male_v, y_v, lg_v, pr_v in age_cohorts:
    valid = ~np.isnan(age_m)
    age_m_v, male_vv, y_vv, lg_vv, pr_vv = age_m[valid], male_v[valid], y_v[valid], lg_v[valid], pr_v[valid]
    log_age_v = np.log1p(np.maximum(age_m_v, 0.0))
    lg_sd = (lg_vv - lg_vv.mean()) / (lg_vv.std() + 1e-8)

    X_base = sm.add_constant(pd.DataFrame({"Log_Age_Months": log_age_v, "Male_Sex": male_vv}))
    X_full = sm.add_constant(pd.DataFrame({"Host_7Gene_Score_perSD": lg_sd, "Log_Age_Months": log_age_v, "Male_Sex": male_vv}))
    fit_base = sm.Logit(y_vv, X_base).fit(disp=False)
    fit_full = sm.Logit(y_vv, X_full).fit(disp=False)

    # Likelihood-ratio test & 5x5 CV OOF AUC incremental comparison
    lrt_stat = float(2.0 * (fit_full.llf - fit_base.llf))
    lrt_p = float(stats.chi2.sf(max(lrt_stat, 0.0), df=1))
    rskf_inc = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    Xb_np = np.column_stack([log_age_v, male_vv])
    Xf_np = np.column_stack([log_age_v, male_vv, lg_sd])
    ob_s = np.zeros(len(y_vv)); of_s = np.zeros(len(y_vv)); oc_s = np.zeros(len(y_vv))
    for tr_i, va_i in rskf_inc.split(Xb_np, y_vv):
        mb = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED))]).fit(Xb_np[tr_i], y_vv[tr_i])
        mf = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED))]).fit(Xf_np[tr_i], y_vv[tr_i])
        ob_s[va_i] += mb.predict_proba(Xb_np[va_i])[:, 1]
        of_s[va_i] += mf.predict_proba(Xf_np[va_i])[:, 1]
        oc_s[va_i] += 1.0
    p_base_cv = ob_s / oc_s
    p_full_cv = of_s / oc_s
    ab, ab_lo, ab_hi = bootstrap_auc_ci(y_vv, p_base_cv)
    af, af_lo, af_hi = bootstrap_auc_ci(y_vv, p_full_cv)
    d_inc, d_lo, d_hi, p_inc = bootstrap_auc_diff(y_vv, p_full_cv, p_base_cv)
    incr_rows.append({
        "Cohort": cname, "n": int(len(y_vv)),
        "AUC_AgeSex_CV": round(ab, 4), "AgeSex_CI95": f"[{ab_lo:.4f}, {ab_hi:.4f}]",
        "AUC_AgeSex_Plus_7Gene_CV": round(af, 4), "Full_CI95": f"[{af_lo:.4f}, {af_hi:.4f}]",
        "Delta_AUC": round(d_inc, 4), "Delta_CI95": f"[{d_lo:+.4f}, {d_hi:+.4f}]",
        "p_AUC_diff": round(p_inc, 4), "LRT_Chi2": round(lrt_stat, 2), "LRT_p": lrt_p,
    })

    for var_n in ["Host_7Gene_Score_perSD", "Log_Age_Months", "Male_Sex"]:
        b = float(fit_full.params[var_n])
        se = float(fit_full.bse[var_n])
        p_val = float(fit_full.pvalues[var_n])
        mv_rows.append({
            "Cohort": cname, "Variable": var_n, "n": int(len(y_vv)),
            "Beta": round(b, 4), "SE": round(se, 4),
            "Adj_OR": round(float(np.exp(b)), 3),
            "CI95_Low": round(float(np.exp(b - 1.96 * se)), 3),
            "CI95_High": round(float(np.exp(b + 1.96 * se)), 3),
            "p_value": p_val,
        })

    # Age strata
    for s_lbl, m_cond in [("<3 months", age_m_v < 3.0), ("3-6 months", (age_m_v >= 3.0) & (age_m_v < 6.0)), (">=6 months", age_m_v >= 6.0)]:
        if m_cond.sum() >= 6 and len(np.unique(y_vv[m_cond])) == 2:
            a_s, lo_s, hi_s = bootstrap_auc_ci(y_vv[m_cond], pr_vv[m_cond])
            age_strat_rows.append({
                "Cohort": cname, "Age_Stratum": s_lbl, "n": int(m_cond.sum()),
                "n_case": int(y_vv[m_cond].sum()), "n_ctrl": int((1 - y_vv[m_cond]).sum()),
                "ROC_AUC": round(a_s, 4), "AUC_CI95": f"[{lo_s:.4f}, {hi_s:.4f}]",
            })

    # SAGER Sex strata
    for sx_lbl, sx_cond in [("Female", male_vv == 0), ("Male", male_vv == 1)]:
        if sx_cond.sum() >= 6 and len(np.unique(y_vv[sx_cond])) == 2:
            a_sx, lo_sx, hi_sx = bootstrap_auc_ci(y_vv[sx_cond], pr_vv[sx_cond])
            sex_strat_rows.append({
                "Cohort": cname, "Sex": sx_lbl, "n": int(sx_cond.sum()),
                "n_case": int(y_vv[sx_cond].sum()), "n_ctrl": int((1 - y_vv[sx_cond]).sum()),
                "ROC_AUC": round(a_sx, 4), "AUC_CI95": f"[{lo_sx:.4f}, {hi_sx:.4f}]",
            })

mv_df = pd.DataFrame(mv_rows)
age_strat_df = pd.DataFrame(age_strat_rows)
sex_strat_df = pd.DataFrame(sex_strat_rows)
incr_df = pd.DataFrame(incr_rows)
mv_df.to_csv(OUT15 / "Dim2_Multivariable_AgeSex_Adjusted_OR.csv", index=False, encoding="utf-8-sig")
age_strat_df.to_csv(OUT15 / "Dim2_Age_Stratified_AUC.csv", index=False, encoding="utf-8-sig")
sex_strat_df.to_csv(OUT15 / "Dim2_SAGER_Sex_Stratified_AUC.csv", index=False, encoding="utf-8-sig")
incr_df.to_csv(OUT15 / "Dim2_Incremental_Value_Over_AgeSex.csv", index=False, encoding="utf-8-sig")

print("\nMultivariable Age/Sex-Adjusted Logistic Regression (OR per 1-SD 7-Gene Risk Score; Discovery=OOF):")
print(mv_df[mv_df["Variable"] == "Host_7Gene_Score_perSD"][["Cohort", "n", "Adj_OR", "CI95_Low", "CI95_High", "p_value"]].to_string(index=False))
print("\nIncremental Value over Age + Sex:")
print(incr_df.to_string(index=False))
print("\nAge-Stratified ROC-AUC:")
print(age_strat_df.to_string(index=False))
print("\nSAGER Sex-Stratified ROC-AUC:")
print(sex_strat_df.to_string(index=False))

# ==============================================================================
# DIMENSION 3: Longitudinal Acute-to-Recovery Trajectory (with Exact Paired Wilcoxon!)
# ==============================================================================
print("\n=== DIMENSION 3: Longitudinal Acute-to-Recovery Trajectory (Mann-Whitney + Paired Wilcoxon) ===")
long_rows = []

# 3A: GSE246622 (Healthy vs Acute Mild/Mod/Sev vs Convalescence)
p_246_all = p_246[p_246["visit"].isin(["Healthy", "RSV visit", "RSV convalescence visit"])].copy()
lg_246_all, _, _ = score_frozen_linear(e_246, p_246_all.index.tolist(), PANEL_GENES, COEFS, INTERCEPT, ref_sample_ids=p_246_all.index.tolist())
p_246_all["Risk_Logit"] = lg_246_all
g246_sev = p_246_all.loc[(p_246_all["visit"] == "RSV visit") & (p_246_all[sev_col_246] == "4 - Severe"), "Risk_Logit"].to_numpy()
g246_conv = p_246_all.loc[p_246_all["visit"] == "RSV convalescence visit", "Risk_Logit"].to_numpy()
p_246_rec = float(stats.mannwhitneyu(g246_sev, g246_conv).pvalue)
long_rows.append({
    "Cohort": "GSE246622", "Comparison": f"Acute Severe (n={len(g246_sev)}) vs Convalescence (n={len(g246_conv)})",
    "Mean_Acute": round(float(g246_sev.mean()), 3), "Mean_Recovery": round(float(g246_conv.mean()), 3),
    "p_MannWhitney": p_246_rec, "n_Matched_Pairs": 0, "p_Wilcoxon_Paired": np.nan,
})

# 3B: GSE188427 (Day 1 -> Day 30 -> Day 180 -> Healthy, with exact matched subject pairs!)
lg_188_all, _, _ = score_frozen_linear(e_188, p_188.index.tolist(), PANEL_GENES, COEFS, INTERCEPT, ref_sample_ids=p_188.index.tolist())
p_188["Risk_Logit"] = lg_188_all
p_188["Subject_ID"] = p_188["title"].str.split("_").str[0]
g188_in_d1 = p_188.loc[(p_188["arm"] == "IN") & (p_188["day"] == "Day 1"), "Risk_Logit"].to_numpy()
g188_in_d30 = p_188.loc[(p_188["arm"] == "IN") & (p_188["day"] == "Day 30"), "Risk_Logit"].to_numpy()
g188_in_d180 = p_188.loc[(p_188["arm"] == "IN") & (p_188["day"] == "Day 180"), "Risk_Logit"].to_numpy()
g188_out_d1 = p_188.loc[(p_188["arm"] == "OUT") & (p_188["day"] == "Day 1"), "Risk_Logit"].to_numpy()
g188_out_d30 = p_188.loc[(p_188["arm"] == "OUT") & (p_188["day"] == "Day 30"), "Risk_Logit"].to_numpy()
g188_out_d180 = p_188.loc[(p_188["arm"] == "OUT") & (p_188["day"] == "Day 180"), "Risk_Logit"].to_numpy()
g188_hc = p_188.loc[p_188["arm"] == "HC", "Risk_Logit"].to_numpy()

# Exact matched paired Wilcoxon for GSE188427 IN Day 1 vs Day 30 and Day 1 vs Day 180
s_in_d1 = p_188[(p_188["arm"] == "IN") & (p_188["day"] == "Day 1")].groupby("Subject_ID")["Risk_Logit"].mean()
s_in_d30 = p_188[(p_188["arm"] == "IN") & (p_188["day"] == "Day 30")].groupby("Subject_ID")["Risk_Logit"].mean()
s_in_d180 = p_188[(p_188["arm"] == "IN") & (p_188["day"] == "Day 180")].groupby("Subject_ID")["Risk_Logit"].mean()
pairs_30 = s_in_d1.index.intersection(s_in_d30.index)
pairs_180 = s_in_d1.index.intersection(s_in_d180.index)
pw_188_30 = float(stats.wilcoxon(s_in_d1.loc[pairs_30], s_in_d30.loc[pairs_30]).pvalue)
pw_188_180 = float(stats.wilcoxon(s_in_d1.loc[pairs_180], s_in_d180.loc[pairs_180]).pvalue)

p_188_d1_d30 = float(stats.mannwhitneyu(g188_in_d1, g188_in_d30).pvalue)
p_188_d1_d180 = float(stats.mannwhitneyu(g188_in_d1, g188_in_d180).pvalue)
long_rows.append({
    "Cohort": "GSE188427 (Inpatient)", "Comparison": f"Day 1 (n={len(g188_in_d1)}) vs Day 30 (n={len(g188_in_d30)})",
    "Mean_Acute": round(float(g188_in_d1.mean()), 3), "Mean_Recovery": round(float(g188_in_d30.mean()), 3),
    "p_MannWhitney": p_188_d1_d30, "n_Matched_Pairs": len(pairs_30), "p_Wilcoxon_Paired": pw_188_30,
})
long_rows.append({
    "Cohort": "GSE188427 (Inpatient)", "Comparison": f"Day 1 (n={len(g188_in_d1)}) vs Day 180 (n={len(g188_in_d180)})",
    "Mean_Acute": round(float(g188_in_d1.mean()), 3), "Mean_Recovery": round(float(g188_in_d180.mean()), 3),
    "p_MannWhitney": p_188_d1_d180, "n_Matched_Pairs": len(pairs_180), "p_Wilcoxon_Paired": pw_188_180,
})

# 3C: GSE97741 Vietnam Whole Blood (83 exact consecutive acute/discharge pairs!)
lg_977b, _, _ = score_frozen_linear(e_977b, p_977b.index.tolist(), PANEL_GENES, COEFS, INTERCEPT, ref_sample_ids=p_977b.index.tolist())
p_977b["Risk_Logit"] = lg_977b
p_977b_even = p_977b.iloc[0::2].reset_index()
p_977b_odd = p_977b.iloc[1::2].reset_index()
p_977b_even["virus_grp"] = p_977b_even["source"].str.extract(r"(RSVsi|RSVco|hRV)")[0]
for vgrp, clbl in [("RSVsi", "GSE97741 (Vietnam Blood RSVsi)"), ("RSVco", "GSE97741 (Vietnam Blood RSVco)")]:
    m_v = (p_977b_even["virus_grp"] == vgrp).to_numpy()
    va = p_977b_even.loc[m_v, "Risk_Logit"].to_numpy()
    vd = p_977b_odd.loc[m_v, "Risk_Logit"].to_numpy()
    long_rows.append({
        "Cohort": clbl, "Comparison": f"Acute (n={len(va)}) vs Discharge (n={len(vd)})",
        "Mean_Acute": round(float(va.mean()), 3), "Mean_Recovery": round(float(vd.mean()), 3),
        "p_MannWhitney": float(stats.mannwhitneyu(va, vd).pvalue),
        "n_Matched_Pairs": len(va), "p_Wilcoxon_Paired": float(stats.wilcoxon(va, vd).pvalue),
    })

rsvsi_ac_b = p_977b.loc[p_977b["source"] == "Vietnam whole blood acute RSVsi", "Risk_Logit"].to_numpy()
rsvsi_dc_b = p_977b.loc[p_977b["source"] == "Vietnam whole blood discharge RSVsi", "Risk_Logit"].to_numpy()
rsvco_ac_b = p_977b.loc[p_977b["source"] == "Vietnam whole blood acute RSVco", "Risk_Logit"].to_numpy()
rsvco_dc_b = p_977b.loc[p_977b["source"] == "Vietnam whole blood discharge RSVco", "Risk_Logit"].to_numpy()
hrv_ac_b = p_977b.loc[p_977b["source"] == "Vietnam whole blood acute hRV", "Risk_Logit"].to_numpy()

# 3D: GSE38900-GPL6884 Acute RSV vs 1-2m Follow-up
lg_389a, _, _ = score_frozen_linear(e_389a, p_389a.index.tolist(), PANEL_GENES, COEFS, INTERCEPT, ref_sample_ids=p_389a.index.tolist())
p_389a["Risk_Logit"] = lg_389a
v389_rsv = p_389a.loc[p_389a["source"].isin(["Dallas  Acute RSV", "Finnish Acute RSV"]), "Risk_Logit"].to_numpy()
v389_fu = p_389a.loc[p_389a["source"] == "Dalls RSV 1-2 months follow up", "Risk_Logit"].to_numpy()
v389_hrv = p_389a.loc[p_389a["source"] == "Dallas Acute HRV", "Risk_Logit"].to_numpy()
v389_flu = p_389a.loc[p_389a["source"] == "Dallas Influenza A", "Risk_Logit"].to_numpy()
v389_hc = p_389a.loc[p_389a["source"].isin(["Dallas healthy control", "Finnish healthy control"]), "Risk_Logit"].to_numpy()
p_389_fu = float(stats.mannwhitneyu(v389_rsv, v389_fu).pvalue)
long_rows.append({
    "Cohort": "GSE38900-GPL6884", "Comparison": f"Acute RSV (n={len(v389_rsv)}) vs 1-2m Follow-up (n={len(v389_fu)})",
    "Mean_Acute": round(float(v389_rsv.mean()), 3), "Mean_Recovery": round(float(v389_fu.mean()), 3),
    "p_MannWhitney": p_389_fu, "n_Matched_Pairs": 0, "p_Wilcoxon_Paired": np.nan,
})

long_df = pd.DataFrame(long_rows)
long_df.to_csv(OUT15 / "Dim3_Longitudinal_Recovery_Trajectories.csv", index=False, encoding="utf-8-sig")
print(long_df.to_string(index=False))

# ==============================================================================
# DIMENSION 4: Cross-Virus Specificity (RSV vs HRV vs FluA vs Healthy)
# ==============================================================================
print("\n=== DIMENSION 4: Cross-Virus Specificity ===")
virus_rows = []
for comp_lbl, a_v, b_v in [
    (f"GSE38900-GPL6884: Acute RSV (n={len(v389_rsv)}) vs Healthy (n={len(v389_hc)})", v389_rsv, v389_hc),
    (f"GSE38900-GPL6884: Acute RSV (n={len(v389_rsv)}) vs Acute HRV (n={len(v389_hrv)})", v389_rsv, v389_hrv),
    (f"GSE38900-GPL6884: Acute RSV (n={len(v389_rsv)}) vs Acute FluA (n={len(v389_flu)})", v389_rsv, v389_flu),
    (f"GSE97741 Blood: Acute RSV (si+co, n={len(rsvsi_ac_b)+len(rsvco_ac_b)}) vs Acute hRV (n={len(hrv_ac_b)})", np.concatenate([rsvsi_ac_b, rsvco_ac_b]), hrv_ac_b),
]:
    y_tmp = np.concatenate([np.ones(len(a_v)), np.zeros(len(b_v))])
    s_tmp = np.concatenate([a_v, b_v])
    auc_v, lo_v, hi_v = bootstrap_auc_ci(y_tmp, s_tmp)
    p_v = float(stats.mannwhitneyu(a_v, b_v).pvalue)
    virus_rows.append({
        "Comparison": comp_lbl, "Mean_RSV": round(float(a_v.mean()), 3), "Mean_Comparator": round(float(b_v.mean()), 3),
        "ROC_AUC": round(auc_v, 4), "AUC_CI95": f"[{lo_v:.4f}, {hi_v:.4f}]", "p_MannWhitney": p_v,
    })

lg_389b, _, _ = score_frozen_linear(e_389b, p_389b.index.tolist(), PANEL_GENES, COEFS, INTERCEPT, ref_sample_ids=p_389b.index.tolist())
p_389b["Risk_Logit"] = lg_389b
v389b_rsv = p_389b.loc[p_389b["source"] == "Columbus Acute RSV", "Risk_Logit"].to_numpy()
v389b_hc = p_389b.loc[p_389b["source"] == "Columbus healthy control", "Risk_Logit"].to_numpy()
auc_b3, lo_b3, hi_b3 = bootstrap_auc_ci(np.concatenate([np.ones(len(v389b_rsv)), np.zeros(len(v389b_hc))]), np.concatenate([v389b_rsv, v389b_hc]))
virus_rows.append({
    "Comparison": f"GSE38900-GPL10558: Acute RSV (n={len(v389b_rsv)}) vs Healthy (n={len(v389b_hc)})",
    "Mean_RSV": round(float(v389b_rsv.mean()), 3), "Mean_Comparator": round(float(v389b_hc.mean()), 3),
    "ROC_AUC": round(auc_b3, 4), "AUC_CI95": f"[{lo_b3:.4f}, {hi_b3:.4f}]",
    "p_MannWhitney": float(stats.mannwhitneyu(v389b_rsv, v389b_hc).pvalue),
})
virus_df = pd.DataFrame(virus_rows)
virus_df.to_csv(OUT15 / "Dim4_CrossVirus_Specificity.csv", index=False, encoding="utf-8-sig")
print(virus_df.to_string(index=False))

# ==============================================================================
# DIMENSION 5: Cross-Tissue (Nasopharyngeal GSE97742) & Cross-Cell (PBMC GSE69606)
# ==============================================================================
print("\n=== DIMENSION 5: Cross-Tissue (Nasopharyngeal) & Cross-Cell (PBMC) Validation ===")
cross_rows = []

lg_977n, _, nav_n = score_frozen_linear(e_977n, p_977n.index.tolist(), PANEL_GENES, COEFS, INTERCEPT, ref_sample_ids=p_977n.index.tolist())
p_977n["Risk_Logit"] = lg_977n
p_977n_even = p_977n.iloc[0::2].reset_index()
p_977n_odd = p_977n.iloc[1::2].reset_index()
p_977n_even["virus_grp"] = p_977n_even["source"].str.extract(r"(RSVsi|RSVco|hRV)")[0]

for lbl, mask_v in [
    ("GSE97742 Nasopharyngeal RSVsi: Acute (n=38) vs Discharge (n=38)", (p_977n_even["virus_grp"] == "RSVsi").to_numpy()),
    ("GSE97742 Nasopharyngeal RSVco: Acute (n=15) vs Discharge (n=15)", (p_977n_even["virus_grp"] == "RSVco").to_numpy()),
    ("GSE97742 Nasopharyngeal All RSV (n=53) vs Discharge (n=53)", p_977n_even["virus_grp"].isin(["RSVsi", "RSVco"]).to_numpy()),
]:
    a_v = p_977n_even.loc[mask_v, "Risk_Logit"].to_numpy()
    b_v = p_977n_odd.loc[mask_v, "Risk_Logit"].to_numpy()
    yt = np.concatenate([np.ones(len(a_v)), np.zeros(len(b_v))])
    st = np.concatenate([a_v, b_v])
    a_c, lo_c, hi_c = bootstrap_auc_ci(yt, st)
    cross_rows.append({
        "Cohort_Compartment": lbl, "Panel_Coverage": f"{nav_n}/{len(PANEL_GENES)}",
        "Mean_Group1": round(float(a_v.mean()), 3), "Mean_Group2": round(float(b_v.mean()), 3),
        "ROC_AUC": round(a_c, 4), "AUC_CI95": f"[{lo_c:.4f}, {hi_c:.4f}]",
        "p_MannWhitney": float(stats.mannwhitneyu(a_v, b_v).pvalue),
        "n_Matched_Pairs": len(a_v), "p_Wilcoxon_Paired": float(stats.wilcoxon(a_v, b_v).pvalue),
    })

# Per-gene breakdown of GSE97742 nasopharyngeal swab inversion vs GSE97741 blood (S2!)
rsv_mask_b = p_977b_even["virus_grp"].isin(["RSVsi", "RSVco"]).to_numpy()
rsv_mask_n = p_977n_even["virus_grp"].isin(["RSVsi", "RSVco"]).to_numpy()
np_gene_rows = []
for idx_g, g in enumerate(PANEL_GENES):
    # Blood paired RSV (n=53)
    b_ac = e_977b.loc[g, p_977b_even.loc[rsv_mask_b, "GSM"]].to_numpy(dtype=float)
    b_dc = e_977b.loc[g, p_977b_odd.loc[rsv_mask_b, "GSM"]].to_numpy(dtype=float)
    b_sd = float(e_977b.loc[g].std()) + 1e-8
    # NP swab paired RSV (n=53)
    if g in e_977n.index:
        n_ac = e_977n.loc[g, p_977n_even.loc[rsv_mask_n, "GSM"]].to_numpy(dtype=float)
        n_dc = e_977n.loc[g, p_977n_odd.loc[rsv_mask_n, "GSM"]].to_numpy(dtype=float)
        n_sd = float(e_977n.loc[g].std()) + 1e-8
        np_dz = round(float((n_ac.mean() - n_dc.mean()) / n_sd), 3)
        np_pw = float(stats.wilcoxon(n_ac, n_dc).pvalue)
        np_pres = True
    else:
        np_dz, np_pw, np_pres = np.nan, np.nan, False
    np_gene_rows.append({
        "GeneSymbol": g, "Frozen_Coef": round(float(COEFS[idx_g]), 4),
        "GSE97741_Blood_Ac_vs_DC_dZ": round(float((b_ac.mean() - b_dc.mean()) / b_sd), 3),
        "GSE97741_Blood_Wilcoxon_p": float(stats.wilcoxon(b_ac, b_dc).pvalue),
        "Present_in_GSE97742_NP": np_pres,
        "GSE97742_NP_Ac_vs_DC_dZ": np_dz,
        "GSE97742_NP_Wilcoxon_p": np_pw,
    })
np_gene_df = pd.DataFrame(np_gene_rows)
np_gene_df.to_csv(OUT15 / "Dim5_GSE97742_PerGene_NP_Swab_Breakdown.csv", index=False, encoding="utf-8-sig")
print("\n=== Per-Gene Paired Acute vs Discharge Breakdown: GSE97741 Blood vs GSE97742 NP Swabs (n=53 RSV pairs) ===")
print(np_gene_df.to_string(index=False))

# 5B: GSE69606 PBMC (n=43: Acute Mild=9, Mod=9, Sev=8; Recovery=17, incl. 8 paired Severe acute<->recovery!)
lg_696, _, nav_p = score_frozen_linear(e_696, p_696.index.tolist(), PANEL_GENES, COEFS, INTERCEPT, ref_sample_ids=p_696.index.tolist())
p_696["Risk_Logit"] = lg_696
p_696["Subj"] = p_696["title"].str.replace(r"^(acute|recovery)-", "", regex=True)
p696_ac = p_696[p_696["acute or recovery"] == "acute"].copy()
p696_rec = p_696[p_696["acute or recovery"] == "recovery"].copy()
p696_mild = p696_ac.loc[p696_ac["disease"] == "mild", "Risk_Logit"].to_numpy()
p696_mod = p696_ac.loc[p696_ac["disease"] == "moderate", "Risk_Logit"].to_numpy()
p696_sev = p696_ac.loc[p696_ac["disease"] == "severe", "Risk_Logit"].to_numpy()
p696_r = p696_rec["Risk_Logit"].to_numpy()

# Exact paired Severe acute <-> recovery in GSE69606 (n=8 pairs)
p696_sev_ac_s = p696_ac[p696_ac["disease"] == "severe"].set_index("Subj")["Risk_Logit"]
p696_sev_rc_s = p696_rec[p696_rec["disease"] == "severe"].set_index("Subj")["Risk_Logit"]
p696_pairs = p696_sev_ac_s.index.intersection(p696_sev_rc_s.index)
pw_696_sev = float(stats.wilcoxon(p696_sev_ac_s.loc[p696_pairs], p696_sev_rc_s.loc[p696_pairs]).pvalue)

# Also add PBMC single-sample cohort-free AUC!
p696_sm_idx = p696_ac[p696_ac["disease"].isin(["severe", "mild"])].index.tolist()
y_696_sm = (p696_ac.loc[p696_sm_idx, "disease"] == "severe").astype(int).to_numpy()
cf_696 = score_single_sample_cohort_free(e_696, p696_sm_idx)
cf_a696, cf_lo696, cf_hi696 = bootstrap_auc_ci(y_696_sm, cf_696)
cohort_free_rows.append({
    "cohort_task": "GSE69606_PBMC_Sev_vs_Mild", "n_total": len(y_696_sm), "n_case": int(y_696_sm.sum()),
    "ZScore_Frozen_AUC": round(float(roc_auc_score(y_696_sm, p696_ac.loc[p696_sm_idx, "Risk_Logit"])), 4),
    "CohortFree_Raw_AUC": round(cf_a696, 4), "CohortFree_CI95": f"[{cf_lo696:.4f}, {cf_hi696:.4f}]",
    "Delta_AUC_CF_minus_Z": round(cf_a696 - float(roc_auc_score(y_696_sm, p696_ac.loc[p696_sm_idx, "Risk_Logit"])), 4),
    "Delta_CI95": "NA (small n)", "p_paired_bootstrap": np.nan,
})
pd.DataFrame(cohort_free_rows).to_csv(OUT15 / "Dim1_SingleSample_CohortFree_Sensitivity.csv", index=False, encoding="utf-8-sig")

for lbl, a_v, b_v, npair, pwil in [
    (f"GSE69606 PBMC: Acute Severe (n={len(p696_sev)}) vs Mild (n={len(p696_mild)})", p696_sev, p696_mild, 0, np.nan),
    (f"GSE69606 PBMC: Acute Severe (n={len(p696_sev)}) vs Recovery (n={len(p696_r)})", p696_sev, p696_r, len(p696_pairs), pw_696_sev),
]:
    yt = np.concatenate([np.ones(len(a_v)), np.zeros(len(b_v))])
    st = np.concatenate([a_v, b_v])
    a_c, lo_c, hi_c = bootstrap_auc_ci(yt, st)
    cross_rows.append({
        "Cohort_Compartment": lbl, "Panel_Coverage": f"{nav_p}/{len(PANEL_GENES)}",
        "Mean_Group1": round(float(a_v.mean()), 3), "Mean_Group2": round(float(b_v.mean()), 3),
        "ROC_AUC": round(a_c, 4), "AUC_CI95": f"[{lo_c:.4f}, {hi_c:.4f}]",
        "p_MannWhitney": float(stats.mannwhitneyu(a_v, b_v).pvalue),
        "n_Matched_Pairs": npair, "p_Wilcoxon_Paired": pwil,
    })

cross_df = pd.DataFrame(cross_rows)
cross_df.to_csv(OUT15 / "Dim5_CrossTissue_CrossCell_Validation.csv", index=False, encoding="utf-8-sig")
print("\n=== Dim 5 Cross-Tissue & PBMC Summary ===")
print(cross_df.to_string(index=False))

# Print All-Comer & RTN3 ablation summary
print("\n=== All-Comer n=257 & Drop-RTN3 Ablation Sensitivity ===")
print(sens_mod_df[sens_mod_df["Sensitivity_Variant"].isin(["AllComer_n257_Frozen_7Gene", "Drop_RTN3_6Gene"])].to_string(index=False))

# ==============================================================================
# WRITE STAGE 15 DELIVERABLES & 4-PIECE FIGURE-READY DATA PACKAGE
# ==============================================================================
now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")

def _g(df, col, val, outcol):
    return df.loc[df[col] == val, outcol].values[0]

auc188 = _g(dim1_all_df[dim1_all_df["model_name"].str.contains("Ours")], "cohort_task", "GSE188427_Day1_IN_vs_OUT", "ROC_AUC")
ci188 = _g(dim1_all_df[dim1_all_df["model_name"].str.contains("Ours")], "cohort_task", "GSE188427_Day1_IN_vs_OUT", "AUC_CI95")
auc105 = _g(dim1_all_df[dim1_all_df["model_name"].str.contains("Ours")], "cohort_task", "GSE105450_IN_vs_OUT", "ROC_AUC")
ci105 = _g(dim1_all_df[dim1_all_df["model_name"].str.contains("Ours")], "cohort_task", "GSE105450_IN_vs_OUT", "AUC_CI95")
auc770 = _g(dim1_all_df[dim1_all_df["model_name"].str.contains("Ours")], "cohort_task", "GSE77087_Full_IN_vs_OUT", "ROC_AUC")
ci770 = _g(dim1_all_df[dim1_all_df["model_name"].str.contains("Ours")], "cohort_task", "GSE77087_Full_IN_vs_OUT", "AUC_CI95")
auc770_b15 = _g(dim1_all_df[dim1_all_df["model_name"].str.contains("Ours")], "cohort_task", "GSE77087_Batch2015_Sensitivity", "ROC_AUC")
ci770_b15 = _g(dim1_all_df[dim1_all_df["model_name"].str.contains("Ours")], "cohort_task", "GSE77087_Batch2015_Sensitivity", "AUC_CI95")

(S15 / "输出/外部验证方案.md").write_text(f"""# 五维闭环外部验证方案与真实结果报告（15-SCI外部验证与实验验证规划器）

- 生成时间：{now}
- 冻结模型版本：`{MODEL_VERSION}`（7 基因：`{", ".join(PANEL_GENES)}`）
- 复现脚本：`code/Python/step15_five_dim_external_validation.py`
- **零重训零泄露声明**：全部 7 个独立外部 GEO 队列（总外部样本量 n = 1,200）均严格零重训、零调参套用第 14 阶段冻结系数；`GSE105450` 执行严格无监督（零结局标签）队列内批次校正，`GSE77087` 保留未校正表达矩阵并单独评估纯 Batch-2015 敏感性子集；发现集多因素与分层分析严格调用第 14 阶段真实 OOF 预测。

## 一、五维外部验证真实核心结果汇总
1. **维度 1（跨平台全血住院/重症预测 + 5 项既往标志物头对头比较）**：
   - `GSE188427`（Affymetrix, Day 1 Acute, n=147: 113 IN vs 34 OUT）：ROC-AUC = **`{auc188}`** `95% CI {ci188}`
   - `GSE105450`（Illumina, Unsupervised Batch, n=89: 56 IN vs 33 OUT）：ROC-AUC = **`{auc105}`** `95% CI {ci105}`
   - `GSE77087`（Illumina, Uncorrected Full n=81: 61 IN vs 20 OUT）：ROC-AUC = **`{auc770}`** `95% CI {ci770}`；纯 **Batch-2015 敏感性子集**（n=25: 5 IN vs 20 OUT）：ROC-AUC = **`{auc770_b15}`** `95% CI {ci770_b15}`
   - 详见 `Dim1_External_Severity_Head2Head_Validation.csv`、`Dim1_Calibration_and_Recalibration_Audit.csv`、`Dim1_SingleSample_CohortFree_Sensitivity.csv`、`Dim1_AllComer_and_GeneAblation_Sensitivity.csv`。
2. **维度 2（年龄/性别分层、年龄+性别多因素校正独立风险、增量价值与推断 NLR 敏感性）**：
   - 详见 `Dim2_Multivariable_AgeSex_Adjusted_OR.csv`、`Dim2_Incremental_Value_Over_AgeSex.csv`、`Dim2_Age_Stratified_AUC.csv`、`Dim2_SAGER_Sex_Stratified_AUC.csv`、`Dim2_Inferred_NLR_Deconvolution_Sensitivity.csv`。
3. **维度 3–5（配对 Wilcoxon 纵向恢复、跨病毒边界、血 vs 鼻咽逐基因分解、PBMC 与 {n_conc}/35 方向一致性）**：
   - 详见 `Dim3_Longitudinal_Recovery_Trajectories.csv`、`Dim4_CrossVirus_Specificity.csv`、`Dim5_CrossTissue_CrossCell_Validation.csv`、`Dim5_GSE97742_PerGene_NP_Swab_Breakdown.csv`、`Panel_7Genes_CrossCohort_Direction_Consistency.csv`。
""", encoding="utf-8")

print("\nSTAGE 15 (MAJOR REVISION UPGRADED) COMPLETE! All CSV audits written to:", OUT15)
