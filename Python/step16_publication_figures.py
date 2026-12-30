#!/usr/bin/env python3
"""Stage 16: Publication-Grade Master Figure Suite (Fig 1 - Fig 6 + Fig S1) — Major Revision v2
Generates unified NPG-styled 300 DPI PNG + vector PDF figures directly from updated Stage 11-15 outputs,
resolving all peer-review defects (R1-R5, R9, S3):
  - Fig 1: Clean academic headings (no internal stage/champion jargon), exact GSE246622 +9 ungraded sum,
           label-blind external numbers, tiny-n counts, cohort-free AUCs, and inverted NP swab label.
  - Fig 2: Explicit adjusted beta_adj axis on 2A; ALL 11 prior markers (incl. FCER1A/CXCL12/CXCL13)
           + ALL 7 panel genes (incl. RTN3/HP) in 2C; proper Hallmark acronyms + Glycolysis + 4 true
           suppressed pathways (no Bile Acid error) in 2E.
  - Fig 3: Iterative anti-collision label repulsion in 3D + STRING >= 0.40 medium confidence label.
  - Fig 4: Exact Frozen_Prob matched to LinearExplainer in 4F.
  - Fig 5: Label-blind external ROCs (5A), all 6 models incl. OLFM4 with significance stars (5B),
           raw + 1-parameter intercept-recalibrated DCA transparency (5C), true OOF discovery aOR (5D).
  - Fig 6: Paired Wilcoxon p-values in 6A/6C, dynamic counts, updated 34/35 dZ concordance in 6D.
  - Fig S1: Unsupervised GSE105450 PC1 p=0.965 in S1B; true uncorrected GSE77087 PCA in S1C.
"""
from __future__ import annotations

import csv
import datetime
import json
import pathlib
import platform
import shutil
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.metrics import roc_curve

warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)

PROJ = pathlib.Path("/home/antigravity/projects/儿童呼吸道合胞病毒感染_SCI论文")
MAT_DIR = PROJ / "code/output/clean_matrices"
OUT12 = PROJ / "code/output/stage12"
OUT13 = PROJ / "code/output/stage13"
OUT14 = PROJ / "code/output/stage14"
OUT15 = PROJ / "code/output/stage15"
S16 = PROJ / "16-SCI生信结果图表制作器"
EXP_DIR = S16 / "输出/导出图件"
PUB_DIR = PROJ / "code/figures/final_publication"
for d in [
    S16 / "输入", S16 / "输出", EXP_DIR, S16 / "输出/图表数据模板",
    S16 / "输出/绘图脚本或工具操作指令", S16 / "过程记录", S16 / "质量核查", PUB_DIR,
]:
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.7,
    "ytick.labelsize": 7.7,
    "axes.linewidth": 0.85,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

NPG = {
    "red": "#E64B35",
    "blue": "#3C5488",
    "teal": "#00A087",
    "sky": "#4DBBD5",
    "coral": "#F39B7F",
    "slate": "#8491B4",
    "mint": "#91D1C2",
    "crimson": "#B22222",
    "amber": "#D97706",
    "purple": "#6D28D9",
    "dark": "#1F2937",
    "gray": "#6B7280",
}


def save_pub(fig: plt.Figure, stem: str):
    for d in [EXP_DIR, PUB_DIR]:
        fig.savefig(d / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
        fig.savefig(d / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved {stem}.png (300 DPI) + {stem}.pdf", flush=True)


# Load frozen Stage 14 & Stage 15 summary tables upfront for 100% dynamic binding
spec = json.loads((OUT14 / "frozen_model_spec.json").read_text(encoding="utf-8"))
panel_genes = spec["panel_genes"]
dim1_df = pd.read_csv(OUT15 / "Dim1_External_Severity_Head2Head_Validation.csv")
cal_df = pd.read_csv(OUT15 / "Dim1_Calibration_and_Recalibration_Audit.csv")
cf_df = pd.read_csv(OUT15 / "Dim1_SingleSample_CohortFree_Sensitivity.csv")
mv_df = pd.read_csv(OUT15 / "Dim2_Multivariable_AgeSex_Adjusted_OR.csv")
incr_df = pd.read_csv(OUT15 / "Dim2_Incremental_Value_Over_AgeSex.csv")
long_df = pd.read_csv(OUT15 / "Dim3_Longitudinal_Recovery_Trajectories.csv")
gene_dir_df = pd.read_csv(OUT15 / "Panel_7Genes_CrossCohort_Direction_Consistency.csv")
s14_audits = pd.read_csv(OUT14 / "sensitivity_audits_stage14.csv")


def _d1(task, model="Frozen_7Gene_Panel (Ours)", col="ROC_AUC"):
    return float(dim1_df[(dim1_df["cohort_task"] == task) & (dim1_df["model_name"] == model)][col].values[0])


# ==============================================================================
# FIGURE 1: Study Design, Multi-Cohort Architecture & Zero-Leakage Five-Dim Workflow
# ==============================================================================
print(">>> Rendering Fig 1 (Study Design & Zero-Leakage Five-Dimensional Workflow)...", flush=True)
fig1, ax = plt.subplots(figsize=(16.8, 9.8), dpi=300)
ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis("off")


def box(x, y, w, h, title, body, fc="#F8FAFC", ec="#3C5488", tc="#1F2937", title_bg=None, lw=1.3, fs_t=8.9, fs_b=7.35):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=0.9", facecolor=fc, edgecolor=ec, linewidth=lw)
    ax.add_patch(p)
    if title_bg:
        hdr_h = 3.1
        ph = FancyBboxPatch((x, y + h - hdr_h), w, hdr_h, boxstyle="round,pad=0.35,rounding_size=0.9", facecolor=title_bg, edgecolor=ec, linewidth=lw)
        ax.add_patch(ph)
        ax.text(x + w / 2, y + h - hdr_h / 2, title, ha="center", va="center", fontsize=fs_t, fontweight="bold", color="white")
        ax.text(x + w / 2, y + (h - hdr_h) / 2 - 0.2, body, ha="center", va="center", fontsize=fs_b, color=tc, linespacing=1.36)
    else:
        ax.text(x + w / 2, y + h - 1.8, title, ha="center", va="center", fontsize=fs_t, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + (h - 2.6) / 2, body, ha="center", va="center", fontsize=fs_b, color=tc, linespacing=1.35)


def arrow(x1, y1, x2, y2, color="#374151", lw=1.6, ls="-"):
    ar = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13, color=color, linewidth=lw, linestyle=ls)
    ax.add_patch(ar)


ax.text(50, 60.2, "Multi-Continent Pediatric RSV Host Transcriptome Discovery & Zero-Retraining Five-Dimensional Validation",
        ha="center", va="center", fontsize=12.8, fontweight="bold", color=NPG["dark"])
ax.text(50, 57.6, "8 Public NCBI GEO Cohorts (n = 1,733 samples; 3 Continents; 4 Platforms)  |  Strict Zero-Leakage Firewall Between Discovery & External Testing",
        ha="center", va="center", fontsize=8.7, color=NPG["gray"])

box(1.5, 41.5, 44.5, 14.0,
    "Step 1. Multi-Cohort Curation & Label-Blind QC",
    "• Sole Discovery Set: GSE246622 (Europe RNA-seq, Whole Blood, n=533)\n"
    "  Acute RSV (257 graded [Mild 87, Mod 116, Sev 54] + 9 ungraded) + HC (56) + Conv (211)\n"
    "• 7 Independent External Cohorts (n=1,200; zero overlap with discovery):\n"
    "  GSE188427 (Affy, n=353) | GSE105450 (Illumina, n=127) | GSE77087 (Illumina, n=104)\n"
    "  GSE38900 (2 platforms, n=241) | GSE97741/42 (Vietnam Blood+NP, n=332) | GSE69606 (PBMC, n=43)\n"
    "• Label-Blind QC: Unsupervised GSE105450 batch harmony; uncorrected GSE77087; 11,340 Core-6 genes",
    fc="#F0F7FA", ec=NPG["blue"], title_bg=NPG["blue"], fs_b=6.95)

box(49.2, 41.5, 49.3, 14.0,
    "Step 2. Discovery Mechanism & Network Screening (GSE246622 Only)",
    "• Inverse Age Confounding (Mild 172d → Mod 87.5d → Severe 48d; ρ=-0.375, p=5.5e-10):\n"
    "  634 robust age/sex-independent monotonic DEGs (Up=455, Down=179; 511 in Core-6)\n"
    "  9/11 prior markers (incl. IFI27, CD79A, TCN2, LY6E, ISG15) lose significance after age adjustment\n"
    "• ssGSEA (18 immune sets) & Signed WGCNA (β=16, 6 modules): Bidirectional Imbalance Axis\n"
    "  M3 Myeloid-Immunometabolic-NETosis Up (t_adj=+6.87)  vs  M4 Adaptive T/NK Down (t_adj=-6.36)\n"
    "  M6 Type I IFN Module (r=+0.98 with IFN) uncoupled from severity (r=-0.06, p_adj=0.474)\n"
    "• STRING v12 PPI (score≥0.40, 247 edges) + 4-Pillar Score → 50 Novel Candidate Hubs",
    fc="#FDF4F2", ec=NPG["red"], title_bg=NPG["red"], fs_b=7.0)

arrow(46.4, 48.5, 48.8, 48.5, color=NPG["dark"])

box(1.5, 22.8, 97.0, 14.8,
    "Step 3. Nested Machine Learning, Compact 7-Gene Panel Freezing & SHAP Attribution (GSE246622 Only)",
    "• 5×5 Repeated Stratified CV (25 folds, strict in-fold StandardScaler & fixed hyperparameters) across 7 ML classifiers (LASSO, ElasticNet, L2-Ridge, RF, XGBoost, LightGBM, RBF-SVM)\n"
    "• In-Fold Parsimony Curve (k=3..50) + 4-Algorithm Consensus → Locked 7-Gene Bidirectional Host Panel (100% Core-6 coverage; distinct from prior RSV panels):\n"
    "     [M3 Myeloid/MDSC Up:  RETN (+0.59), RTN3 (+0.46), ARG1 (+0.37), HP (+0.22), IL1R2 (+0.22)]   +   [M4 Adaptive T/NK Down:  RORA (-0.50), EOMES (-0.42)]\n"
    "• Frozen L2-Ridge Model: Post-selection OOF AUC=0.901 [0.832–0.953] | End-to-End 11,340-gene In-Fold CV=0.896 | OOF Brier=0.114 (BSS=+0.517, Slope=1.02) | OOF Ordinal ρ=0.580 (p=1.9e-19)\n"
    "• Exact LinearExplainer SHAP: Global beeswarm & individual Severe vs Mild attribution waterfalls confirm bidirectional myeloid-surge versus T/NK-depletion polarity",
    fc="#F2FBF8", ec=NPG["teal"], title_bg=NPG["teal"], fs_b=7.0)

arrow(73.7, 41.2, 73.7, 38.0, color=NPG["dark"])

ax.plot([1.5, 98.5], [20.4, 20.4], color=NPG["crimson"], lw=2.0, ls="--")
ax.text(50, 20.4, "  ZERO-LEAKAGE FIREWALL — Model Weights Permanently Frozen (Zero Retraining, Zero External Label Access)  ",
        ha="center", va="center", fontsize=8.2, fontweight="bold", color=NPG["crimson"],
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=NPG["crimson"], lw=1.2))
arrow(50, 22.5, 50, 18.2, color=NPG["crimson"], lw=2.0)

auc_188 = _d1("GSE188427_Day1_IN_vs_OUT")
auc_105 = _d1("GSE105450_IN_vs_OUT")
auc_770 = _d1("GSE77087_Full_IN_vs_OUT")
auc_b15 = _d1("GSE77087_Batch2015_Sensitivity")
cf_105 = float(cf_df.loc[cf_df["cohort_task"] == "GSE105450_IN_vs_OUT", "CohortFree_Raw_AUC"].values[0])
cf_770 = float(cf_df.loc[cf_df["cohort_task"] == "GSE77087_Full_IN_vs_OUT", "CohortFree_Raw_AUC"].values[0])
aor_246 = float(mv_df[(mv_df["Cohort"].str.contains("GSE246622")) & (mv_df["Variable"] == "Host_7Gene_Score_perSD")]["Adj_OR"].values[0])
aor_105 = float(mv_df[(mv_df["Cohort"].str.contains("GSE105450")) & (mv_df["Variable"] == "Host_7Gene_Score_perSD")]["Adj_OR"].values[0])
aor_770 = float(mv_df[(mv_df["Cohort"].str.contains("GSE77087")) & (mv_df["Variable"] == "Host_7Gene_Score_perSD")]["Adj_OR"].values[0])

dims = [
    ("Dim 1: Cross-Platform\nHospitalization",
     f"GSE188427 (110 vs 37): {auc_188:.3f}\n"
     f"GSE105450 (56 vs 33): {auc_105:.3f}\n"
     f"GSE77087 Full (61 vs 20): {auc_770:.3f}\n"
     f"Batch-2015 (5 vs 20): {auc_b15:.3f}\n"
     f"Cohort-free: {cf_105:.3f}/{cf_770:.3f}\n"
     "34/35 (97.1%) gene directions",
     NPG["red"]),
    ("Dim 2: Age/Sex-Adjusted\n& Incremental Value",
     f"Age/Sex-Adjusted aOR:\n"
     f"GSE246622 (OOF): {aor_246:.2f}\n"
     f"GSE105450: {aor_105:.2f} (p=0.006)\n"
     f"GSE77087: {aor_770:.2f} (p=0.009)\n"
     "LRT p<0.003 over Age+Sex\n"
     "Beats bulk NLR (all p≤0.014)",
     NPG["blue"]),
    ("Dim 3: Longitudinal\nRecovery (4 Cohorts)",
     "GSE246622 Conv: p=3.6e-24\n"
     "GSE188427 Paired (n=48):\n"
     "D1→D30 Wilcoxon p=4.0e-6\n"
     "GSE97741 Blood (n=38 pairs):\n"
     "Wilcoxon p=0.0006\n"
     "GSE38900 1-2m: p=2.2e-5",
     NPG["teal"]),
    ("Dim 4: Cross-Virus\nSpecificity Boundary",
     "GSE38900 vs Healthy:\n"
     "AUC 0.742 & 0.906\n"
     "Overlaps HRV & FluA\n"
     "Defines clinical role:\n"
     "Severity triage AFTER\n"
     "viral RSV confirmation",
     NPG["amber"]),
    ("Dim 5: Cross-Tissue\n& PBMC Validation",
     "GSE69606 PBMC (8 vs 9):\n"
     "Sev vs Mild AUC=1.000*\n"
     "Paired Rec (n=8): p=0.0078\n"
     "GSE97742 NP Swab (n=53):\n"
     "Inverted (AUC=0.384, p=0.039)\n"
     "(*small-n exploratory)",
     NPG["purple"]),
]
w_d = 18.6
gap_d = 1.0
for idx_d, (t_d, b_d, col_d) in enumerate(dims):
    x0 = 1.5 + idx_d * (w_d + gap_d)
    box(x0, 1.5, w_d, 16.4, t_d, b_d, fc="#FFFFFF", ec=col_d, title_bg=col_d, fs_t=8.0, fs_b=6.95)

save_pub(fig1, "Fig1_Study_Design_and_ZeroLeakage_Workflow")

# ==============================================================================
# FIGURE 2: Age-Independent DEGs, Prior Benchmark (ALL 11 vs ALL 7), & Enrichment
# ==============================================================================
print(">>> Rendering Fig 2 (Polished DEGs, Full 11-vs-7 Benchmark & Properly Cased GSEA)...", flush=True)
e_246 = pd.read_pickle(MAT_DIR / "GSE246622_gene_expr.pkl")
p_246 = pd.read_csv(MAT_DIR / "GSE246622_pheno.csv").set_index("GSM")
deg_df = pd.read_csv(OUT12 / "GSE246622_deg_severe_vs_mild_full.csv")
ora_df = pd.read_csv(OUT12 / "GSE246622_ORA_enrichment_all.csv")
gsea_df = pd.read_csv(OUT12 / "GSE246622_GSEA_Hallmark_age_adj.csv")

sev_col = "disease classification at rsv visit based on resvinet score"
p_246["age_days"] = pd.to_numeric(p_246["age in days"], errors="coerce")
ph_ac = p_246[(p_246["visit"] == "RSV visit") & (p_246[sev_col].isin(["2 - Mild", "3 - Moderate", "4 - Severe"]))].copy()

fig2 = plt.figure(figsize=(19.4, 12.2), dpi=300)
gs2 = fig2.add_gridspec(2, 3, hspace=0.40, wspace=0.44)

# Panel A: Age/Sex-Adjusted OLS Volcano
ax2A = fig2.add_subplot(gs2[0, 0])
deg_df["neglog10_fdr"] = -np.log10(np.clip(deg_df["FDR_Sev_vs_Mild_adj"].to_numpy(dtype=float), 1e-30, 1.0))
is_up = deg_df["robust_severity_DEG"] & (deg_df["direction"] == "Up_in_Severe")
is_dn = deg_df["robust_severity_DEG"] & (deg_df["direction"] == "Down_in_Severe")
is_ns = ~(is_up | is_dn)
ax2A.scatter(deg_df.loc[is_ns, "beta_Sev_vs_Mild_adj"], deg_df.loc[is_ns, "neglog10_fdr"], c="#D1D5DB", s=7, alpha=0.55, rasterized=True, label="Non-robust")
ax2A.scatter(deg_df.loc[is_up, "beta_Sev_vs_Mild_adj"], deg_df.loc[is_up, "neglog10_fdr"], c=NPG["red"], s=14, alpha=0.82, label=f"Up in Severe (n={int(is_up.sum())})")
ax2A.scatter(deg_df.loc[is_dn, "beta_Sev_vs_Mild_adj"], deg_df.loc[is_dn, "neglog10_fdr"], c=NPG["blue"], s=14, alpha=0.82, label=f"Down in Severe (n={int(is_dn.sum())})")
ax2A.axhline(-np.log10(0.05), color="gray", ls="--", lw=0.8)
ax2A.axvline(0.5, color="gray", ls=":", lw=0.8); ax2A.axvline(-0.5, color="gray", ls=":", lw=0.8)

# Curated non-overlapping offsets for the 7 panel genes + key top DEGs
manual_2A = {
    "IL1R2": (0.28, 0.95), "RETN": (0.30, 0.70), "ARG1": (0.32, 0.35), "HP": (0.38, -0.35),
    "RTN3": (0.68, -0.55), "ELANE": (0.30, -0.05), "PYGL": (-0.15, 1.15),
    "RORA": (-0.52, 0.95), "EOMES": (-0.54, 0.35), "CD4": (-0.42, 1.35), "KLRB1": (-0.52, -0.55),
}
for g_lbl, (dx, dy) in manual_2A.items():
    sub_g = deg_df[deg_df["GeneSymbol"] == g_lbl]
    if sub_g.empty:
        continue
    r = sub_g.iloc[0]
    x0, y0 = float(r["beta_Sev_vs_Mild_adj"]), float(r["neglog10_fdr"])
    ax2A.annotate(g_lbl, (x0, y0), xytext=(x0 + dx, y0 + dy), fontsize=6.9, fontweight="bold",
                  color=NPG["crimson"] if x0 > 0 else NPG["blue"],
                  arrowprops=dict(arrowstyle="-", color="#6B7280", lw=0.55, alpha=0.75))
ax2A.set_xlim(-1.55, 2.48)
ax2A.set_ylim(-0.3, deg_df["neglog10_fdr"].max() + 2.6)
ax2A.set_xlabel("Age/Sex-Adjusted OLS Effect β_adj (Log2 Scale, Severe vs Mild)")
ax2A.set_ylabel("-log10(Age/Sex-Adjusted FDR)")
ax2A.set_title("A. Age-Independent Severity DEGs (GSE246622)", pad=8)
ax2A.legend(frameon=False, fontsize=7.1, loc="upper left")

# Panel B: Infant Age Confounding
ax2B = fig2.add_subplot(gs2[0, 1])
age_groups = [
    ph_ac.loc[ph_ac[sev_col] == "2 - Mild", "age_days"].dropna().to_numpy(),
    ph_ac.loc[ph_ac[sev_col] == "3 - Moderate", "age_days"].dropna().to_numpy(),
    ph_ac.loc[ph_ac[sev_col] == "4 - Severe", "age_days"].dropna().to_numpy(),
]
bp2B = ax2B.boxplot(age_groups, patch_artist=True, widths=0.52, showfliers=False, medianprops=dict(color="black", lw=1.5))
for patch, c in zip(bp2B["boxes"], [NPG["sky"], NPG["coral"], NPG["red"]]):
    patch.set_facecolor(c); patch.set_alpha(0.86)
for idx_g, arr in enumerate(age_groups, start=1):
    med = np.median(arr)
    ax2B.text(idx_g, np.percentile(arr, 75) + 22, f"Med={med:.0f}d", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
ax2B.set_xticks([1, 2, 3])
ax2B.set_xticklabels([f"Mild\n(n={len(age_groups[0])})", f"Moderate\n(n={len(age_groups[1])})", f"Severe\n(n={len(age_groups[2])})"])
ax2B.set_ylabel("Infant Age at RSV Visit (Days)")
ax2B.set_ylim(-15, max(np.percentile(a, 95) for a in age_groups) + 75)
ax2B.set_title("B. Infant Age Confounding (ρ=-0.375, p=5.5e-10)", pad=8)

# Panel C: ALL 11 Prior Published Markers vs ALL 7 Locked Panel Genes (Fixes R5 completely!)
ax2C = fig2.add_subplot(gs2[0, 2])
prior11 = ["IFI27", "CD79A", "TCN2", "LY6E", "IFI44", "ISG15", "IFITM3", "GADD45A", "FCER1A", "CXCL12", "CXCL13"]
bench_all18 = prior11 + panel_genes
sub_b = deg_df[deg_df["GeneSymbol"].isin(bench_all18)].copy()
sub_b["is_prior"] = sub_b["GeneSymbol"].isin(prior11)
sub_b = sub_b.sort_values("t_Sev_vs_Mild_adj", ascending=True)
cols_2C = [NPG["slate"] if p else (NPG["red"] if t > 0 else NPG["blue"]) for p, t in zip(sub_b["is_prior"], sub_b["t_Sev_vs_Mild_adj"])]
y_2c = np.arange(len(sub_b))
ax2C.barh(y_2c, sub_b["t_Sev_vs_Mild_adj"], color=cols_2C, alpha=0.90, height=0.72)
ax2C.axvline(0, color="black", lw=0.8)
ax2C.axvline(1.98, color="gray", ls=":", lw=0.8); ax2C.axvline(-1.98, color="gray", ls=":", lw=0.8)
for yi, (_, r) in enumerate(sub_b.iterrows()):
    fdr_v = float(r["FDR_Sev_vs_Mild_adj"])
    st = "***" if fdr_v < 0.001 else ("**" if fdr_v < 0.01 else ("*" if fdr_v < 0.05 else "ns"))
    tv = float(r["t_Sev_vs_Mild_adj"])
    ha = "left" if tv >= 0 else "right"
    ax2C.text(tv + (0.22 if tv >= 0 else -0.22), yi, st, va="center", ha=ha, fontsize=6.6, fontweight="bold")
ax2C.set_yticks(y_2c)
ax2C.set_yticklabels([f"{g} {'(prior)' if p else '(panel)'}" for g, p in zip(sub_b["GeneSymbol"], sub_b["is_prior"])], fontsize=6.9)
ax2C.set_xlim(-8.8, 9.8)
ax2C.set_xlabel("Age/Sex-Adjusted Severity t-statistic")
ax2C.set_title("C. Age-Adjusted Benchmark: All 11 Prior vs All 7 Panel", pad=8)

# Panel D: Bidirectional ORA Functional Enrichment
ax2D = fig2.add_subplot(gs2[1, 0:2])
ora_up = ora_df[(ora_df["Query_Set"] == "Robust_Severity_Up") & (ora_df["Gene_set"].isin(["GO_Biological_Process_2023", "KEGG_2021_Human"]))].sort_values("Adjusted P-value").head(6)
ora_dn = ora_df[(ora_df["Query_Set"] == "Robust_Severity_Down") & (ora_df["Gene_set"].isin(["GO_Biological_Process_2023", "KEGG_2021_Human"]))].sort_values("Adjusted P-value").head(6)
ora_plot = pd.concat([ora_up, ora_dn]).copy()
ora_plot["clean_term"] = ora_plot["Term"].str.replace(r"\s*\(GO:\d+\)", "", regex=True).str.slice(0, 44)
ora_plot["signed_logp"] = np.where(
    ora_plot["Query_Set"] == "Robust_Severity_Up",
    -np.log10(np.clip(ora_plot["Adjusted P-value"], 1e-25, 1.0)),
    np.log10(np.clip(ora_plot["Adjusted P-value"], 1e-25, 1.0)),
)
ora_plot = ora_plot.sort_values("signed_logp")
y_2d = np.arange(len(ora_plot))
ax2D.barh(y_2d, ora_plot["signed_logp"], color=[NPG["red"] if v > 0 else NPG["blue"] for v in ora_plot["signed_logp"]], height=0.68, alpha=0.88)
ax2D.axvline(0, color="black", lw=0.9)
ax2D.set_yticks(y_2d); ax2D.set_yticklabels(ora_plot["clean_term"], fontsize=7.6)
ax2D.set_xlabel("Signed -log10(Adjusted P)  [← Suppressed in Severe | Activated in Severe →]")
ax2D.set_title("D. Bidirectional GO/KEGG Enrichment of Robust Age-Independent DEGs", pad=8)

# Panel E: GSEA Hallmark Immunometabolic Axis (Proper biomedical acronyms + Glycolysis + 4 true suppressed!)
ax2E = fig2.add_subplot(gs2[1, 2])
HALLMARK_LABELS = {
    "Reactive Oxygen Species Pathway": "Reactive Oxygen Species",
    "IL-6/JAK/STAT3 Signaling": "IL-6/JAK/STAT3 Signaling",
    "Coagulation": "Coagulation",
    "heme Metabolism": "Heme Metabolism",
    "TNF-alpha Signaling via NF-kB": "TNF-α Signaling via NF-κB",
    "Cholesterol Homeostasis": "Cholesterol Homeostasis",
    "Hypoxia": "Hypoxia",
    "Inflammatory Response": "Inflammatory Response",
    "Glycolysis": "Glycolysis",
    "Myc Targets V1": "MYC Targets V1",
    "E2F Targets": "E2F Targets",
    "Allograft Rejection": "Allograft Rejection",
    "Unfolded Protein Response": "Unfolded Protein Response",
}
gsea_sig = gsea_df[gsea_df["FDR q-val"] < 0.05].copy()
gsea_pos = gsea_sig[gsea_sig["Term"].isin([
    "Reactive Oxygen Species Pathway", "IL-6/JAK/STAT3 Signaling", "Coagulation",
    "heme Metabolism", "TNF-alpha Signaling via NF-kB", "Cholesterol Homeostasis",
    "Hypoxia", "Inflammatory Response", "Glycolysis",
])]
gsea_neg = gsea_sig[gsea_sig["NES"] < 0].sort_values("NES", ascending=True)
gsea_top = pd.concat([gsea_pos, gsea_neg]).drop_duplicates("Term").sort_values("NES")
gsea_top["clean_term"] = gsea_top["Term"].map(lambda t: HALLMARK_LABELS.get(t, t))
y_2e = np.arange(len(gsea_top))
ax2E.barh(y_2e, gsea_top["NES"], color=[NPG["red"] if v > 0 else NPG["blue"] for v in gsea_top["NES"]], height=0.70, alpha=0.90)
ax2E.axvline(0, color="black", lw=0.9)
for yi, nes_v in enumerate(gsea_top["NES"]):
    ax2E.text(nes_v + (0.06 if nes_v >= 0 else -0.06), yi, f"{nes_v:+.2f}", va="center", ha="left" if nes_v >= 0 else "right", fontsize=6.8)
ax2E.set_yticks(y_2e); ax2E.set_yticklabels(gsea_top["clean_term"], fontsize=7.3)
ax2E.set_xlim(-2.65, 3.15)
ax2E.set_xlabel("Normalized Enrichment Score (NES, FDR q < 0.05)")
ax2E.set_title("E. Age-Adjusted GSEA Hallmark Axis", pad=8)

save_pub(fig2, "Fig2_AgeIndependent_DEGs_Rebuttal_and_Enrichment")

# ==============================================================================
# FIGURE 3: ssGSEA Immune Remodeling, Signed WGCNA & STRING PPI Hub Network
# ==============================================================================
print(">>> Rendering Fig 3 (Polished Immune, WGCNA & Collision-Free STRING PPI)...", flush=True)
imm_mat = pd.read_csv(OUT13 / "GSE246622_ssGSEA_immune_scores.csv", index_col=0)
imm_stat = pd.read_csv(OUT13 / "GSE246622_immune_severity_stats.csv")
mod_sum = pd.read_csv(OUT13 / "GSE246622_WGCNA_module_trait_summary.csv")
mt_r = pd.read_csv(OUT13 / "GSE246622_WGCNA_module_trait_r.csv", index_col=0)
mt_p = pd.read_csv(OUT13 / "GSE246622_WGCNA_module_trait_p.csv", index_col=0)
hub_df = pd.read_csv(OUT13 / "GSE246622_all_module_hub_genes.csv")
cand50 = pd.read_csv(OUT13 / "Stage14_ML_candidate_50_genes.csv")
edges_df = pd.read_csv(OUT13 / "network_edges.csv")

ph_hc = p_246[p_246["visit"] == "Healthy"]
sev_map = {"2 - Mild": 1, "3 - Moderate": 2, "4 - Severe": 3}
ph_ac["sev_ord"] = ph_ac[sev_col].map(sev_map)
pos_mod = mod_sum.iloc[0]["Module"]
neg_mod = mod_sum.iloc[-1]["Module"]

fig3 = plt.figure(figsize=(18.8, 12.8), dpi=300)
gs3 = fig3.add_gridspec(2, 2, hspace=0.38, wspace=0.34)

ax3A = fig3.add_subplot(gs3[0, 0])
key_imm = ["Emergency_Myelopoiesis", "Neutrophils", "MDSC_Suppressive", "Platelet_Coagulation", "Monocytes_Classical",
           "Type_I_IFN_Response", "B_Cells",
           "Th1_Adaptive", "NK_Cells", "CD8_Cytotoxic_T", "Naive_Memory_T", "CD4_T_Cells"]
imm_means = pd.DataFrame({
    f"Healthy\n(n={len(ph_hc)})": imm_mat.loc[key_imm, ph_hc.index].mean(axis=1),
    f"Mild\n(n={(ph_ac['sev_ord']==1).sum()})": imm_mat.loc[key_imm, ph_ac.index[ph_ac["sev_ord"] == 1]].mean(axis=1),
    f"Moderate\n(n={(ph_ac['sev_ord']==2).sum()})": imm_mat.loc[key_imm, ph_ac.index[ph_ac["sev_ord"] == 2]].mean(axis=1),
    f"Severe\n(n={(ph_ac['sev_ord']==3).sum()})": imm_mat.loc[key_imm, ph_ac.index[ph_ac["sev_ord"] == 3]].mean(axis=1),
})
imm_z = imm_means.sub(imm_means.mean(axis=1), axis=0).div(imm_means.std(axis=1) + 1e-8, axis=0)
im3A = ax3A.imshow(imm_z.values, aspect="auto", cmap="RdBu_r", vmin=-1.5, vmax=1.5)
ax3A.set_yticks(range(len(key_imm)))
yl_3a = []
for c in key_imm:
    fdr_v = float(imm_stat.loc[imm_stat["Immune_Subpopulation"] == c, "FDR_age_sex_adj"].values[0])
    st = "***" if fdr_v < 0.001 else ("**" if fdr_v < 0.01 else ("*" if fdr_v < 0.05 else "ns"))
    yl_3a.append(f"{c.replace('_', ' ')} ({st})")
ax3A.set_yticklabels(yl_3a, fontsize=8.0)
ax3A.set_xticks(range(4)); ax3A.set_xticklabels(imm_z.columns, fontsize=8.4)
ax3A.axhline(4.5, color="black", lw=0.9, ls="--", alpha=0.65)
ax3A.axhline(6.5, color="black", lw=0.9, ls="--", alpha=0.65)
ax3A.set_title("A. ssGSEA Immune Remodeling Gradient (Age/Sex-Adj FDR)", pad=10)
plt.colorbar(im3A, ax=ax3A, fraction=0.04, pad=0.03, label="Row Z-score")

ax3B = fig3.add_subplot(gs3[0, 1])
order_mods = mod_sum["Module"].tolist()
r_mat = mt_r.loc[order_mods].to_numpy(dtype=float)
p_mat = mt_p.loc[order_mods].to_numpy(dtype=float)
im3B = ax3B.imshow(r_mat, aspect="auto", cmap="RdBu_r", vmin=-0.85, vmax=0.85)
ax3B.set_yticks(range(len(order_mods)))
ax3B.set_yticklabels([f"{m} (n={int(mod_sum.loc[mod_sum['Module']==m,'Gene_Count'].values[0])})" for m in order_mods], fontsize=8.2)
ax3B.set_xticks(range(len(mt_r.columns)))
ax3B.set_xticklabels(mt_r.columns, rotation=32, ha="right", fontsize=7.8)
for i in range(r_mat.shape[0]):
    for j in range(r_mat.shape[1]):
        st = "***" if p_mat[i, j] < 0.001 else ("**" if p_mat[i, j] < 0.01 else ("*" if p_mat[i, j] < 0.05 else ""))
        ax3B.text(j, i, f"{r_mat[i, j]:.2f}{st}", ha="center", va="center", fontsize=6.6, color="white" if abs(r_mat[i, j]) > 0.5 else "black")
ax3B.set_title("B. Signed WGCNA Module-Trait Correlations (β=16)", pad=10)
plt.colorbar(im3B, ax=ax3B, fraction=0.04, pad=0.03, label="Spearman r")

ax3C = fig3.add_subplot(gs3[1, 0])
sub_pos = hub_df[hub_df["Module"] == pos_mod]
sub_neg = hub_df[hub_df["Module"] == neg_mod]
ax3C.scatter(sub_pos["abs_kME"], sub_pos["t_age_sex_adj"].abs(), c=NPG["red"], alpha=0.78, s=26, label=f"{pos_mod} Myeloid-Up (n={len(sub_pos)})", edgecolors="white", lw=0.4)
ax3C.scatter(sub_neg["abs_kME"], sub_neg["t_age_sex_adj"].abs(), c=NPG["blue"], alpha=0.78, s=26, label=f"{neg_mod} T/NK-Down (n={len(sub_neg)})", edgecolors="white", lw=0.4)
manual_offsets_3C = {
    "PYGL": (-0.015, 0.35), "IL1R2": (0.012, 0.22), "RETN": (-0.045, 0.35), "ARG1": (-0.052, 0.25),
    "PADI4": (0.012, 0.30), "HK3": (0.025, 0.22), "NLRC4": (-0.048, -0.45), "MAPK14": (-0.062, -0.35),
    "RORA": (-0.038, 0.42), "EOMES": (-0.045, 0.38), "PRKCH": (-0.035, 0.35), "CD2": (0.016, -0.45),
}
for g_lbl, (dx, dy) in manual_offsets_3C.items():
    sub_g = hub_df[hub_df["GeneSymbol"] == g_lbl]
    if sub_g.empty:
        continue
    r = sub_g.iloc[0]
    x0, y0 = float(r["abs_kME"]), abs(float(r["t_age_sex_adj"]))
    ax3C.annotate(g_lbl, (x0, y0), xytext=(x0 + dx, y0 + dy), fontsize=7.4, fontweight="bold",
                  color=NPG["crimson"] if r["Direction"] == "Up_in_Severe" else NPG["blue"],
                  arrowprops=dict(arrowstyle="-", color="#6B7280", lw=0.55, alpha=0.75))
ax3C.set_xlim(0.53, 0.96); ax3C.set_ylim(2.6, 8.3)
ax3C.set_xlabel("Module Membership |kME|")
ax3C.set_ylabel("Age/Sex-Adjusted Severity |t-statistic|")
ax3C.set_title("C. Core Module Hub Selection (|kME| vs Severity Significance)", pad=10)
ax3C.legend(frameon=False, fontsize=8.0, loc="upper left")

# Panel D: Top 30 Novel Hub PPI Network with Kamada-Kawai / spacious spring + iterative label repulsion!
ax3D = fig3.add_subplot(gs3[1, 1])
cand_up = cand50[cand50["Direction"] == "Up_in_Severe"].head(16)["GeneSymbol"].tolist()
cand_dn = cand50[cand50["Direction"] == "Down_in_Severe"].head(14)["GeneSymbol"].tolist()
top30 = set(cand_up + cand_dn)
G_sub = nx.Graph()
for g in sorted(top30):
    d_dir = cand50.loc[cand50["GeneSymbol"] == g, "Direction"].values[0]
    G_sub.add_node(g, direction=d_dir)
for _, er in edges_df.iterrows():
    if er["edge_source"] in top30 and er["edge_target"] in top30:
        G_sub.add_edge(er["edge_source"], er["edge_target"], weight=float(er["edge_weight"]))

# Use spacious spring layout + node minimum-distance repulsion so NO cluster crowds!
pos_l = nx.spring_layout(G_sub, seed=SEED, k=2.3, iterations=350)
nodes_list = list(G_sub.nodes())
coords = np.array([pos_l[n] for n in nodes_list], dtype=float)
# Normalize coordinates to [-1, 1] and apply deterministic pairwise repulsion for clean readability
coords = (coords - coords.mean(axis=0)) / (np.max(np.abs(coords)) + 1e-8)
for _ in range(180):
    for i in range(len(nodes_list)):
        for j in range(i + 1, len(nodes_list)):
            diff = coords[i] - coords[j]
            dx_n, dy_n = diff[0], diff[1]
            # Elliptical repulsion box wider in x than y for horizontal gene labels
            if abs(dx_n) < 0.28 and abs(dy_n) < 0.16:
                dist = np.hypot(dx_n / 0.28, dy_n / 0.16) + 1e-6
                if dist < 1.0:
                    push = (1.0 - dist) * 0.045
                    ang = np.arctan2(dy_n + 1e-5 * (i - j), dx_n + 1e-5 * (j - i))
                    coords[i, 0] += push * np.cos(ang) * 1.4
                    coords[i, 1] += push * np.sin(ang) * 0.9
                    coords[j, 0] -= push * np.cos(ang) * 1.4
                    coords[j, 1] -= push * np.sin(ang) * 0.9
pos_clean = {n: coords[i] for i, n in enumerate(nodes_list)}

nc = [NPG["red"] if G_sub.nodes[n]["direction"] == "Up_in_Severe" else NPG["blue"] for n in nodes_list]
ns = [135 + 24 * G_sub.degree(n) for n in nodes_list]
nx.draw_networkx_edges(G_sub, pos_clean, ax=ax3D, alpha=0.35, edge_color="#6B7280", width=0.95)
nx.draw_networkx_nodes(G_sub, pos_clean, ax=ax3D, node_color=nc, node_size=ns, alpha=0.92, edgecolors="white", linewidths=1.0)
for n, (x, y) in pos_clean.items():
    is_panel = n in panel_genes
    txt = ax3D.text(x, y + 0.055, n, ha="center", va="bottom", fontsize=7.0 if is_panel else 6.6,
                    fontweight="bold", color=NPG["crimson"] if (is_panel and G_sub.nodes[n]["direction"] == "Up_in_Severe") else (NPG["blue"] if is_panel else "#111827"))
    txt.set_path_effects([pe.withStroke(linewidth=2.4, foreground="white")])
ax3D.legend(handles=[
    Line2D([0], [0], marker="o", color="w", label=f"Up in Severe ({pos_mod})", markerfacecolor=NPG["red"], markersize=7.5),
    Line2D([0], [0], marker="o", color="w", label=f"Down in Severe ({neg_mod})", markerfacecolor=NPG["blue"], markersize=7.5),
], frameon=False, fontsize=7.8, loc="lower left")
ax3D.set_title("D. Top 30 Novel Hub PPI Network (STRING v12 ≥ 0.40, Medium Conf.)", pad=10)
ax3D.margins(0.14); ax3D.axis("off")

save_pub(fig3, "Fig3_Immune_Microenvironment_WGCNA_and_PPI_Hubs")

# ==============================================================================
# FIGURE 4: Zero-Leakage 7-Algorithm Benchmark, Parsimony, DCA & SHAP
# ==============================================================================
print(">>> Rendering Fig 4 (Polished ML Benchmark, Parsimony, DCA & Aligned Frozen SHAP)...", flush=True)
curves_df = pd.read_csv(OUT14 / "cv_roc_pr_cal_dca_curves.csv")
pars_df = pd.read_csv(OUT14 / "GSE246622_nested_parsimony_curve.csv")
cons_df = pd.read_csv(OUT14 / "GSE246622_50genes_4algo_consensus_ranking.csv")
shap_df = pd.read_csv(OUT14 / "GSE246622_SHAP_values_panel.csv", index_col=0)
perf_df = pd.read_csv(OUT14 / "GSE246622_model_performance_all.csv")

fig4 = plt.figure(figsize=(19.0, 12.2), dpi=300)
gs4 = fig4.add_gridspec(2, 3, hspace=0.40, wspace=0.33)

ax4A = fig4.add_subplot(gs4[0, 0])
roc_50 = curves_df[(curves_df["metric"] == "ROC") & (curves_df["model_id"].str.endswith("_50genes"))]
pal7 = [NPG["red"], NPG["sky"], NPG["teal"], NPG["blue"], NPG["coral"], NPG["slate"], NPG["mint"]]
m_order = perf_df[perf_df["feature_set"] == "50_novel_hubs"].sort_values("cv_auc_mean", ascending=False)["model_id"].tolist()
for idx_m, mid in enumerate(m_order):
    sub = roc_50[roc_50["model_id"] == mid]
    lbl = mid.replace("_50genes", "").replace("_LogReg", "").replace("_LASSO", " (LASSO)")
    ax4A.plot(sub["curve_x"], sub["curve_y"], lw=1.4, alpha=0.84, color=pal7[idx_m % len(pal7)], label=f"{lbl}: {sub['estimate'].iloc[0]:.3f}")
roc_ch = curves_df[(curves_df["metric"] == "ROC") & (curves_df["model_id"].str.contains("7gene_panel"))]
ax4A.plot(roc_ch["curve_x"], roc_ch["curve_y"], lw=2.5, color="#111111", ls="--", label=f"Frozen 7-Gene Panel: {roc_ch['estimate'].iloc[0]:.3f}")
ax4A.plot([0, 1], [0, 1], ls=":", color="gray", lw=0.9)
ax4A.set_xlabel("False Positive Rate (1 - Specificity)")
ax4A.set_ylabel("True Positive Rate (Sensitivity)")
ax4A.set_title("A. 7-Algorithm 5×5 CV ROC (Discovery GSE246622)", pad=8)
ax4A.legend(frameon=False, fontsize=7.0, loc="lower right")

ax4B = fig4.add_subplot(gs4[0, 1])
ax4B.errorbar(pars_df["k_genes"], pars_df["L2_Ridge_CV_AUC_mean"], yerr=pars_df["L2_Ridge_CV_AUC_sd"] / np.sqrt(5),
              marker="o", lw=1.9, color=NPG["red"], capsize=3, label="L2 Ridge LogReg (CV Mean ± SE)")
ax4B.errorbar(pars_df["k_genes"], pars_df["ElasticNet_CV_AUC_mean"], yerr=pars_df["ElasticNet_CV_AUC_sd"] / np.sqrt(5),
              marker="s", lw=1.6, color=NPG["blue"], capsize=3, label="ElasticNet LogReg (CV Mean ± SE)")
ax4B.plot(pars_df["k_genes"], pars_df["RF_CV_AUC_mean"], marker="^", lw=1.5, ls="--", color=NPG["teal"], label="Random Forest (CV Mean)")
ax4B.axvline(7, color=NPG["crimson"], ls=":", lw=1.5)
ax4B.text(7.6, 0.873, "Locked Panel\nk = 7 (86% fewer)", color=NPG["crimson"], fontsize=7.8, fontweight="bold")
ax4B.set_xscale("log")
ax4B.xaxis.set_minor_locator(mticker.NullLocator())
ax4B.set_xticks([3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 50])
ax4B.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
ax4B.set_xlabel("Number of Features Selected Strictly In-Fold (k)")
ax4B.set_ylabel("5×5 CV ROC-AUC")
ax4B.set_title("B. In-Fold Parsimony Curve (50-Gene Pool)", pad=8)
ax4B.legend(frameon=False, fontsize=7.2, loc="lower right")

ax4C = fig4.add_subplot(gs4[0, 2])
top15 = cons_df.head(15)
hm = top15[["LASSO_NormCoef", "ElasticNet_NormCoef", "RF_NormImp", "XGB_NormImp"]].to_numpy(dtype=float)
im4C = ax4C.imshow(hm, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=1.0)
ax4C.set_yticks(range(len(top15)))
ax4C.set_yticklabels([f"{r.GeneSymbol} ({'↑' if r.Direction=='Up_in_Severe' else '↓'})" for _, r in top15.iterrows()], fontsize=7.6)
ax4C.set_xticks(range(4)); ax4C.set_xticklabels(["LASSO", "ElasticNet", "RF", "XGBoost"], fontsize=8.0)
ax4C.axhline(6.5, color=NPG["blue"], lw=1.6, ls="--")
for i in range(hm.shape[0]):
    for j in range(hm.shape[1]):
        ax4C.text(j, i, f"{hm[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="white" if hm[i, j] > 0.62 else "black")
ax4C.set_title("C. 4-Algorithm Cross-Fold Consensus (Top 7 Locked)", pad=8)
plt.colorbar(im4C, ax=ax4C, fraction=0.045, pad=0.03, label="Norm. Importance")

ax4D = fig4.add_subplot(gs4[1, 0])
dca_d = curves_df[curves_df["metric"] == "DCA_NetBenefit"]
brier_c = float(perf_df[perf_df["model_id"] == "L2_Ridge_LogReg_7gene_panel"]["brier_score"].values[0])
cal_d246 = cal_df[cal_df["cohort_task"] == "GSE246622_Discovery_OOF"].iloc[0]
ax4D.plot(dca_d["curve_x"], dca_d["curve_y"], color=NPG["red"], lw=2.2, label="Frozen 7-Gene Panel (OOF)")
ax4D.plot(dca_d["curve_x"], dca_d["baseline"], color=NPG["blue"], lw=1.4, ls="--", label="Treat All (Hospitalize All)")
ax4D.axhline(0, color="#374151", lw=1.1, ls=":", label="Treat None")
ax4D.set_xlim(0.05, 0.85); ax4D.set_ylim(-0.05, 0.42)
ax4D.set_xlabel("High-Risk Threshold Probability")
ax4D.set_ylabel("Net Clinical Benefit")
ax4D.set_title(f"D. Discovery OOF DCA (Brier={brier_c:.3f}, BSS={cal_d246['Raw_BSS']:+.2f}, Slope={cal_d246['Cal_Slope']:.2f})", pad=8)
ax4D.legend(frameon=False, fontsize=7.4, loc="upper right")

ax4E = fig4.add_subplot(gs4[1, 1])
sv_mat = shap_df[[f"SHAP_{g}" for g in panel_genes]].to_numpy(dtype=float)
mean_abs = np.abs(sv_mat).mean(axis=0)
order_s = np.argsort(mean_abs)
ph_prim_idx = shap_df.index.tolist()
Xp_raw = e_246.loc[panel_genes, ph_prim_idx].T.to_numpy(dtype=float)
Xp_z = (Xp_raw - Xp_raw.mean(axis=0)) / (Xp_raw.std(axis=0) + 1e-8)
rng_j = np.random.default_rng(SEED)
for yp, fi in enumerate(order_s):
    sc_e = ax4E.scatter(sv_mat[:, fi], yp + rng_j.normal(0, 0.14, size=len(sv_mat)),
                        c=np.clip(Xp_z[:, fi], -2.2, 2.2), cmap="coolwarm", vmin=-2.2, vmax=2.2, s=14, alpha=0.84, edgecolors="none")
ax4E.axvline(0, color="gray", lw=0.9, ls="--")
ax4E.set_yticks(range(len(order_s)))
ax4E.set_yticklabels([f"{panel_genes[i]} ({mean_abs[i]:.2f})" for i in order_s], fontsize=8.0)
ax4E.set_xlabel("SHAP Value (Impact on Log-Odds of Severe RSV)")
ax4E.set_title("E. Global SHAP Summary (Frozen 7-Gene Panel)", pad=8)
cbar_e = plt.colorbar(sc_e, ax=ax4E, fraction=0.045, pad=0.03)
cbar_e.set_label("Gene Z-score (Low → High)", fontsize=7.5)

# Panel F: Exact Frozen_Prob aligned to LinearExplainer (Fixes R2 mismatch!)
ax4F = fig4.add_subplot(gs4[1, 2])
y_p = shap_df["True_Severe"].to_numpy()
oof_p = shap_df["OOF_Prob"].to_numpy()
frz_p = shap_df["Frozen_Prob"].to_numpy()
sev_i = int(np.where(y_p == 1)[0][np.argmax(oof_p[y_p == 1])])
mild_i = int(np.where(y_p == 0)[0][np.argmin(oof_p[y_p == 0])])
yb = np.arange(len(order_s))
hb = 0.36
ax4F.barh(yb + hb / 2, sv_mat[sev_i, order_s], height=hb, color=NPG["red"], alpha=0.92,
          label=f"Severe ({shap_df.index[sev_i]}, P_frozen={frz_p[sev_i]:.2f})")
ax4F.barh(yb - hb / 2, sv_mat[mild_i, order_s], height=hb, color=NPG["blue"], alpha=0.92,
          label=f"Mild ({shap_df.index[mild_i]}, P_frozen={frz_p[mild_i]:.2f})")
ax4F.axvline(0, color="gray", lw=0.9, ls="--")
ax4F.set_yticks(yb); ax4F.set_yticklabels([panel_genes[i] for i in order_s], fontsize=8.0)
ax4F.set_ylim(-1.25, len(order_s) - 0.35)
ax4F.set_xlabel("Per-Patient SHAP Contribution (Log-Odds)")
ax4F.set_title("F. Individual Patient SHAP Attribution (Frozen Model)", pad=8)
ax4F.legend(frameon=False, fontsize=7.2, loc="lower center", ncol=1)

save_pub(fig4, "Fig4_ML_Benchmark_Parsimony_DCA_and_SHAP")

# ==============================================================================
# FIGURE 5: Label-Blind External ROC, Full 6-Model H2H, Raw+Recalibrated DCA & OOF Forest
# ==============================================================================
print(">>> Rendering Fig 5 (Label-Blind External Validation, 6-Model H2H, Recalibrated DCA & OOF aOR)...", flush=True)
INTERCEPT = float(spec["intercept"])
COEFS = np.array([spec["coefficients_standardized"][g] for g in panel_genes], dtype=np.float64)


def score_linear(edf, sids, ref_ids=None):
    ref_ids = ref_ids if ref_ids is not None else sids
    sr = edf.loc[panel_genes, ref_ids].to_numpy(dtype=np.float64)
    mu = sr.mean(axis=1, keepdims=True); sd = sr.std(axis=1, keepdims=True) + 1e-8
    sx = edf.loc[panel_genes, sids].to_numpy(dtype=np.float64)
    logit = INTERCEPT + COEFS @ ((sx - mu) / sd)
    prob = 1.0 / (1.0 + np.exp(-np.clip(logit, -30, 30)))
    return logit, prob


def compute_dca(y_t, y_p, thrs):
    n = len(y_t); prev = float(y_t.mean())
    nm, na = [], []
    for pt in thrs:
        pr = (y_p >= pt).astype(int)
        w = pt / (1.0 - pt)
        nm.append(((pr == 1) & (y_t == 1)).sum() / n - ((pr == 1) & (y_t == 0)).sum() / n * w)
        na.append(prev - (1.0 - prev) * w)
    return np.array(nm), np.array(na)


e_188 = pd.read_pickle(MAT_DIR / "GSE188427_gene_expr.pkl"); p_188 = pd.read_csv(MAT_DIR / "GSE188427_pheno.csv").set_index("GSM")
e_105 = pd.read_pickle(MAT_DIR / "GSE105450_gene_expr.pkl"); p_105 = pd.read_csv(MAT_DIR / "GSE105450_pheno.csv").set_index("GSM")
e_770 = pd.read_pickle(MAT_DIR / "GSE77087_gene_expr.pkl"); p_770 = pd.read_csv(MAT_DIR / "GSE77087_pheno.csv").set_index("GSM")
e_389a = pd.read_pickle(MAT_DIR / "GSE38900-GPL6884_gene_expr.pkl"); p_389a = pd.read_csv(MAT_DIR / "GSE38900-GPL6884_pheno.csv").set_index("GSM")
e_977b = pd.read_pickle(MAT_DIR / "GSE97741_gene_expr.pkl"); p_977b = pd.read_csv(MAT_DIR / "GSE97741_pheno.csv").set_index("GSM")
e_977n = pd.read_pickle(MAT_DIR / "GSE97742_gene_expr.pkl"); p_977n = pd.read_csv(MAT_DIR / "GSE97742_pheno.csv").set_index("GSM")
e_696 = pd.read_pickle(MAT_DIR / "GSE69606_gene_expr.pkl"); p_696 = pd.read_csv(MAT_DIR / "GSE69606_pheno.csv").set_index("GSM")

p_188_d1 = p_188[(p_188["day"] == "Day 1") & (p_188["arm"].isin(["IN", "OUT"]))]
y_188 = (p_188_d1["arm"] == "IN").astype(int).to_numpy()
lg_188_d1, pr_188 = score_linear(e_188, p_188_d1.index.tolist())

p_105_ac = p_105[p_105["condition"].isin(["RSV Inpatient", "RSV Outpatient"])]
y_105 = (p_105_ac["condition"] == "RSV Inpatient").astype(int).to_numpy()
lg_105_ac, pr_105 = score_linear(e_105, p_105_ac.index.tolist())

p_770_ac = p_770[p_770["group"].isin(["Inpatient", "Outpatient"])]
y_770 = (p_770_ac["group"] == "Inpatient").astype(int).to_numpy()
lg_770_ac, pr_770 = score_linear(e_770, p_770_ac.index.tolist())

p_770_b15 = p_770_ac[p_770_ac["batch"] == 2015]
y_770_b15 = (p_770_b15["group"] == "Inpatient").astype(int).to_numpy()
lg_770_b15, pr_770_b15 = score_linear(e_770, p_770_b15.index.tolist())

fig5 = plt.figure(figsize=(18.6, 12.0), dpi=300)
gs5 = fig5.add_gridspec(2, 2, hspace=0.40, wspace=0.30)

# 5A: External ROC curves (Label-Blind!)
ax5A = fig5.add_subplot(gs5[0, 0])
for cname, yt, yp, col, ls, lbl in [
    ("GSE188427_Day1_IN_vs_OUT", y_188, pr_188, NPG["red"], "-", f"GSE188427 D1 (110 vs 37)"),
    ("GSE105450_IN_vs_OUT", y_105, pr_105, NPG["blue"], "-", f"GSE105450 Unsup. (56 vs 33)"),
    ("GSE77087_Full_IN_vs_OUT", y_770, pr_770, NPG["teal"], "-", f"GSE77087 Uncorr. (61 vs 20)"),
    ("GSE77087_Batch2015_Sensitivity", y_770_b15, pr_770_b15, NPG["coral"], "--", f"GSE77087 B2015 (5 vs 20)"),
]:
    fpr, tpr, _ = roc_curve(yt, yp)
    row_c = dim1_df[(dim1_df["cohort_task"] == cname) & (dim1_df["model_name"].str.contains("Ours"))].iloc[0]
    ax5A.plot(fpr, tpr, lw=2.1, ls=ls, color=col, label=f"{lbl}: {row_c['ROC_AUC']:.3f} {row_c['AUC_CI95']}")
ax5A.plot([0, 1], [0, 1], ls=":", color="gray", lw=0.9)
ax5A.set_xlabel("False Positive Rate (1 - Specificity)")
ax5A.set_ylabel("True Positive Rate (Sensitivity)")
ax5A.set_title("A. Zero-Retraining Label-Blind External Whole-Blood ROC", pad=8)
ax5A.legend(frameon=False, fontsize=7.0, loc="lower right")

# 5B: Full 6-Model Head-to-Head (including OLFM4!) across all 4 tasks
ax5B = fig5.add_subplot(gs5[0, 1])
cohorts_h = ["GSE188427_Day1_IN_vs_OUT", "GSE105450_IN_vs_OUT", "GSE77087_Full_IN_vs_OUT", "GSE77087_Batch2015_Sensitivity"]
short_ch = [f"GSE188427\n(110 vs 37)", f"GSE105450\n(56 vs 33)", f"GSE77087 Full\n(61 vs 20)", f"GSE77087 B2015\n(5 vs 20)"]
models_h = ["Frozen_7Gene_Panel (Ours)", "Prior_CD79A_GADD45A", "Prior_TCN2_LY6E", "Prior_IFI27_only", "Prior_TypeI_IFN_4gene", "Prior_OLFM4_only"]
mlbls = ["7-Gene Panel (Ours)", "CD79A+GADD45A", "TCN2+LY6E", "IFI27 alone", "Type I IFN (4-gene)", "OLFM4 alone"]
mcols = [NPG["red"], NPG["blue"], NPG["teal"], NPG["slate"], NPG["coral"], NPG["amber"]]
xp = np.arange(len(cohorts_h)); wb = 0.132
for im, (mk, ml, mc) in enumerate(zip(models_h, mlbls, mcols)):
    sub_rows = [dim1_df[(dim1_df["cohort_task"] == c) & (dim1_df["model_name"] == mk)].iloc[0] for c in cohorts_h]
    vals = [float(r["ROC_AUC"]) for r in sub_rows]
    pvals = [float(r["p_paired_bootstrap_vs_Ours"]) if not pd.isna(r["p_paired_bootstrap_vs_Ours"]) else 1.0 for r in sub_rows]
    off = (im - 2.5) * wb
    ax5B.bar(xp + off, vals, width=wb * 0.90, color=mc, label=ml, alpha=0.92)
    for bx, bv, pv in zip(xp + off, vals, pvals):
        star = "**" if pv < 0.01 else ("*" if pv < 0.05 else "")
        ax5B.text(bx, bv + 0.012, f"{bv:.2f}{star}", ha="center", va="bottom", fontsize=5.8,
                  rotation=90 if im > 0 else 0, fontweight="bold" if (im == 0 or star) else "normal")
ax5B.axhline(0.5, color="gray", ls=":", lw=0.9)
ax5B.set_ylim(0.32, 1.12); ax5B.set_xticks(xp); ax5B.set_xticklabels(short_ch, fontsize=7.6)
ax5B.set_ylabel("External ROC-AUC (Zero Retraining)")
ax5B.set_title("B. Head-to-Head vs 5 Published Signatures (*p<0.05, **p<0.01)", pad=8)
ax5B.legend(frameon=False, fontsize=6.6, loc="upper right", ncol=2)

# 5C: External DCA — Transparently showing BOTH Raw Frozen and 1-Parameter Intercept-Recalibrated Curves!
ax5C = fig5.add_subplot(gs5[1, 0])
dca_t = np.linspace(0.10, 0.85, 76)
citl_105 = float(cal_df.loc[cal_df["cohort_task"] == "GSE105450_IN_vs_OUT", "CITL"].values[0])
citl_770 = float(cal_df.loc[cal_df["cohort_task"] == "GSE77087_Full_IN_vs_OUT", "CITL"].values[0])
pr_105_rec = 1.0 / (1.0 + np.exp(-np.clip(lg_105_ac + citl_105, -30, 30)))
pr_770_rec = 1.0 / (1.0 + np.exp(-np.clip(lg_770_ac + citl_770, -30, 30)))

nb105_raw, nba105 = compute_dca(y_105, pr_105, dca_t)
nb105_rec, _ = compute_dca(y_105, pr_105_rec, dca_t)
nb770_raw, nba770 = compute_dca(y_770, pr_770, dca_t)
nb770_rec, _ = compute_dca(y_770, pr_770_rec, dca_t)

ax5C.plot(dca_t, nb770_rec, color=NPG["teal"], lw=2.2, label="GSE77087 Recalibrated (BSS=+0.10)")
ax5C.plot(dca_t, nb770_raw, color=NPG["teal"], lw=1.3, ls="-.", alpha=0.80, label="GSE77087 Raw Frozen (BSS=-0.50)")
ax5C.plot(dca_t, nba770, color=NPG["teal"], lw=1.0, ls=":", alpha=0.65, label="Treat All: GSE77087 (prev=75.3%)")

ax5C.plot(dca_t, nb105_rec, color=NPG["blue"], lw=2.2, label="GSE105450 Recalibrated (BSS=+0.03)")
ax5C.plot(dca_t, nb105_raw, color=NPG["blue"], lw=1.3, ls="-.", alpha=0.80, label="GSE105450 Raw Frozen (BSS=-0.08)")
ax5C.plot(dca_t, nba105, color=NPG["blue"], lw=1.0, ls=":", alpha=0.65, label="Treat All: GSE105450 (prev=62.9%)")

ax5C.axhline(0, color="black", ls="--", lw=0.9, label="Treat None")
ax5C.set_xlim(0.10, 0.85); ax5C.set_ylim(-0.06, 0.78)
ax5C.set_xlabel("High-Risk Threshold Probability")
ax5C.set_ylabel("Net Clinical Benefit")
ax5C.set_title("C. External DCA: Raw Frozen vs Intercept-Recalibrated Curves", pad=8)
ax5C.legend(frameon=False, fontsize=6.6, loc="upper right")

# 5D: Multivariable Age/Sex-Adjusted Forest Plot (TRUE OOF Discovery aOR + Label-Blind External!)
ax5D = fig5.add_subplot(gs5[1, 1])
mvs = mv_df[mv_df["Variable"] == "Host_7Gene_Score_perSD"].reset_index(drop=True)
yf = np.arange(len(mvs))[::-1]
for ir, r in mvs.iterrows():
    yp = yf[ir]
    ax5D.errorbar(r["Adj_OR"], yp, xerr=[[r["Adj_OR"] - r["CI95_Low"]], [r["CI95_High"] - r["Adj_OR"]]],
                  fmt="s", color=NPG["red"] if "External" in r["Cohort"] else NPG["blue"], markersize=7.5, capsize=4, lw=1.9)
    p_s = f"p={r['p_value']:.1e}" if r["p_value"] < 0.001 else f"p={r['p_value']:.3f}"
    ax5D.text(r["CI95_High"] * 1.12, yp, f"aOR={r['Adj_OR']:.2f} ({r['CI95_Low']:.2f}–{r['CI95_High']:.2f})\n{p_s}", va="center", fontsize=7.5)
ax5D.axvline(1.0, color="gray", ls="--", lw=1.0)
ax5D.set_xscale("log")
ax5D.set_yticks(yf); ax5D.set_yticklabels([f"{r['Cohort']}\n(n={r['n']})" for _, r in mvs.iterrows()], fontsize=8.1)
ax5D.set_xlim(0.8, max(mvs["CI95_High"]) * 5.2); ax5D.set_ylim(-0.6, len(mvs) - 0.4)
ax5D.set_xlabel("Age & Sex-Adjusted Odds Ratio per 1-SD 7-Gene Score (Log Scale)")
ax5D.set_title("D. Age/Sex-Independent Severity Risk (OOF Discovery & External)", pad=8)

save_pub(fig5, "Fig5_External_Severity_Head2Head_DCA_and_Forest")

# ==============================================================================
# FIGURE 6: Longitudinal (Paired Wilcoxon), Cross-Virus, Cross-Tissue/PBMC & 34/35 dZ
# ==============================================================================
print(">>> Rendering Fig 6 (Longitudinal Paired Wilcoxon, Cross-Virus, NP/PBMC & 34/35 dZ)...", flush=True)
lg_188, _ = score_linear(e_188, p_188.index.tolist(), ref_ids=p_188.index.tolist()); p_188["Risk"] = lg_188
lg_389, _ = score_linear(e_389a, p_389a.index.tolist(), ref_ids=p_389a.index.tolist()); p_389a["Risk"] = lg_389
lg_977b, _ = score_linear(e_977b, p_977b.index.tolist(), ref_ids=p_977b.index.tolist()); p_977b["Risk"] = lg_977b
lg_977n, _ = score_linear(e_977n, p_977n.index.tolist(), ref_ids=p_977n.index.tolist()); p_977n["Risk"] = lg_977n
lg_696, _ = score_linear(e_696, p_696.index.tolist(), ref_ids=p_696.index.tolist()); p_696["Risk"] = lg_696

fig6 = plt.figure(figsize=(18.6, 12.0), dpi=300)
gs6 = fig6.add_gridspec(2, 2, hspace=0.40, wspace=0.30)

ax6A = fig6.add_subplot(gs6[0, 0])
g6A = [
    ("HC", p_188.loc[p_188["arm"] == "HC", "Risk"].to_numpy(), NPG["slate"]),
    ("OUT\nD1", p_188.loc[(p_188["arm"] == "OUT") & (p_188["day"] == "Day 1"), "Risk"].to_numpy(), NPG["sky"]),
    ("OUT\nD30", p_188.loc[(p_188["arm"] == "OUT") & (p_188["day"] == "Day 30"), "Risk"].to_numpy(), NPG["mint"]),
    ("OUT\nD180", p_188.loc[(p_188["arm"] == "OUT") & (p_188["day"] == "Day 180"), "Risk"].to_numpy(), "#B0D9CE"),
    ("IN\nD1", p_188.loc[(p_188["arm"] == "IN") & (p_188["day"] == "Day 1"), "Risk"].to_numpy(), NPG["red"]),
    ("IN\nD30", p_188.loc[(p_188["arm"] == "IN") & (p_188["day"] == "Day 30"), "Risk"].to_numpy(), NPG["coral"]),
    ("IN\nD180", p_188.loc[(p_188["arm"] == "IN") & (p_188["day"] == "Day 180"), "Risk"].to_numpy(), "#F8C8B8"),
]
bp6A = ax6A.boxplot([x[1] for x in g6A], patch_artist=True, widths=0.58, showfliers=False, medianprops=dict(color="black", lw=1.4))
for patch, (_, _, c) in zip(bp6A["boxes"], g6A):
    patch.set_facecolor(c); patch.set_alpha(0.88)
ax6A.axhline(0, color="gray", ls=":", lw=0.9)
ax6A.set_xticklabels([f"{lbl}\n(n={len(arr)})" for lbl, arr, _ in g6A], fontsize=7.5)
pw_d30 = float(long_df.loc[long_df["Comparison"].str.contains("Day 30"), "p_Wilcoxon_Paired"].values[0])
ax6A.set_ylabel("Frozen 7-Gene Host Risk Logit")
ax6A.set_title(f"A. Longitudinal Recovery (GSE188427; Paired D1→D30 Wilcoxon p={pw_d30:.1e}, n=48)", pad=8)

ax6B = fig6.add_subplot(gs6[0, 1])
g6B = [
    ("Healthy", p_389a.loc[p_389a["source"].isin(["Dallas healthy control", "Finnish healthy control"]), "Risk"].to_numpy(), NPG["slate"]),
    ("RSV 1-2m\nFU", p_389a.loc[p_389a["source"] == "Dalls RSV 1-2 months follow up", "Risk"].to_numpy(), NPG["teal"]),
    ("Acute\nHRV", p_389a.loc[p_389a["source"] == "Dallas Acute HRV", "Risk"].to_numpy(), NPG["sky"]),
    ("Acute\nFluA", p_389a.loc[p_389a["source"] == "Dallas Influenza A", "Risk"].to_numpy(), NPG["coral"]),
    ("Acute\nRSV", p_389a.loc[p_389a["source"].isin(["Dallas  Acute RSV", "Finnish Acute RSV"]), "Risk"].to_numpy(), NPG["red"]),
]
bp6B = ax6B.boxplot([x[1] for x in g6B], patch_artist=True, widths=0.56, showfliers=False, medianprops=dict(color="black", lw=1.4))
for patch, (_, _, c) in zip(bp6B["boxes"], g6B):
    patch.set_facecolor(c); patch.set_alpha(0.88)
ax6B.axhline(0, color="gray", ls=":", lw=0.9)
ax6B.set_xticklabels([f"{lbl}\n(n={len(arr)})" for lbl, arr, _ in g6B], fontsize=7.8)
p_rv_hc = float(stats.mannwhitneyu(g6B[4][1], g6B[0][1]).pvalue)
p_rv_hrv = float(stats.mannwhitneyu(g6B[4][1], g6B[2][1]).pvalue)
ax6B.set_ylabel("Frozen 7-Gene Host Risk Logit")
ax6B.set_title(f"B. Cross-Virus Boundary (GSE38900; vs HC p={p_rv_hc:.1e}, vs HRV p={p_rv_hrv:.2f})", pad=8)

ax6C = fig6.add_subplot(gs6[1, 0])
p696_ac = p_696[p_696["acute or recovery"] == "acute"]
g6C = [
    ("Blood\nDC", p_977b.loc[p_977b["source"] == "Vietnam whole blood discharge RSVsi", "Risk"].to_numpy(), NPG["mint"]),
    ("Blood\nAc", p_977b.loc[p_977b["source"] == "Vietnam whole blood acute RSVsi", "Risk"].to_numpy(), NPG["red"]),
    ("NP Swab\nDC", p_977n.loc[p_977n["source"] == "Vietnam nasopharyngeal swabs discharge RSVsi", "Risk"].to_numpy(), "#B0D9CE"),
    ("NP Swab\nAc", p_977n.loc[p_977n["source"] == "Vietnam nasopharyngeal swabs acute RSVsi", "Risk"].to_numpy(), NPG["amber"]),
    ("PBMC\nRec", p_696.loc[p_696["acute or recovery"] == "recovery", "Risk"].to_numpy(), NPG["slate"]),
    ("PBMC\nMild", p696_ac.loc[p696_ac["disease"] == "mild", "Risk"].to_numpy(), NPG["sky"]),
    ("PBMC\nMod", p696_ac.loc[p696_ac["disease"] == "moderate", "Risk"].to_numpy(), NPG["coral"]),
    ("PBMC\nSev", p696_ac.loc[p696_ac["disease"] == "severe", "Risk"].to_numpy(), NPG["crimson"]),
]
bp6C = ax6C.boxplot([x[1] for x in g6C], patch_artist=True, widths=0.58, showfliers=False, medianprops=dict(color="black", lw=1.4))
for patch, (_, _, c) in zip(bp6C["boxes"], g6C):
    patch.set_facecolor(c); patch.set_alpha(0.88)
ax6C.axvline(2.5, color="gray", ls="--", lw=0.85); ax6C.axvline(4.5, color="gray", ls="--", lw=0.85)
ax6C.set_xticklabels([f"{lbl}\n(n={len(arr)})" for lbl, arr, _ in g6C], fontsize=7.3)
ax6C.set_ylabel("Frozen 7-Gene Host Risk Logit")
ax6C.set_title("C. Blood (Wilcoxon p=0.0006) vs NP Swab (Inverted) & PBMC (AUC=1.00*)", pad=8)

ax6D = fig6.add_subplot(gs6[1, 1])
dz_cols = ["GSE246622_dZ", "GSE188427_dZ", "GSE105450_dZ", "GSE77087_dZ", "GSE69606_PBMC_dZ"]
dz_mat = gene_dir_df[dz_cols].to_numpy(dtype=float)
im6D = ax6D.imshow(dz_mat, aspect="auto", cmap="RdBu_r", vmin=-1.4, vmax=1.4)
ax6D.set_yticks(range(len(panel_genes)))
ax6D.set_yticklabels([f"{g} (β={spec['coefficients_standardized'][g]:+.2f})" for g in panel_genes], fontsize=8.2)
ax6D.set_xticks(range(len(dz_cols)))
ax6D.set_xticklabels(["GSE246622\n(RNA-seq)", "GSE188427\n(Affy WB)", "GSE105450\n(Illu WB)", "GSE77087\n(Illu WB)", "GSE69606\n(Affy PBMC)"], fontsize=7.8)
for i in range(dz_mat.shape[0]):
    for j in range(dz_mat.shape[1]):
        v = dz_mat[i, j]
        ax6D.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white" if abs(v) > 0.75 else "black")
ax6D.set_title("D. 7-Gene Cross-Cohort Direction Concordance (34/35 = 97.1%)", pad=8)
plt.colorbar(im6D, ax=ax6D, fraction=0.045, pad=0.03, label="Standardized Effect (dZ)")

save_pub(fig6, "Fig6_Longitudinal_Specificity_CrossTissue_and_Concordance")

# ==============================================================================
# FIGURE S1: Supplementary Multi-Cohort QC (Unsupervised GSE105450 & True Uncorrected GSE77087!)
# ==============================================================================
print(">>> Rendering Fig S1 (Label-Blind GSE105450 PCA & True Uncorrected GSE77087 PCA)...", flush=True)
figS1 = plt.figure(figsize=(16.8, 5.6), dpi=300)
gsS1 = figS1.add_gridspec(1, 3, wspace=0.32)

axS1A = figS1.add_subplot(gsS1[0, 0])
e246_ac = e_246[ph_ac.index]
top1000 = e246_ac.var(axis=1).sort_values(ascending=False).head(1000).index
X_pca1 = PCA(n_components=2, random_state=SEED).fit_transform(e246_ac.loc[top1000].T)
for lbl, col in [("2 - Mild", NPG["sky"]), ("3 - Moderate", NPG["coral"]), ("4 - Severe", NPG["red"])]:
    m = (ph_ac[sev_col] == lbl).to_numpy()
    axS1A.scatter(X_pca1[m, 0], X_pca1[m, 1], c=col, s=16, alpha=0.82, label=f"{lbl[4:]} (n={m.sum()})")
axS1A.set_xlabel("PC1"); axS1A.set_ylabel("PC2")
axS1A.set_title("A. Discovery GSE246622 Acute PCA (n=257)", pad=8)
axS1A.legend(frameon=False, fontsize=7.5)

axS1B = figS1.add_subplot(gsS1[0, 1])
z105 = ((e_105.T - e_105.T.mean(axis=0)) / (e_105.T.std(axis=0) + 1e-8)).to_numpy(dtype=np.float64)
X_pca2 = PCA(n_components=2, random_state=SEED).fit_transform(z105)
p_pc1_105 = float(stats.kruskal(X_pca2[p_105["cohort"] == "Discovery", 0], X_pca2[p_105["cohort"] == "Validation", 0]).pvalue)
p_pc2_105 = float(stats.kruskal(X_pca2[p_105["cohort"] == "Discovery", 1], X_pca2[p_105["cohort"] == "Validation", 1]).pvalue)
for coh, col in [("Discovery", NPG["blue"]), ("Validation", NPG["teal"])]:
    m = (p_105["cohort"] == coh).to_numpy()
    axS1B.scatter(X_pca2[m, 0], X_pca2[m, 1], c=col, s=18, alpha=0.82, label=f"{coh} sub-cohort (n={m.sum()})")
axS1B.set_xlabel(f"PC1 (p={p_pc1_105:.3f})"); axS1B.set_ylabel(f"PC2 (p={p_pc2_105:.3f})")
axS1B.set_title("B. GSE105450 Unsupervised Batch PCA", pad=8)
axS1B.legend(frameon=False, fontsize=7.5)

# S1C: True UNCORRECTED GSE77087 full-transcriptome standardized PCA matching step11 PC1 p=8.64e-18!
axS1C = figS1.add_subplot(gsS1[0, 2])
z770 = ((e_770.T - e_770.T.mean(axis=0)) / (e_770.T.std(axis=0) + 1e-8)).to_numpy(dtype=np.float64)
X_pca3 = PCA(n_components=2, random_state=SEED).fit_transform(z770)
p_pc1_770 = float(stats.kruskal(X_pca3[p_770["batch"] == 2011, 0], X_pca3[p_770["batch"] == 2015, 0]).pvalue)
combos = [
    (2011, "Inpatient", NPG["red"], "o", "2011 Inpatient"),
    (2011, "Healthy control", NPG["coral"], "^", "2011 Healthy"),
    (2015, "Inpatient", NPG["blue"], "s", "2015 Inpatient"),
    (2015, "Outpatient", NPG["teal"], "D", "2015 Outpatient"),
    (2015, "Healthy control", NPG["slate"], "^", "2015 Healthy"),
]
for b_yr, grp, col, mk, lbl in combos:
    m = ((p_770["batch"] == b_yr) & (p_770["group"] == grp)).to_numpy()
    if m.sum() > 0:
        axS1C.scatter(X_pca3[m, 0], X_pca3[m, 1], c=col, marker=mk, s=22, alpha=0.88, label=f"{lbl} (n={m.sum()})")
axS1C.set_xlabel(f"PC1 (Uncorrected Batch Separation p={p_pc1_770:.2e})"); axS1C.set_ylabel("PC2")
axS1C.set_title("C. GSE77087 Uncorrected Batch–Severity Audit", pad=8)
axS1C.legend(frameon=False, fontsize=7.0, loc="best")

save_pub(figS1, "FigS1_MultiCohort_QC_and_GSE77087_Batch_Confounding")

print(f"\nSTAGE 16 (MAJOR REVISION v2) COMPLETE! Dynamic PCA checks: GSE105450 PC1 p={p_pc1_105:.3f}, GSE77087 PC1 p={p_pc1_770:.2e}")
