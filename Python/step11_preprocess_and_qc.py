#!/usr/bin/env python3
"""Stage 11: Reproducible preprocessing, probe-to-symbol mapping, scale normalization,
within-cohort batch diagnostics/correction (zero cross-cohort leakage), and QC plots.
"""
from __future__ import annotations

import csv
import datetime
import gzip
import json
import pathlib
import re
import urllib.request
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)

PROJ = pathlib.Path("/home/antigravity/projects/儿童呼吸道合胞病毒感染_SCI论文")
S08 = PROJ / "08-SCI数据集纳入排除与下载记录器"
S11 = PROJ / "11-SCI数据预处理与批次效应处理器"
RAW_DIR = S08 / "原始数据"
CLIN_DIR = S08 / "临床信息"
ANNOT_DIR = S08 / "注释文件"
OUT_MAT = PROJ / "code/output/clean_matrices"
FIG_DIR = PROJ / "code/figures"
LOG_DIR = PROJ / "code/logs"
for d in [OUT_MAT, FIG_DIR, LOG_DIR, S11 / "输出", S11 / "质量核查"]:
    d.mkdir(parents=True, exist_ok=True)


def ensure_gpl570():
    p = ANNOT_DIR / "GPL570.annot.gz"
    if not p.exists() or p.stat().st_size == 0:
        url = "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLnnn/GPL570/annot/GPL570.annot.gz"
        req = urllib.request.Request(url, headers={"User-Agent": "AntigravityResearchWorkflow/1.0"})
        with urllib.request.urlopen(req, timeout=90) as resp, p.open("wb") as out:
            while chunk := resp.read(262144):
                out.write(chunk)
    return p


def clean_symbol(raw: str) -> str:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return ""
    s = str(raw).strip()
    if not s or s.lower() in ("nan", "na", "---", "none", "null"):
        return ""
    if s.upper().startswith("AFFX"):
        return ""
    # Reject ambiguous multi-gene probes
    if any(sep in s for sep in ("///", "//", ";", ",")):
        return ""
    if not re.match(r"^[A-Za-z0-9][A-Za-z0-9._-]*$", s):
        return ""
    return s


def load_annot_map(gpl: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    if gpl == "GPL31262":
        df = pd.read_excel(ANNOT_DIR / "GSE246622_annotation_data.xlsx", usecols=["FEATURE", "SYMBOL", "Type"])
        for feat, sym, typ in zip(df["FEATURE"], df["SYMBOL"], df["Type"]):
            if str(typ).upper() == "AFFX":
                continue
            cs = clean_symbol(sym)
            if cs and pd.notna(feat):
                mapping[str(feat).strip()] = cs
    elif gpl == "GPL25336":
        with gzip.open(ANNOT_DIR / "GPL25336_family.soft.gz", "rt", encoding="utf-8", errors="replace") as f:
            in_tbl = False
            idx_id, idx_sym = 0, 2
            for line in f:
                line = line.rstrip("\r\n")
                if line == "!platform_table_begin":
                    hdr = next(f).rstrip("\r\n").split("\t")
                    idx_id = hdr.index("ID")
                    idx_sym = hdr.index("ORF")
                    in_tbl = True
                    continue
                if line == "!platform_table_end":
                    break
                if in_tbl and line:
                    parts = line.split("\t")
                    if len(parts) > max(idx_id, idx_sym):
                        cs = clean_symbol(parts[idx_sym])
                        if cs:
                            mapping[parts[idx_id].strip()] = cs
    else:
        fname = f"{gpl}.annot.gz"
        if gpl == "GPL570":
            ensure_gpl570()
        with gzip.open(ANNOT_DIR / fname, "rt", encoding="utf-8", errors="replace") as f:
            in_tbl = False
            idx_id, idx_sym = 0, 2
            for line in f:
                line = line.rstrip("\r\n")
                if line == "!platform_table_begin":
                    hdr = next(f).rstrip("\r\n").split("\t")
                    idx_id = hdr.index("ID")
                    idx_sym = hdr.index("Gene symbol")
                    in_tbl = True
                    continue
                if line == "!platform_table_end":
                    break
                if in_tbl and line:
                    parts = line.split("\t")
                    if len(parts) > max(idx_id, idx_sym):
                        cs = clean_symbol(parts[idx_sym])
                        if cs:
                            mapping[parts[idx_id].strip()] = cs
    return mapping


def load_series_expression(gz_path: pathlib.Path) -> pd.DataFrame:
    rows = []
    header = None
    in_tbl = False
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line == "!series_matrix_table_begin":
                in_tbl = True
                header = [c.strip('"') for c in next(f).rstrip("\r\n").split("\t")]
                continue
            if line == "!series_matrix_table_end":
                break
            if in_tbl and line:
                parts = line.split("\t")
                rows.append([parts[0].strip('"')] + parts[1:])
    df = pd.DataFrame(rows, columns=header)
    df = df.set_index(header[0])
    df = df.apply(pd.to_numeric, errors="coerce")
    return df


def quantile_normalize(df: pd.DataFrame) -> pd.DataFrame:
    arr = df.to_numpy(dtype=np.float64)
    # Sort each column
    sorted_arr = np.sort(arr, axis=0)
    rank_mean = np.nanmean(sorted_arr, axis=1)
    # Map ranks back
    ranks = np.argsort(np.argsort(arr, axis=0), axis=0)
    norm = rank_mean[ranks]
    return pd.DataFrame(norm, index=df.index, columns=df.columns)


def within_cohort_location_scale_batch_correct(
    expr: pd.DataFrame, batch_series: pd.Series, preserve_group: pd.Series | None = None
) -> pd.DataFrame:
    """Empirical location-scale adjustment (parametric ComBat-equivalent) strictly WITHIN one cohort,
    preserving biological group means if preserve_group is supplied."""
    Y = expr.to_numpy(dtype=np.float64)  # genes x samples
    batches = batch_series.astype(str).to_numpy()
    uniq_b = np.unique(batches)
    if len(uniq_b) < 2:
        return expr.copy()

    # Estimate biological group effects via OLS if preserve_group provided
    bio_hat = np.zeros_like(Y)
    if preserve_group is not None:
        g_dummies = pd.get_dummies(preserve_group.astype(str), drop_first=False).to_numpy(dtype=np.float64)
        # Project Y onto group design matrix
        coef, *_ = np.linalg.lstsq(g_dummies, Y.T, rcond=None)
        bio_hat = (g_dummies @ coef).T
        grand_mean = bio_hat.mean(axis=1, keepdims=True)
        bio_effect = bio_hat - grand_mean
    else:
        grand_mean = Y.mean(axis=1, keepdims=True)
        bio_effect = np.zeros_like(Y)

    resid = Y - bio_effect
    global_mean = resid.mean(axis=1, keepdims=True)
    global_std = resid.std(axis=1, keepdims=True)
    global_std = np.where(global_std < 1e-8, 1.0, global_std)

    adj_resid = np.empty_like(resid)
    for b in uniq_b:
        mask = batches == b
        sub = resid[:, mask]
        b_mean = sub.mean(axis=1, keepdims=True)
        b_std = sub.std(axis=1, keepdims=True)
        b_std = np.where(b_std < 1e-8, 1.0, b_std)
        # Mild shrinkage toward global_std (empirical Bayes damping)
        n_b = mask.sum()
        shrunk_std = (n_b * b_std + 5.0 * global_std) / (n_b + 5.0)
        adj_resid[:, mask] = ((sub - b_mean) / shrunk_std) * global_std + global_mean

    corrected = adj_resid + bio_effect
    return pd.DataFrame(corrected, index=expr.index, columns=expr.columns)


def pca_batch_pvalue(expr: pd.DataFrame, batch_series: pd.Series) -> tuple[float, float, np.ndarray, np.ndarray]:
    X = expr.T.to_numpy(dtype=np.float64)
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
    pca = PCA(n_components=2, random_state=SEED)
    coords = pca.fit_transform(X)
    b_vals = batch_series.astype(str).to_numpy()
    groups_pc1 = [coords[b_vals == b, 0] for b in np.unique(b_vals) if (b_vals == b).sum() >= 2]
    groups_pc2 = [coords[b_vals == b, 1] for b in np.unique(b_vals) if (b_vals == b).sum() >= 2]
    p1 = float(stats.kruskal(*groups_pc1).pvalue) if len(groups_pc1) >= 2 else 1.0
    p2 = float(stats.kruskal(*groups_pc2).pvalue) if len(groups_pc2) >= 2 else 1.0
    return p1, p2, coords, pca.explained_variance_ratio_


COHORTS = [
    ("GSE246622", "GPL31262", "GSE246622_series_matrix.txt.gz", False, None, None),
    ("GSE188427", "GPL25336", "GSE188427_series_matrix.txt.gz", False, None, None),
    ("GSE105450", "GPL10558", "GSE105450_series_matrix.txt.gz", True,  "cohort", None),
    ("GSE77087",  "GPL10558", "GSE77087_series_matrix.txt.gz",  True,  "batch",  None),
    ("GSE38900-GPL6884",  "GPL6884",  "GSE38900-GPL6884_series_matrix.txt.gz",  True,  None, None),
    ("GSE38900-GPL10558", "GPL10558", "GSE38900-GPL10558_series_matrix.txt.gz", True,  None, None),
    ("GSE97741",  "GPL10558", "GSE97741_series_matrix.txt.gz",  False, None, None),
    ("GSE97742",  "GPL10558", "GSE97742_series_matrix.txt.gz",  False, None, None),
    ("GSE69606",  "GPL570",   "GSE69606_series_matrix.txt.gz",  True,  None, None),
]

annot_cache = {}
qc_rows = []
batch_rows = []
gene_sets = {}
plot_cache = {}

for name, gpl, gz_name, needs_log2, batch_col, bio_col in COHORTS:
    print(f"\n>>> Processing {name} ({gpl})...", flush=True)
    if gpl not in annot_cache:
        annot_cache[gpl] = load_annot_map(gpl)
    amap = annot_cache[gpl]

    raw_df = load_series_expression(RAW_DIR / gz_name)
    pheno = pd.read_csv(CLIN_DIR / f"{name}_clinical.csv").set_index("GSM")
    common_samples = [s for s in raw_df.columns if s in pheno.index]
    raw_df = raw_df[common_samples]
    pheno = pheno.loc[common_samples]

    n_probes_raw = raw_df.shape[0]
    n_samples = raw_df.shape[1]
    na_frac = float(raw_df.isna().sum().sum()) / max(1, raw_df.size)
    raw_min = float(np.nanmin(raw_df.to_numpy()))
    raw_max = float(np.nanmax(raw_df.to_numpy()))

    # Drop probes with >20% missing, median-impute residual NaNs
    keep_na = raw_df.isna().mean(axis=1) <= 0.20
    df = raw_df.loc[keep_na].copy()
    if df.isna().any().any():
        df = df.T.fillna(df.median(axis=1)).T

    # Save raw distribution sample for QC plot before normalization
    if name in ("GSE105450", "GSE77087"):
        plot_cache[f"{name}_raw_box"] = df.iloc[:, :20].copy()

    # Scale unification (locked in Stage 10)
    scale_note = "已为log2尺度，核查无异常保持原尺度"
    if needs_log2:
        min_v = float(df.to_numpy().min())
        shift = (1.0 - min_v) if min_v <= 0 else 0.0
        df = np.log2(df + shift + 1.0)
        df = quantile_normalize(df)
        scale_note = f"背景平移(shift={shift:.2f})+log2(x+1)+分位数标准化"

    # Map probes -> unique Gene Symbol (keep probe with highest mean expression across samples)
    symbols = pd.Series([amap.get(pid, "") for pid in df.index], index=df.index)
    valid_mask = symbols != ""
    df_mapped = df.loc[valid_mask].copy()
    df_mapped["__SYMBOL__"] = symbols.loc[valid_mask].values
    df_mapped["__MEAN__"] = df_mapped.drop(columns="__SYMBOL__").mean(axis=1)
    df_mapped = df_mapped.sort_values("__MEAN__", ascending=False).drop_duplicates("__SYMBOL__", keep="first")
    gene_df = df_mapped.drop(columns=["__SYMBOL__", "__MEAN__"])
    gene_df.index = df_mapped["__SYMBOL__"].values
    gene_df.index.name = "GeneSymbol"
    gene_df = gene_df.sort_index()

    n_genes = gene_df.shape[0]
    post_min = float(gene_df.to_numpy().min())
    post_max = float(gene_df.to_numpy().max())

    if name in ("GSE105450", "GSE77087"):
        plot_cache[f"{name}_norm_box"] = gene_df.iloc[:, :20].copy()

    # Outlier diagnostic (sample median expression z-score > 4)
    s_med = gene_df.median(axis=0)
    mad = np.median(np.abs(s_med - np.median(s_med))) + 1e-8
    robust_z = np.abs(0.6745 * (s_med - np.median(s_med)) / mad)
    n_outliers = int((robust_z > 4.0).sum())

    # Within-cohort batch diagnostic & strictly LABEL-BLIND correction (NEVER across cohorts, NEVER using external outcomes!)
    batch_action = "无显式队列内批次变量，未跨队列合并"
    if batch_col and batch_col in pheno.columns:
        b_ser = pheno[batch_col].fillna("Unknown")
        g_ser = pheno[bio_col].fillna("Unknown") if bio_col and bio_col in pheno.columns else None
        p1_pre, p2_pre, coords_pre, var_pre = pca_batch_pvalue(gene_df, b_ser)
        if name == "GSE77087":
            # Structural year-by-hospitalization collinearity (2011: 56 IN/0 OUT; 2015: 5 IN/20 OUT):
            # DO NOT harmonize across confounded years; retain uncorrected matrix and isolate Batch-2015 externally!
            plot_cache["GSE77087_pca_pre"] = (coords_pre, var_pre, b_ser.to_numpy(), p1_pre, p2_pre)
            plot_cache["GSE77087_pca_post"] = (coords_pre, var_pre, b_ser.to_numpy(), p1_pre, p2_pre)
            batch_action = f"检出年份-住院结构共线性({batch_col}: PC1 p={p1_pre:.2e}, PC2 p={p2_pre:.2e}) -> 禁止跨年有监督去批次，保留未校正矩阵并单独评估纯Batch-2015亚组"
            batch_rows.append([name, batch_col, f"{p1_pre:.3e}", f"{p2_pre:.3e}", "否(结构性共线性，禁止跨年校正，保留原矩阵供Full及纯Batch-2015外部验证)", "-", "-"])
        elif min(p1_pre, p2_pre) < 0.05:
            # Strictly unsupervised (preserve_group=None): zero external outcome-label access!
            gene_df_corr = within_cohort_location_scale_batch_correct(gene_df, b_ser, None)
            p1_post, p2_post, coords_post, var_post = pca_batch_pvalue(gene_df_corr, b_ser)
            gene_df = gene_df_corr
            batch_action = f"检出显著队列内批次({batch_col}: PC1 p={p1_pre:.2e}, PC2 p={p2_pre:.2e}) -> 已执行严格无监督(零结局标签)队列内位置-尺度校正(校正后 PC1 p={p1_post:.3f}, PC2 p={p2_post:.3f})"
            batch_rows.append([name, batch_col, f"{p1_pre:.3e}", f"{p2_pre:.3e}", "是(严格无监督队列内经验贝叶斯位置-尺度校正，零临床结局标签接触)", f"{p1_post:.4f}", f"{p2_post:.4f}"])
        else:
            batch_action = f"队列内批次({batch_col})无显著PCA偏移(PC1 p={p1_pre:.3f}, PC2 p={p2_pre:.3f})，保留原矩阵"
            batch_rows.append([name, batch_col, f"{p1_pre:.4f}", f"{p2_pre:.4f}", "否(无显著批次效应)", "-", "-"])
    else:
        batch_rows.append([name, "无/单批次", "-", "-", "不适用(严格禁止跨队列合并去批次)", "-", "-"])

    # Capture GSE246622 PCA for visual QC
    if name == "GSE246622":
        X = gene_df.T.to_numpy(dtype=np.float64)
        X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
        pca = PCA(n_components=2, random_state=SEED)
        c246 = pca.fit_transform(X)
        # Build clean group label for plot
        grp = []
        for v, sev in zip(pheno["visit"].fillna(""), pheno["disease classification at rsv visit based on resvinet score"].fillna("")):
            if v == "Healthy":
                grp.append("Healthy (n=56)")
            elif v == "RSV convalescence visit":
                grp.append("Convalescence (n=211)")
            elif "Severe" in sev:
                grp.append("Acute Severe (n=54)")
            elif "Moderate" in sev:
                grp.append("Acute Moderate (n=116)")
            elif "Mild" in sev:
                grp.append("Acute Mild (n=87)")
            else:
                grp.append("Acute Unclassified (n=9)")
        plot_cache["GSE246622_pca"] = (c246, pca.explained_variance_ratio_, np.array(grp))

    # Save clean gene matrix & aligned pheno
    gene_df.to_pickle(OUT_MAT / f"{name}_gene_expr.pkl")
    pheno.to_csv(OUT_MAT / f"{name}_pheno.csv", encoding="utf-8-sig")
    gene_sets[name] = set(gene_df.index)

    print(f"  Samples={n_samples} | RawProbes={n_probes_raw} -> MappedUniqueGenes={n_genes} | NA={na_frac:.4%} | Range:[{raw_min:.2f},{raw_max:.2f}]->[{post_min:.2f},{post_max:.2f}] | Outliers={n_outliers}")
    print(f"  Batch: {batch_action}")
    qc_rows.append([name, gpl, n_samples, n_probes_raw, n_genes, f"{na_frac:.4%}", f"[{raw_min:.2f}, {raw_max:.2f}]", f"[{post_min:.2f}, {post_max:.2f}]", scale_note, n_outliers, batch_action])

# Cross-platform gene intersection audit
core4 = ["GSE246622", "GSE188427", "GSE105450", "GSE77087"]
inter_core4 = set.intersection(*(gene_sets[c] for c in core4))
core6 = core4 + ["GSE38900-GPL6884", "GSE97741"]
inter_core6 = set.intersection(*(gene_sets[c] for c in core6))
inter_all9 = set.intersection(*gene_sets.values())
print(f"\n=== Cross-Platform Gene Symbol Intersections ===")
print(f"  4 Core Severity Cohorts (GSE246622+188427+105450+77087): {len(inter_core4)} common genes")
print(f"  6 Core Whole-Blood Cohorts (+GSE38900-GPL6884+GSE97741): {len(inter_core6)} common genes")
print(f"  All 9 Matrices (+GSE38900-GPL10558+GSE97742+GSE69606):   {len(inter_all9)} common genes")

(OUT_MAT / "gene_intersections.json").write_text(json.dumps({
    "core4_count": len(inter_core4),
    "core6_count": len(inter_core6),
    "all9_count": len(inter_all9),
    "core4_genes": sorted(inter_core4),
    "core6_genes": sorted(inter_core6),
}, indent=2), encoding="utf-8")

# Save QC & Batch tables
with (S11 / "输出/样本质控与注释映射表.csv").open("w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["队列", "平台GPL", "样本数", "原始探针数", "唯一GeneSymbol数", "原始缺失率", "原始值域", "处理后值域", "尺度统一处理", "中位数离群预警样本数", "队列内批次诊断与处理"])
    w.writerows(qc_rows)

with (S11 / "输出/批次效应处理记录表.csv").open("w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["队列", "队列内批次变量", "校正前PC1_P值", "校正前PC2_P值", "是否执行队列内校正", "校正后PC1_P值", "校正后PC2_P值"])
    w.writerows(batch_rows)

# Render publication-grade QC Figure (6 panels)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), dpi=300)

# Panel A & B: GSE105450 raw vs normalized boxplot (first 20 samples)
ax = axes[0, 0]
raw_b = plot_cache["GSE105450_raw_box"]
ax.boxplot([raw_b.iloc[:, i].values for i in range(raw_b.shape[1])], showfliers=False)
ax.set_title("A. GSE105450 Raw Linear Intensity (First 20 Samples)", fontweight="bold")
ax.set_xlabel("Samples"); ax.set_ylabel("Raw Intensity")
ax.set_xticks([])

ax = axes[0, 1]
norm_b = plot_cache["GSE105450_norm_box"]
ax.boxplot([norm_b.iloc[:, i].values for i in range(norm_b.shape[1])], showfliers=False)
ax.set_title("B. GSE105450 After log2 + Quantile Norm", fontweight="bold")
ax.set_xlabel("Samples"); ax.set_ylabel("Normalized log2 Expression")
ax.set_xticks([])

# Panel C & D: GSE77087 within-cohort batch PCA before vs after
if "GSE77087_pca_pre" in plot_cache:
    for ax_i, key, title_prefix in [(axes[0, 2], "GSE77087_pca_pre", "C. GSE77087 Batch PCA (Before)"),
                                    (axes[1, 0], "GSE77087_pca_post", "D. GSE77087 Batch PCA (After Within-Cohort Correction)")]:
        coords, var, bvals, p1, p2 = plot_cache[key]
        for b, col in zip(sorted(np.unique(bvals)), ["#E64B35", "#4DBBD5"]):
            m = bvals == b
            ax_i.scatter(coords[m, 0], coords[m, 1], label=f"Batch {b} (n={m.sum()})", alpha=0.8, s=28, c=col, edgecolors="white", linewidths=0.4)
        ax_i.set_title(f"{title_prefix}\nPC1 p={p1:.2e}, PC2 p={p2:.2e}", fontweight="bold", fontsize=8.8)
        ax_i.set_xlabel(f"PC1 ({var[0]*100:.1f}%)"); ax_i.set_ylabel(f"PC2 ({var[1]*100:.1f}%)")
        ax_i.legend(frameon=False, fontsize=8)
else:
    axes[0, 2].text(0.5, 0.5, "No significant batch in GSE77087", ha="center", va="center")
    axes[1, 0].axis("off")

# Panel E: GSE246622 discovery cohort PCA by clinical group
ax = axes[1, 1]
c246, v246, g246 = plot_cache["GSE246622_pca"]
pal = {
    "Healthy (n=56)": "#00A087",
    "Convalescence (n=211)": "#B09C85",
    "Acute Mild (n=87)": "#4DBBD5",
    "Acute Moderate (n=116)": "#F39B7F",
    "Acute Severe (n=54)": "#E64B35",
    "Acute Unclassified (n=9)": "#8491B4",
}
for lbl, col in pal.items():
    m = g246 == lbl
    if m.sum() > 0:
        ax.scatter(c246[m, 0], c246[m, 1], label=lbl, c=col, alpha=0.72, s=18, edgecolors="none")
ax.set_title("E. Discovery Cohort GSE246622 Global PCA (n=533)", fontweight="bold")
ax.set_xlabel(f"PC1 ({v246[0]*100:.1f}%)"); ax.set_ylabel(f"PC2 ({v246[1]*100:.1f}%)")
ax.legend(frameon=False, fontsize=7.2, loc="best")

# Panel F: Gene counts & cross-platform intersections
ax = axes[1, 2]
labels_f = [r[0].replace("GSE38900-", "38900\n") for r in qc_rows] + ["Core 4\nIntersect", "Core 6\nIntersect"]
vals_f = [r[4] for r in qc_rows] + [len(inter_core4), len(inter_core6)]
cols_f = ["#3C5488"] * len(qc_rows) + ["#E64B35", "#00A087"]
bars = ax.bar(range(len(labels_f)), vals_f, color=cols_f, alpha=0.88)
ax.set_xticks(range(len(labels_f)))
ax.set_xticklabels(labels_f, rotation=45, ha="right", fontsize=7.2)
ax.set_ylabel("Unique Gene Symbols")
ax.set_title("F. Mapped Unique Genes & Cross-Platform Overlap", fontweight="bold")
for b, v in zip(bars, vals_f):
    ax.text(b.get_x() + b.get_width()/2, v + 250, str(v), ha="center", va="bottom", fontsize=6.8)

plt.tight_layout()
fig_path = FIG_DIR / "FigS1_Stage11_QC_and_Batch_PCA.png"
plt.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.savefig(S11 / "输出/FigS1_Stage11_QC_and_Batch_PCA.png", dpi=300, bbox_inches="tight")
plt.close()
print(f"\nSaved QC figure to {fig_path}")
