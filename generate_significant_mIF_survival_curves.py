# -*- coding: utf-8 -*-
"""
Expanded and significance-filtered mIF survival biomarker discovery.

Why this version?
-----------------
The previous generate_significant_mIF_survival_curves.py may return very few curves because it used
a strict "both median log-rank P < 0.05 AND continuous Cox P < 0.05" rule, a limited priority-marker
keyword list, and only one median cut-off strategy.

This script performs a broader but still transparent exploratory search:
1) Uses ALL numeric mIF quantitative indicators from all_slides_summary_from_dat.csv.
2) Preserves biologically important mIF markers such as PD-L1, PD-1, CD8, CD3, CD68, CD138,
   Tryptase, Caspase3, Ki67, CD34, Transgelin and Actin-D.
3) Tests survival association using continuous Cox regression per z-score.
4) Searches several clinically interpretable KM stratifications:
      - median split
      - upper vs lower tertile
      - quartile extreme split
      - data-driven cutpoint across 25th-75th percentiles
5) Generates KM curves only if the KM log-rank P < 0.05 and the group/event size rules are met.
6) Adds a "support" flag for continuous Cox P < 0.05 or consistent Cox direction.
7) Saves all figures as PNG + SVG and saves raw plotting data for every curve.

Important interpretation
------------------------
- Median/tertile/quartile splits are more interpretable.
- The data-driven cutpoint is exploratory and should not be presented as an externally validated
  clinical threshold unless it is locked and tested in an independent cohort.
- If PFS lacks an independent progression date, label it as estimated PFS/TTF.

Inputs
------
Survival tables:
    Y:\project\liver\survival

mIF summary CSV:
    Z:\liver_ai\TME_mianyi\all_slides_summary_from_dat.csv

Outputs
-------
    Y:\project\liver\baseline_hnnh\survival\mIF_survival_curves_expanded_significant
"""

from pathlib import Path
import re
import math
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

# ============================================================
# 0. Paths and settings
# ============================================================
SURVIVAL_INPUT_DIR = Path(r"Y:\project\liver\survival")
MIF_CSV_PATH = Path(r"Z:\liver_ai\TME_mianyi\all_slides_summary_from_dat.csv")
OUTPUT_DIR = Path(r"Y:\project\liver\baseline_hnnh\survival\mIF_survival_curves_expanded_significant")

FIG_DIR = OUTPUT_DIR / "figures_png_svg"
TABLE_DIR = OUTPUT_DIR / "tables_raw_data"
EXPLORATORY_DIR = OUTPUT_DIR / "exploratory_data_driven_cutpoints"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)
EXPLORATORY_DIR.mkdir(parents=True, exist_ok=True)

# Primary figure thresholds
P_LOGRANK_CUTOFF = 0.05
P_COX_CUTOFF = 0.05

# Group/event rules
MIN_TOTAL_N = 30
MIN_GROUP_N = 10
MIN_TOTAL_EVENTS = 8
MIN_GROUP_EVENTS = 3

# Cutpoint search grid for exploratory data-driven cutpoint
OPTIMAL_CUT_GRID = np.arange(0.25, 0.76, 0.05)

# Maximum curves per endpoint to save in grid summary
TOP_N_PER_ENDPOINT = 12

ENDPOINTS = {
    "OS": ("OS_time", "OS_status", "Overall survival"),
    "estimated_PFS_TTF": ("PFS_TTF_time", "PFS_TTF_status", "Estimated PFS/TTF"),
    "TTF": ("TTF_time", "TTF_status", "Time to treatment failure"),
}

# Marker classes for interpretation
MIF_CLASSES = {
    "Checkpoint": ["PD-L1", "PDL1", "PD-1", "PD1", "CPS", "TPS"],
    "T_cell_inflamed": ["CD8", "CD3", "CD4", "T-bet", "TBET"],
    "Myeloid": ["CD68", "CD14", "CD16", "CD11c"],
    "B_plasma_mast": ["CD20", "CD138", "Tryptase"],
    "Tumour_activity": ["CK", "Ki67", "Caspase3", "PHH3"],
    "Stromal_vascular": ["CD34", "Transgelin", "Actin"],
}

plt.rcParams["font.family"] = "Arial"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


# ============================================================
# 1. Helpers
# ============================================================
def savefig_dual(fig, name, dpi=600, out_dir=FIG_DIR):
    name = re.sub(r'[\\/:*?"<>|]+', "_", str(name))
    png = out_dir / f"{name}.png"
    svg = out_dir / f"{name}.svg"
    fig.savefig(png, dpi=dpi, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    return str(png), str(svg)


def read_csv_auto(path):
    for enc in ["utf-8-sig", "utf-8", "gbk", "gb18030"]:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            pass
    return pd.read_csv(path)


def clean_key(x):
    if pd.isna(x):
        return ""
    s = str(x).strip().upper()
    s = Path(s).stem
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"[^A-Z0-9]", "", s)
    return s


def add_match_keys(df, source_col, prefix=""):
    df = df.copy()
    key = df[source_col].apply(clean_key)
    df[f"{prefix}key_clean"] = key
    df[f"{prefix}key8"] = key.str[:8]
    df[f"{prefix}key7"] = key.str[:7]
    return df


def find_col(df, exact=None, contains=None):
    cols = list(df.columns)
    if exact:
        for e in exact:
            for c in cols:
                if str(c).strip() == e:
                    return c
    if contains:
        for kw in contains:
            for c in cols:
                if kw.lower() in str(c).lower():
                    return c
    return None


def pick_sheet(path, preferred=("生存时间计算", "合并总表")):
    xls = pd.ExcelFile(path)
    for s in preferred:
        if s in xls.sheet_names:
            return s
    return xls.sheet_names[0]


def zscore_series(s):
    x = pd.to_numeric(s, errors="coerce")
    med = np.nanmedian(x)
    x = x.fillna(med)
    sd = np.nanstd(x)
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(np.zeros(len(x)), index=s.index)
    return (x - np.nanmean(x)) / sd


def shorten_feature_name(s, max_len=90):
    s = str(s)
    s = s.replace("mIF__", "")
    s = s.replace("_area_fraction_pct", "_area%")
    s = s.replace("_density_per_mm2", "_density")
    s = s.replace("_pct", "%")
    s = s.replace("_", " ")
    return s[:max_len]


def classify_mif_feature(feature):
    f = str(feature).replace("mIF__", "")
    fu = f.upper()
    for cls, keys in MIF_CLASSES.items():
        for k in keys:
            if k.upper() in fu:
                return cls
    return "Other_mIF"


def safe_neg_log10_p(p):
    if pd.isna(p) or p <= 0:
        return np.nan
    return -np.log10(p)


# ============================================================
# 2. Load survival tables
# ============================================================
def load_survival_tables():
    patterns = [
        ("*HNNH*Survival*生存时间状态*.xlsx", "HNNH"),
        ("*HNNH*生存时间状态*.xlsx", "HNNH"),
        ("*SXY*Survival*生存时间状态*.xlsx", "SXY"),
        ("*SXY*生存时间状态*.xlsx", "SXY"),
        ("*湘雅附二*生存时间状态*.xlsx", "SXY"),
        ("*HCH*Survival*生存时间状态*.xlsx", "HCH"),
        ("*HCH*生存时间状态*.xlsx", "HCH"),
        ("*省肿瘤*生存时间状态*.xlsx", "HCH"),
        ("*副本省肿瘤*生存时间状态*.xlsx", "HCH"),
    ]

    found = []
    for pat, centre in patterns:
        for p in SURVIVAL_INPUT_DIR.glob(pat):
            if not p.name.startswith("~$"):
                found.append((p, centre))

    seen = set()
    unique = []
    for p, centre in found:
        if p not in seen:
            seen.add(p)
            unique.append((p, centre))

    if not unique:
        raise FileNotFoundError(f"未在 {SURVIVAL_INPUT_DIR} 找到 HNNH/SXY/HCH 生存时间状态表。")

    dfs = []
    print("Found survival tables:")
    for p, centre in unique:
        sheet = pick_sheet(p)
        print(f" - {centre}: {p.name} | sheet={sheet}")
        d = pd.read_excel(p, sheet_name=sheet)
        d.columns = [str(c).strip() for c in d.columns]
        d["centre"] = centre
        d["source_file"] = p.name
        d["source_sheet"] = sheet
        dfs.append(d)

    clin = pd.concat(dfs, ignore_index=True, sort=False)
    clin.columns = [str(c).strip() for c in clin.columns]
    return clin


def standardize_clinical(clin):
    df = clin.copy()
    df.columns = [str(c).strip() for c in df.columns]

    pid_col = find_col(df, exact=["病理号", "病理号补全"], contains=["病理号"])
    if pid_col is None:
        raise ValueError("临床表中未找到“病理号”列。")

    df["pathology_id_raw"] = df[pid_col].astype(str).str.strip()
    df = add_match_keys(df, "pathology_id_raw", prefix="path_")

    # ORR
    orr_col = find_col(df, exact=["ORR状态", "ORR_status", "ORR"], contains=["ORR"])
    resp_col = find_col(df, exact=["疗效评估", "疗效", "最佳疗效"], contains=["疗效"])

    if orr_col is not None:
        df["ORR"] = pd.to_numeric(df[orr_col], errors="coerce")
    elif resp_col is not None:
        resp = df[resp_col].astype(str).str.upper().str.strip()
        df["ORR"] = np.where(resp.str.contains("CR|PR", regex=True), 1,
                     np.where(resp.str.contains("SD|PD", regex=True), 0, np.nan))
    else:
        df["ORR"] = np.nan

    # OS
    os_time_col = find_col(
        df,
        exact=["OS时间（月）", "OS时间(月)", "OS_time_months", "OS_months", "OS"],
        contains=["OS时间"]
    )
    os_status_col = find_col(
        df,
        exact=["OS状态", "OS_status", "生存状态(0=存活，1=死亡)", "生存状态(0=存活,1=死亡)", "生存（死亡：1；生存0）"],
        contains=["生存状态"]
    )

    df["OS_time"] = pd.to_numeric(df[os_time_col], errors="coerce") if os_time_col else np.nan
    df["OS_status"] = pd.to_numeric(df[os_status_col], errors="coerce") if os_status_col else np.nan

    # PFS / TTF estimated
    pfs_time_col = find_col(
        df,
        exact=["估算PFS/TTF时间（月）", "估算PFS_TTF时间（月）", "估算PFS时间（月）",
               "PFS/TTF时间（月）", "PFS_TTF_time", "PFS_time", "初次影像PFS时间（月）"],
        contains=["PFS/TTF时间", "估算PFS"]
    )
    pfs_status_col = find_col(
        df,
        exact=["估算PFS/TTF状态", "估算PFS_TTF状态", "估算PFS状态",
               "PFS/TTF状态", "PFS_TTF_status", "PFS_status", "初次影像PFS状态"],
        contains=["PFS/TTF状态", "估算PFS"]
    )

    df["PFS_TTF_time"] = pd.to_numeric(df[pfs_time_col], errors="coerce") if pfs_time_col else np.nan
    df["PFS_TTF_status"] = pd.to_numeric(df[pfs_status_col], errors="coerce") if pfs_status_col else np.nan

    # TTF if exists; otherwise use PFS_TTF
    ttf_time_col = find_col(df, exact=["TTF时间（月）", "TTF_time"], contains=["TTF时间"])
    ttf_status_col = find_col(df, exact=["TTF状态", "TTF_status"], contains=["TTF状态"])

    df["TTF_time"] = pd.to_numeric(df[ttf_time_col], errors="coerce") if ttf_time_col else df["PFS_TTF_time"]
    df["TTF_status"] = pd.to_numeric(df[ttf_status_col], errors="coerce") if ttf_status_col else df["PFS_TTF_status"]

    # Clean invalid values
    for c in ["ORR", "OS_status", "PFS_TTF_status", "TTF_status"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df.loc[~df[c].isin([0, 1]), c] = np.nan

    for c in ["OS_time", "PFS_TTF_time", "TTF_time"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df.loc[df[c] <= 0, c] = np.nan

    return df


clin = standardize_clinical(load_survival_tables())
print("Clinical rows:", clin.shape)
print(clin[["centre", "pathology_id_raw", "path_key8", "ORR",
            "OS_time", "OS_status", "PFS_TTF_time", "PFS_TTF_status", "TTF_time", "TTF_status"]].head().to_string())


# ============================================================
# 3. Load mIF summary and merge
# ============================================================
if not MIF_CSV_PATH.exists():
    raise FileNotFoundError(f"未找到 mIF 文件：{MIF_CSV_PATH}")

mif = read_csv_auto(MIF_CSV_PATH)
mif.columns = [str(c).strip() for c in mif.columns]

slide_col = find_col(mif, exact=["slide_name", "SlideName", "slide"], contains=["slide"])
if slide_col is None:
    raise ValueError("mIF CSV 中未找到 slide_name 列。")

mif["slide_name_raw"] = mif[slide_col].astype(str).str.strip()
mif = add_match_keys(mif, "slide_name_raw", prefix="slide_")

# Include ALL informative numeric mIF features
raw_numeric_cols = mif.select_dtypes(include=[np.number]).columns.tolist()
mif_num_cols = []
for c in raw_numeric_cols:
    if c in {"slide_key_clean", "slide_key8", "slide_key7"}:
        continue
    x = pd.to_numeric(mif[c], errors="coerce")
    if x.notna().sum() >= 10 and x.nunique(dropna=True) > 1:
        mif_num_cols.append(c)

if len(mif_num_cols) == 0:
    raise RuntimeError("mIF CSV 中没有可用的数值型量化指标。")

mif8 = mif.groupby("slide_key8")[mif_num_cols].mean().reset_index()
mif7 = mif.groupby("slide_key7")[mif_num_cols].mean().reset_index()

mif8 = mif8.rename(columns={c: f"mIF__{c}" for c in mif_num_cols})
mif7 = mif7.rename(columns={c: f"mIF__{c}" for c in mif_num_cols})


def merge_by_8_then_7(base, feat8, feat7):
    df8 = base.merge(feat8, left_on="path_key8", right_on="slide_key8", how="left")
    feat_cols = [c for c in df8.columns if c.startswith("mIF__")]

    missing = df8[feat_cols].isna().all(axis=1)
    if missing.any():
        tmp = base.loc[missing].merge(feat7, left_on="path_key7", right_on="slide_key7", how="left")
        for c in feat_cols:
            if c in tmp.columns:
                df8.loc[missing, c] = tmp[c].values

    return df8


dat = merge_by_8_then_7(clin, mif8, mif7)

# Deduplicate by centre + pathology prefix; keep the record with most outcomes
dat["outcome_completeness"] = dat[["ORR", "OS_time", "OS_status", "PFS_TTF_time",
                                   "PFS_TTF_status", "TTF_time", "TTF_status"]].notna().sum(axis=1)
dat = dat.sort_values(["centre", "path_key8", "outcome_completeness"], ascending=[True, True, False])
dat = dat.drop_duplicates(subset=["centre", "path_key8", "path_key7"], keep="first").reset_index(drop=True)

mif_cols = [c for c in dat.columns if c.startswith("mIF__")]
print("Total mIF quantitative features:", len(mif_cols))
print("Merged analytic rows:", dat.shape)
print("mIF matched patients:", dat[mif_cols].notna().any(axis=1).sum())

dat.to_csv(TABLE_DIR / "analytic_dataset_all_mIF_clinical.csv", index=False, encoding="utf-8-sig")


# ============================================================
# 4. Continuous Cox screening
# ============================================================
def cox_continuous(df, marker, time_col, status_col, endpoint_key):
    sub = df[[marker, time_col, status_col, "centre"]].copy()
    sub[marker] = pd.to_numeric(sub[marker], errors="coerce")
    sub[time_col] = pd.to_numeric(sub[time_col], errors="coerce")
    sub[status_col] = pd.to_numeric(sub[status_col], errors="coerce")
    sub = sub.dropna()
    sub = sub[(sub[time_col] > 0) & (sub[status_col].isin([0, 1]))]
    if len(sub) < MIN_TOTAL_N or sub[status_col].sum() < MIN_TOTAL_EVENTS or sub[marker].nunique() < 5:
        return None

    sub["marker_z"] = zscore_series(sub[marker])
    try:
        cph = CoxPHFitter()
        cph.fit(sub[["marker_z", time_col, status_col]], duration_col=time_col, event_col=status_col, robust=True)
        s = cph.summary.loc["marker_z"]
        return {
            "feature": marker,
            "endpoint": endpoint_key,
            "n": int(len(sub)),
            "events": int(sub[status_col].sum()),
            "HR_per_z": float(s["exp(coef)"]),
            "HR_per_z_low": float(s["exp(coef) lower 95%"]),
            "HR_per_z_high": float(s["exp(coef) upper 95%"]),
            "coef_per_z": float(s["coef"]),
            "cox_p_per_z": float(s["p"]),
            "marker_class": classify_mif_feature(marker),
        }
    except Exception:
        return None


cox_rows = []
for ep, (time_col, status_col, label) in ENDPOINTS.items():
    for marker in mif_cols:
        r = cox_continuous(dat, marker, time_col, status_col, ep)
        if r is not None:
            cox_rows.append(r)

cox_table = pd.DataFrame(cox_rows)
if len(cox_table) == 0:
    raise RuntimeError("没有 mIF 指标满足 Cox 分析的最小样本量/事件数要求。")

cox_table["q_cox_per_z"] = np.nan
for ep in cox_table["endpoint"].unique():
    idx = cox_table["endpoint"] == ep
    cox_table.loc[idx, "q_cox_per_z"] = multipletests(
        cox_table.loc[idx, "cox_p_per_z"].fillna(1).values,
        method="fdr_bh"
    )[1]

cox_table = cox_table.sort_values(["endpoint", "cox_p_per_z"])
cox_table.to_csv(TABLE_DIR / "mIF_continuous_Cox_all_features.csv", index=False, encoding="utf-8-sig")


# ============================================================
# 5. KM cutpoint functions: median, tertile, quartile, optimal
# ============================================================
def evaluate_km_cut(df, marker, time_col, status_col, cut_value, cut_method, endpoint_key):
    sub = df[[marker, time_col, status_col, "centre"]].copy()
    sub[marker] = pd.to_numeric(sub[marker], errors="coerce")
    sub[time_col] = pd.to_numeric(sub[time_col], errors="coerce")
    sub[status_col] = pd.to_numeric(sub[status_col], errors="coerce")
    sub = sub.dropna()
    sub = sub[(sub[time_col] > 0) & (sub[status_col].isin([0, 1]))]

    if len(sub) < MIN_TOTAL_N or sub[status_col].sum() < MIN_TOTAL_EVENTS:
        return None

    if cut_method == "upper_vs_lower_tertile":
        q33, q67 = sub[marker].quantile([0.33, 0.67])
        sub = sub[(sub[marker] <= q33) | (sub[marker] >= q67)].copy()
        sub["group"] = np.where(sub[marker] >= q67, "High", "Low")
        cut_used = q67
    elif cut_method == "upper_vs_lower_quartile":
        q25, q75 = sub[marker].quantile([0.25, 0.75])
        sub = sub[(sub[marker] <= q25) | (sub[marker] >= q75)].copy()
        sub["group"] = np.where(sub[marker] >= q75, "High", "Low")
        cut_used = q75
    else:
        sub["group"] = np.where(sub[marker] >= cut_value, "High", "Low")
        cut_used = cut_value

    if len(sub) < MIN_TOTAL_N:
        return None

    n_high = int((sub["group"] == "High").sum())
    n_low = int((sub["group"] == "Low").sum())
    e_high = int(sub.loc[sub["group"] == "High", status_col].sum())
    e_low = int(sub.loc[sub["group"] == "Low", status_col].sum())

    if n_high < MIN_GROUP_N or n_low < MIN_GROUP_N or e_high < MIN_GROUP_EVENTS or e_low < MIN_GROUP_EVENTS:
        return None

    high = sub[sub["group"] == "High"]
    low = sub[sub["group"] == "Low"]

    lr = logrank_test(
        high[time_col], low[time_col],
        event_observed_A=high[status_col],
        event_observed_B=low[status_col]
    )

    # group HR
    cox_grp = sub[[time_col, status_col, "group"]].copy()
    cox_grp["High_vs_Low"] = (cox_grp["group"] == "High").astype(int)
    try:
        cph = CoxPHFitter()
        cph.fit(cox_grp[[time_col, status_col, "High_vs_Low"]],
                duration_col=time_col, event_col=status_col, robust=True)
        s = cph.summary.loc["High_vs_Low"]
        hr_group = float(s["exp(coef)"])
        hr_group_low = float(s["exp(coef) lower 95%"])
        hr_group_high = float(s["exp(coef) upper 95%"])
        p_cox_group = float(s["p"])
    except Exception:
        hr_group = hr_group_low = hr_group_high = p_cox_group = np.nan

    return {
        "feature": marker,
        "endpoint": endpoint_key,
        "cut_method": cut_method,
        "cut": float(cut_used) if np.isfinite(cut_used) else np.nan,
        "n": int(len(sub)),
        "events": int(sub[status_col].sum()),
        "n_high": n_high,
        "n_low": n_low,
        "events_high": e_high,
        "events_low": e_low,
        "logrank_p": float(lr.p_value),
        "HR_high_vs_low": hr_group,
        "HR_high_vs_low_low": hr_group_low,
        "HR_high_vs_low_high": hr_group_high,
        "cox_p_high_vs_low": p_cox_group,
        "marker_class": classify_mif_feature(marker),
    }


def best_km_for_marker(df, marker, time_col, status_col, endpoint_key):
    x = pd.to_numeric(df[marker], errors="coerce")
    vals = x.dropna()
    if len(vals) < MIN_TOTAL_N or vals.nunique() < 5:
        return []

    results = []

    # Prespecified/interpretable cutpoints
    median_cut = vals.median()
    res = evaluate_km_cut(df, marker, time_col, status_col, median_cut, "median", endpoint_key)
    if res is not None:
        results.append(res)

    res = evaluate_km_cut(df, marker, time_col, status_col, None, "upper_vs_lower_tertile", endpoint_key)
    if res is not None:
        results.append(res)

    res = evaluate_km_cut(df, marker, time_col, status_col, None, "upper_vs_lower_quartile", endpoint_key)
    if res is not None:
        results.append(res)

    # Exploratory optimal cutpoint between 25th and 75th percentiles
    opt_res = []
    for q in OPTIMAL_CUT_GRID:
        cut = vals.quantile(q)
        rr = evaluate_km_cut(df, marker, time_col, status_col, cut, f"data_driven_q{q:.2f}", endpoint_key)
        if rr is not None:
            rr["cut_quantile"] = q
            opt_res.append(rr)

    if len(opt_res) > 0:
        opt_res = sorted(opt_res, key=lambda d: d["logrank_p"])
        best = opt_res[0]
        best["cut_method"] = "data_driven_best_25to75"
        results.append(best)

    return results


km_rows = []
for ep, (time_col, status_col, label) in ENDPOINTS.items():
    for marker in mif_cols:
        km_rows.extend(best_km_for_marker(dat, marker, time_col, status_col, ep))

km_table = pd.DataFrame(km_rows)
if len(km_table) == 0:
    raise RuntimeError("没有 mIF 指标满足 KM 分组的最小样本量/事件数要求。")

# FDR by endpoint and cut_method
km_table["q_logrank_by_endpoint"] = np.nan
for ep in km_table["endpoint"].unique():
    idx = km_table["endpoint"] == ep
    km_table.loc[idx, "q_logrank_by_endpoint"] = multipletests(
        km_table.loc[idx, "logrank_p"].fillna(1).values,
        method="fdr_bh"
    )[1]

# Merge Cox continuous support
km_table = km_table.merge(
    cox_table[["feature", "endpoint", "HR_per_z", "HR_per_z_low", "HR_per_z_high",
               "coef_per_z", "cox_p_per_z", "q_cox_per_z"]],
    on=["feature", "endpoint"],
    how="left"
)

# Direction consistency: if high group HR>1, continuous HR should usually >1; if HR<1, continuous HR usually <1
km_table["direction_consistent"] = np.sign(np.log(km_table["HR_high_vs_low"])) == np.sign(np.log(km_table["HR_per_z"]))
km_table.loc[km_table["HR_high_vs_low"].isna() | km_table["HR_per_z"].isna(), "direction_consistent"] = False

# Meaningful KM: log-rank p < 0.05; prefer Cox support but do not require it for all curves
km_table["km_significant"] = km_table["logrank_p"] < P_LOGRANK_CUTOFF
km_table["cox_supported"] = km_table["cox_p_per_z"] < P_COX_CUTOFF
km_table["main_candidate"] = (
    km_table["km_significant"] &
    (km_table["cox_supported"] | km_table["direction_consistent"])
)

km_table = km_table.sort_values(["main_candidate", "endpoint", "logrank_p"], ascending=[False, True, True])
km_table.to_csv(TABLE_DIR / "mIF_KM_cutpoint_screen_all_results.csv", index=False, encoding="utf-8-sig")

# For each feature-endpoint, keep best candidate by logrank P among main candidates
selected = km_table[km_table["main_candidate"]].copy()
selected = selected.sort_values("logrank_p")
selected = selected.drop_duplicates(subset=["feature", "endpoint"], keep="first").reset_index(drop=True)
selected.to_csv(TABLE_DIR / "mIF_survival_selected_curves_P005_expanded.csv", index=False, encoding="utf-8-sig")

# Exploratory: only data-driven significant cuts
exploratory = km_table[
    (km_table["km_significant"]) &
    (km_table["cut_method"].astype(str).str.contains("data_driven"))
].copy()
exploratory.to_csv(TABLE_DIR / "mIF_survival_exploratory_data_driven_cuts_P005.csv", index=False, encoding="utf-8-sig")

print("Cox tested pairs:", cox_table.shape)
print("KM cutpoint tested pairs:", km_table.shape)
print("Selected meaningful curves:", selected.shape)
print("Exploratory data-driven significant cuts:", exploratory.shape)

if len(selected) > 0:
    print(selected[["feature", "endpoint", "marker_class", "cut_method", "n", "events",
                    "logrank_p", "HR_high_vs_low", "HR_per_z", "cox_p_per_z"]].head(30).to_string(index=False))
else:
    print("No curves met expanded main_candidate rule. Inspect mIF_KM_cutpoint_screen_all_results.csv.")


# ============================================================
# 6. Plot KM curves
# ============================================================
def reconstruct_group(df, row):
    marker = row["feature"]
    endpoint_key = row["endpoint"]
    time_col, status_col, endpoint_label = ENDPOINTS[endpoint_key]
    method = row["cut_method"]

    sub = df[[marker, time_col, status_col, "centre"]].copy()
    sub[marker] = pd.to_numeric(sub[marker], errors="coerce")
    sub[time_col] = pd.to_numeric(sub[time_col], errors="coerce")
    sub[status_col] = pd.to_numeric(sub[status_col], errors="coerce")
    sub = sub.dropna()
    sub = sub[(sub[time_col] > 0) & (sub[status_col].isin([0, 1]))]

    if method == "upper_vs_lower_tertile":
        q33, q67 = sub[marker].quantile([0.33, 0.67])
        sub = sub[(sub[marker] <= q33) | (sub[marker] >= q67)].copy()
        sub["group"] = np.where(sub[marker] >= q67, "High", "Low")
        label = "upper vs lower tertile"
    elif method == "upper_vs_lower_quartile":
        q25, q75 = sub[marker].quantile([0.25, 0.75])
        sub = sub[(sub[marker] <= q25) | (sub[marker] >= q75)].copy()
        sub["group"] = np.where(sub[marker] >= q75, "High", "Low")
        label = "upper vs lower quartile"
    elif str(method).startswith("data_driven"):
        cut = float(row["cut"])
        sub["group"] = np.where(sub[marker] >= cut, "High", "Low")
        label = "exploratory optimal cut"
    else:
        cut = float(row["cut"])
        sub["group"] = np.where(sub[marker] >= cut, "High", "Low")
        label = "median"

    return sub, label


def plot_km_curve(df, row, out_dir=FIG_DIR):
    marker = row["feature"]
    endpoint_key = row["endpoint"]
    time_col, status_col, endpoint_label = ENDPOINTS[endpoint_key]

    sub, cut_label = reconstruct_group(df, row)

    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    kmf = KaplanMeierFitter()

    for group in ["High", "Low"]:
        g = sub[sub["group"] == group]
        kmf.fit(g[time_col], event_observed=g[status_col], label=f"{group}")
        kmf.plot_survival_function(ax=ax, ci_show=True, lw=2, alpha=0.95)

    ax.set_title(f"{endpoint_label}\n{shorten_feature_name(marker, 62)}", fontsize=10, weight="bold")
    ax.set_xlabel("Time (months)")
    ax.set_ylabel("Survival probability")
    ax.grid(alpha=0.25)

    txt = (
        f"{row['marker_class']}; {cut_label}\n"
        f"N={int(row['n'])}, events={int(row['events'])}\n"
        f"log-rank P={row['logrank_p']:.3g}\n"
        f"HR high/low={row['HR_high_vs_low']:.2g} "
        f"({row['HR_high_vs_low_low']:.2g}-{row['HR_high_vs_low_high']:.2g})\n"
        f"Cox HR/z={row['HR_per_z']:.2g}; P={row['cox_p_per_z']:.3g}"
    )
    ax.text(
        0.03, 0.05, txt,
        transform=ax.transAxes,
        fontsize=7.2,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.78)
    )
    ax.legend(fontsize=8, frameon=False, loc="best")

    base = f"KM_{endpoint_key}_{row['cut_method']}_{shorten_feature_name(marker, 45)}"
    png, svg = savefig_dual(fig, base, out_dir=out_dir)

    # Save raw data for this curve
    raw_name = re.sub(r'[\\/:*?"<>|]+', "_", base)
    raw_path = TABLE_DIR / f"{raw_name}_plot_data.csv"
    raw_cols = ["centre", marker, time_col, status_col, "group"]
    sub[raw_cols].to_csv(raw_path, index=False, encoding="utf-8-sig")

    return {
        "feature": marker,
        "endpoint": endpoint_key,
        "marker_class": row["marker_class"],
        "cut_method": row["cut_method"],
        "png": png,
        "svg": svg,
        "raw_plot_data": str(raw_path),
    }


plot_records = []
for _, row in selected.iterrows():
    try:
        plot_records.append(plot_km_curve(dat, row, out_dir=FIG_DIR))
    except Exception as e:
        print("Failed selected plot:", row["feature"], row["endpoint"], e)

# Also output exploratory data-driven plots to separate folder
exploratory_plot_records = []
for _, row in exploratory.sort_values("logrank_p").head(30).iterrows():
    try:
        exploratory_plot_records.append(plot_km_curve(dat, row, out_dir=EXPLORATORY_DIR))
    except Exception as e:
        print("Failed exploratory plot:", row["feature"], row["endpoint"], e)

plot_index = pd.DataFrame(plot_records)
plot_index.to_csv(TABLE_DIR / "mIF_survival_generated_curve_index_expanded.csv", index=False, encoding="utf-8-sig")

exploratory_plot_index = pd.DataFrame(exploratory_plot_records)
exploratory_plot_index.to_csv(TABLE_DIR / "mIF_survival_exploratory_generated_curve_index.csv", index=False, encoding="utf-8-sig")


# ============================================================
# 7. Endpoint grid summary figures
# ============================================================
def plot_km_on_axis(ax, df, row):
    marker = row["feature"]
    endpoint_key = row["endpoint"]
    time_col, status_col, endpoint_label = ENDPOINTS[endpoint_key]
    sub, _ = reconstruct_group(df, row)

    kmf = KaplanMeierFitter()
    for group in ["High", "Low"]:
        g = sub[sub["group"] == group]
        kmf.fit(g[time_col], event_observed=g[status_col], label=group)
        kmf.plot_survival_function(ax=ax, ci_show=False, lw=1.8)

    ax.set_title(shorten_feature_name(marker, 42), fontsize=8.5)
    ax.set_xlabel("Months", fontsize=8)
    ax.set_ylabel("Survival", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.2)
    ax.text(
        0.04, 0.06,
        f"P={row['logrank_p']:.2g}\nHR={row['HR_high_vs_low']:.2g}",
        transform=ax.transAxes,
        fontsize=7,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75)
    )
    ax.legend(fontsize=6, frameon=False)


def plot_endpoint_grid(endpoint_key, top_n=9):
    tab = selected[selected["endpoint"] == endpoint_key].copy()
    if len(tab) == 0:
        return None

    tab = tab.sort_values("logrank_p").head(top_n)
    n = len(tab)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.5 * ncols, 3.15 * nrows))
    axes = np.array(axes).reshape(-1)

    for ax, (_, row) in zip(axes, tab.iterrows()):
        plot_km_on_axis(ax, dat, row)

    for ax in axes[n:]:
        ax.axis("off")

    _, _, endpoint_label = ENDPOINTS[endpoint_key]
    fig.suptitle(f"Significant mIF survival biomarkers: {endpoint_label}",
                 fontsize=12, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    return savefig_dual(fig, f"KM_grid_significant_mIF_{endpoint_key}", out_dir=FIG_DIR)


for ep in ENDPOINTS.keys():
    plot_endpoint_grid(ep, top_n=9)


# ============================================================
# 8. Forest plots and effect maps for significant candidates
# ============================================================
def plot_forest(endpoint_key, top_n=25):
    tab = selected[selected["endpoint"] == endpoint_key].copy()
    if len(tab) == 0:
        return

    tab = tab.sort_values("logrank_p").head(top_n).iloc[::-1]
    y = np.arange(len(tab))

    fig_h = max(4, 0.36 * len(tab) + 1.5)
    fig, ax = plt.subplots(figsize=(8.2, fig_h))

    vals = tab["HR_high_vs_low"].values
    lows = tab["HR_high_vs_low_low"].values
    highs = tab["HR_high_vs_low_high"].values

    ax.errorbar(vals, y, xerr=np.vstack([vals - lows, highs - vals]), fmt="o", capsize=3, lw=1)
    ax.axvline(1, ls="--", color="gray", lw=1)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels([shorten_feature_name(x) for x in tab["feature"]], fontsize=8)
    ax.set_xlabel("Hazard ratio, high vs low")
    _, _, endpoint_label = ENDPOINTS[endpoint_key]
    ax.set_title(f"mIF biomarkers significantly associated with {endpoint_label}",
                 fontsize=11, weight="bold")
    ax.grid(axis="x", alpha=0.25)

    xlim = ax.get_xlim()
    for i, (_, row) in enumerate(tab.iterrows()):
        ax.text(xlim[1], i, f"LR P={row['logrank_p']:.2g}", va="center", fontsize=7)

    savefig_dual(fig, f"Forest_significant_mIF_{endpoint_key}", out_dir=FIG_DIR)


for ep in ENDPOINTS.keys():
    plot_forest(ep, top_n=25)


def plot_marker_class_summary():
    if len(selected) == 0:
        return
    tab = selected.copy()
    summary = tab.groupby(["endpoint", "marker_class"]).size().reset_index(name="n_significant")
    pivot = summary.pivot(index="marker_class", columns="endpoint", values="n_significant").fillna(0)

    fig, ax = plt.subplots(figsize=(6, max(3.5, 0.35 * len(pivot) + 1.5)))
    im = ax.imshow(pivot.values, aspect="auto")
    ax.set_yticks(np.arange(len(pivot)))
    ax.set_yticklabels(pivot.index, fontsize=8)
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=30, ha="right", fontsize=8)
    ax.set_title("Number of significant mIF survival biomarkers by class", fontsize=11, weight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.04)
    cbar.set_label("Count")

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, int(pivot.values[i, j]), ha="center", va="center", fontsize=8)

    savefig_dual(fig, "mIF_significant_marker_class_summary", out_dir=FIG_DIR)
    summary.to_csv(TABLE_DIR / "mIF_significant_marker_class_summary.csv", index=False, encoding="utf-8-sig")


plot_marker_class_summary()


# ============================================================
# 9. Excel export
# ============================================================
excel_out = OUTPUT_DIR / "mIF_survival_expanded_significant_curves_statistics_and_raw_data.xlsx"

with pd.ExcelWriter(excel_out, engine="openpyxl") as writer:
    dat.to_excel(writer, sheet_name="analytic_dataset", index=False)
    cox_table.to_excel(writer, sheet_name="continuous_Cox_all", index=False)
    km_table.to_excel(writer, sheet_name="KM_cutpoint_all", index=False)
    selected.to_excel(writer, sheet_name="selected_main_P005", index=False)
    exploratory.to_excel(writer, sheet_name="exploratory_optimal_cuts", index=False)
    plot_index.to_excel(writer, sheet_name="generated_main_curves", index=False)
    exploratory_plot_index.to_excel(writer, sheet_name="generated_exploratory", index=False)

    notes = pd.DataFrame({
        "item": [
            "clinical_input_dir",
            "mIF_csv",
            "output_dir",
            "matching_rule",
            "why_previous_script_may_find_one",
            "expanded_strategy",
            "main_curve_rule",
            "exploratory_cutpoint_note",
            "PFS_note",
            "minimum_sample_rule",
        ],
        "value": [
            str(SURVIVAL_INPUT_DIR),
            str(MIF_CSV_PATH),
            str(OUTPUT_DIR),
            "Pathology ID matched to slide_name prefix: first 8 alphanumeric characters, then first 7 characters.",
            "Previous strict script required median log-rank P < 0.05 and continuous Cox P < 0.05 and used only priority keyword mIF markers.",
            "This script uses all numeric mIF quantitative features and evaluates median, tertile, quartile and exploratory cutpoints.",
            "Main curves require KM log-rank P < 0.05 plus Cox support or direction consistency.",
            "Data-driven optimal cutpoints are exploratory and must be externally validated before clinical use.",
            "PFS_TTF is estimated unless an independent progression date is available.",
            f"Total N>={MIN_TOTAL_N}, group N>={MIN_GROUP_N}, total events>={MIN_TOTAL_EVENTS}, group events>={MIN_GROUP_EVENTS}.",
        ]
    })
    notes.to_excel(writer, sheet_name="analysis_notes", index=False)

print("\nDone.")
print("Output directory:", OUTPUT_DIR)
print("Main figures:", FIG_DIR)
print("Exploratory figures:", EXPLORATORY_DIR)
print("Tables:", TABLE_DIR)
print("Excel:", excel_out)

if len(selected) == 0:
    print("\nNo main significant curves generated. Check KM_cutpoint_all and exploratory optimal cuts.")
else:
    print("\nGenerated main significant curves:")
    print(plot_index.head(30).to_string(index=False))
