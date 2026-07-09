# -*- coding: utf-8 -*-
"""
Generate statistically meaningful cell-spatial TME biomarker survival curves.

This script extracts tumour microenvironment (TME) spatial features from *_cells.json,
merges them with multicentre survival tables, screens spatial cell-derived biomarkers
against OS, estimated PFS/TTF and TTF, and generates Kaplan-Meier curves only when
the association is meaningful.

Meaningful curve criteria:
    1) log-rank P < 0.05
    2) Cox continuous z-score P < 0.05
    3) Minimum total sample size and event count met
    4) Minimum high/low group sample size and event count met

Input:
    Survival tables:
        Y:\project\liver\survival
    Cell JSON folder:
        Z:\liver_ai\cell_liver\*_cells.json

Output:
    Y:\project\liver\baseline_hnnh\survival\cell_spatial_TME_survival_curves_significant

Output files:
    figures_png_svg/*.png
    figures_png_svg/*.svg
    tables_raw_data/*.csv
    cell_spatial_TME_survival_significant_KM_curves_statistics_and_raw_data.xlsx

Important:
    If PFS does not have an independent progression date, interpret PFS_TTF as estimated PFS/TTF.
"""

from pathlib import Path
import os
import re
import json
import math
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.spatial import cKDTree
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

# ============================================================
# 0. Paths and thresholds
# ============================================================
SURVIVAL_INPUT_DIR = Path(r"Y:\project\liver\survival")
CELL_JSON_DIR = Path(r"Z:\liver_ai\cell_liver")
OUTPUT_DIR = Path(r"Y:\project\liver\baseline_hnnh\survival\cell_spatial_TME_survival_curves_significant")

FIG_DIR = OUTPUT_DIR / "figures_png_svg"
TABLE_DIR = OUTPUT_DIR / "tables_raw_data"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

CELL_FEATURE_CACHE = TABLE_DIR / "cell_spatial_TME_features.csv"

# Meaningful curve thresholds
P_LOGRANK_CUTOFF = 0.05
P_COX_CUTOFF = 0.05
MIN_TOTAL_N = 30
MIN_GROUP_N = 10
MIN_TOTAL_EVENTS = 8
MIN_GROUP_EVENTS = 3

# For very large JSONs, kNN is computed on a deterministic subsample
MAX_CELLS_FOR_KNN = 50000
RANDOM_SEED = 123

ENDPOINTS = {
    "OS": ("OS_time", "OS_status", "Overall survival"),
    "estimated_PFS_TTF": ("PFS_TTF_time", "PFS_TTF_status", "Estimated PFS/TTF"),
    "TTF": ("TTF_time", "TTF_status", "Time to treatment failure"),
}

# Cell type mapping. Adjust if your type_map differs.
TYPE_NAME = {
    1: "Neoplastic",
    2: "Inflammatory",
    3: "Connective",
    4: "Dead",
    5: "Epithelial",
}

plt.rcParams["font.family"] = "Arial"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


# ============================================================
# 1. Utility functions
# ============================================================
def savefig_dual(fig, name, dpi=600):
    name = re.sub(r'[\\/:*?"<>|]+', "_", str(name))
    png = FIG_DIR / f"{name}.png"
    svg = FIG_DIR / f"{name}.svg"
    fig.savefig(png, dpi=dpi, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    return str(png), str(svg)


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


def safe_div(a, b):
    if b is None or b == 0 or not np.isfinite(b):
        return np.nan
    return a / b


def shorten_feature_name(s, max_len=85):
    s = str(s)
    s = s.replace("cell__", "")
    s = s.replace("_density_per_mm2", "_density")
    s = s.replace("_within_50um_pct", "_≤50µm")
    s = s.replace("_within_100um_pct", "_≤100µm")
    s = s.replace("_within_20um_pct", "_≤20µm")
    s = s.replace("_median_dist_um", "_median_dist")
    s = s.replace("kNN_edge_frac__", "kNN edge ")
    s = s.replace("_", " ")
    return s[:max_len]


def infer_type_name(code, type_map):
    """
    Try to recover cell type names from type_map if available.
    Otherwise use default TYPE_NAME.
    """
    if type_map:
        # type_map could be {str(code): "name"} or {"name": code}
        scode = str(code)
        if scode in type_map:
            return str(type_map[scode])
        for k, v in type_map.items():
            try:
                if int(v) == int(code):
                    return str(k)
            except Exception:
                continue
    return TYPE_NAME.get(int(code), f"Type{code}")


# ============================================================
# 2. Load and standardize survival tables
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

    # ORR, optional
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

    # estimated PFS/TTF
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

    # TTF
    ttf_time_col = find_col(df, exact=["TTF时间（月）", "TTF_time"], contains=["TTF时间"])
    ttf_status_col = find_col(df, exact=["TTF状态", "TTF_status"], contains=["TTF状态"])

    df["TTF_time"] = pd.to_numeric(df[ttf_time_col], errors="coerce") if ttf_time_col else df["PFS_TTF_time"]
    df["TTF_status"] = pd.to_numeric(df[ttf_status_col], errors="coerce") if ttf_status_col else df["PFS_TTF_status"]

    # Clean
    for c in ["ORR", "OS_status", "PFS_TTF_status", "TTF_status"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df.loc[~df[c].isin([0, 1]), c] = np.nan

    for c in ["OS_time", "PFS_TTF_time", "TTF_time"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df.loc[df[c] <= 0, c] = np.nan

    return df


clin = standardize_clinical(load_survival_tables())
print("Clinical rows:", clin.shape)
print(clin[["centre", "pathology_id_raw", "path_key8", "ORR", "OS_time", "OS_status",
            "PFS_TTF_time", "PFS_TTF_status", "TTF_time", "TTF_status"]].head().to_string())


# ============================================================
# 3. Extract cell-spatial TME features from JSON
# ============================================================
def nearest_distance_features(coords_a, coords_b, mpp, radii_um=(20, 50, 100)):
    out = {}
    if len(coords_a) == 0 or len(coords_b) == 0:
        out["median_dist_um"] = np.nan
        out["mean_dist_um"] = np.nan
        for r in radii_um:
            out[f"within_{r}um_pct"] = np.nan
        return out

    tree = cKDTree(coords_b)
    dist_px, _ = tree.query(coords_a, k=1)
    dist_um = dist_px * mpp
    out["median_dist_um"] = float(np.nanmedian(dist_um))
    out["mean_dist_um"] = float(np.nanmean(dist_um))
    for r in radii_um:
        out[f"within_{r}um_pct"] = float(np.mean(dist_um <= r))
    return out


def knn_edge_fractions(coords, labels, k=6, max_cells=MAX_CELLS_FOR_KNN):
    """
    Directed kNN edge type fractions. Labels are cell type names.
    """
    out = {}
    n = len(coords)
    if n < k + 2:
        return out

    rng = np.random.default_rng(RANDOM_SEED)
    if n > max_cells:
        idx = rng.choice(n, size=max_cells, replace=False)
        coords_use = coords[idx]
        labels_use = np.asarray(labels)[idx]
    else:
        coords_use = coords
        labels_use = np.asarray(labels)

    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k + 1, algorithm="auto").fit(coords_use)
    neigh = nn.kneighbors(coords_use, return_distance=False)[:, 1:]

    pair_counts = {}
    total = 0
    for i in range(len(coords_use)):
        ti = str(labels_use[i])
        for j in neigh[i]:
            tj = str(labels_use[j])
            key = "__".join(sorted([ti, tj]))
            pair_counts[key] = pair_counts.get(key, 0) + 1
            total += 1

    for key, val in pair_counts.items():
        out[f"kNN_edge_frac__{key}"] = val / total if total else np.nan

    return out


def canonicalize_label(label):
    """
    Harmonize labels from different type_map naming styles.
    """
    s = str(label).strip().lower()
    if any(x in s for x in ["neo", "tumor", "tumour", "cancer", "malignant"]):
        return "Neoplastic"
    if any(x in s for x in ["inflam", "immune", "lymph", "leuk", "t cell", "b cell"]):
        return "Inflammatory"
    if any(x in s for x in ["connect", "stroma", "fibro", "mesench"]):
        return "Connective"
    if any(x in s for x in ["dead", "necrosis", "necrotic"]):
        return "Dead"
    if any(x in s for x in ["epithelial", "epi"]):
        return "Epithelial"
    return str(label)


def extract_cell_json_features(path):
    with open(path, "r", encoding="utf-8") as f:
        dat = json.load(f)

    meta = dat.get("wsi_metadata", {})
    type_map = dat.get("type_map", {})

    mpp = float(meta.get("base_mpp", meta.get("target_patch_mpp", 0.25)))
    patch_size = float(meta.get("patch_size", 1024))
    ncols = float(meta.get("orig_n_tiles_cols", np.nan))
    nrows = float(meta.get("orig_n_tiles_rows", np.nan))

    slide_name = path.name.replace("_cells.json", "")
    cells = dat.get("cells", [])
    row = {
        "slide_name_raw": slide_name,
        "n_cells_total": len(cells),
        "mpp": mpp,
        "json_file": path.name,
    }

    if len(cells) == 0:
        return row

    coords = []
    labels = []
    probs = []

    for cell in cells:
        cent = cell.get("centroid", None)
        typ = cell.get("type", None)
        prob = cell.get("type_prob", np.nan)
        if cent is None or typ is None:
            continue

        lab = canonicalize_label(infer_type_name(typ, type_map))
        coords.append(cent)
        labels.append(lab)
        probs.append(prob)

    coords = np.asarray(coords, dtype=float)
    labels = np.asarray(labels)
    probs = np.asarray(probs, dtype=float)

    if len(coords) == 0:
        return row

    if np.isfinite(ncols) and np.isfinite(nrows):
        width_px = ncols * patch_size
        height_px = nrows * patch_size
    else:
        width_px = np.nanmax(coords[:, 0]) - np.nanmin(coords[:, 0])
        height_px = np.nanmax(coords[:, 1]) - np.nanmin(coords[:, 1])

    area_mm2 = (width_px * height_px * (mpp ** 2)) / 1e6
    if not np.isfinite(area_mm2) or area_mm2 <= 0:
        area_mm2 = np.nan

    row["tissue_area_mm2_approx"] = area_mm2
    row["mean_type_probability"] = float(np.nanmean(probs)) if len(probs) else np.nan

    total = len(labels)
    base_types = ["Neoplastic", "Inflammatory", "Connective", "Dead", "Epithelial"]

    for name in base_types:
        count = int(np.sum(labels == name))
        row[f"{name}_count"] = count
        row[f"{name}_fraction"] = count / total if total else np.nan
        row[f"{name}_density_per_mm2"] = safe_div(count, area_mm2)

    n_neo = row.get("Neoplastic_count", 0)
    n_inf = row.get("Inflammatory_count", 0)
    n_conn = row.get("Connective_count", 0)

    row["Inflammatory_to_Neoplastic_ratio"] = safe_div(n_inf, n_neo)
    row["Connective_to_Neoplastic_ratio"] = safe_div(n_conn, n_neo)
    row["Inflammatory_to_Connective_ratio"] = safe_div(n_inf, n_conn)

    # Coordinates by cell type
    neo = coords[labels == "Neoplastic"]
    inf = coords[labels == "Inflammatory"]
    conn = coords[labels == "Connective"]
    dead = coords[labels == "Dead"]

    # Tumour-immune contact features
    f_inf_neo = nearest_distance_features(inf, neo, mpp)
    for k, v in f_inf_neo.items():
        row[f"Inflammatory_to_Neoplastic_{k}"] = v

    f_neo_inf = nearest_distance_features(neo, inf, mpp)
    for k, v in f_neo_inf.items():
        row[f"Neoplastic_to_Inflammatory_{k}"] = v

    # Immune-stroma relation
    f_inf_conn = nearest_distance_features(inf, conn, mpp)
    for k, v in f_inf_conn.items():
        row[f"Inflammatory_to_Connective_{k}"] = v

    # Tumour-stroma relation
    f_neo_conn = nearest_distance_features(neo, conn, mpp)
    for k, v in f_neo_conn.items():
        row[f"Neoplastic_to_Connective_{k}"] = v

    # Tumour-necrosis/dead relation
    f_neo_dead = nearest_distance_features(neo, dead, mpp)
    for k, v in f_neo_dead.items():
        row[f"Neoplastic_to_Dead_{k}"] = v

    # Mechanistic composite features
    inf_near_neo_50 = row.get("Inflammatory_to_Neoplastic_within_50um_pct", np.nan)
    inf_near_conn_50 = row.get("Inflammatory_to_Connective_within_50um_pct", np.nan)
    neo_contact_inf_50 = row.get("Neoplastic_to_Inflammatory_within_50um_pct", np.nan)
    neo_contact_conn_50 = row.get("Neoplastic_to_Connective_within_50um_pct", np.nan)

    row["Tumour_immune_contact_score_50um"] = np.nanmean([inf_near_neo_50, neo_contact_inf_50])
    row["Immune_exclusion_index_50um"] = (
        (inf_near_conn_50 + 1e-6) / (inf_near_neo_50 + 1e-6)
        if np.isfinite(inf_near_conn_50) and np.isfinite(inf_near_neo_50) else np.nan
    )
    row["Stromal_barrier_score_50um"] = (
        np.nanmean([row.get("Connective_fraction", np.nan), neo_contact_conn_50]) *
        row.get("Immune_exclusion_index_50um", np.nan)
        if np.isfinite(row.get("Immune_exclusion_index_50um", np.nan)) else np.nan
    )
    row["Immune_desert_score"] = 1 - row.get("Inflammatory_fraction", np.nan) if np.isfinite(row.get("Inflammatory_fraction", np.nan)) else np.nan
    row["Tumour_stroma_contact_score_50um"] = np.nanmean([neo_contact_conn_50, row.get("Neoplastic_to_Connective_within_100um_pct", np.nan)])

    # kNN graph features
    edge = knn_edge_fractions(coords, labels, k=6)
    row.update(edge)

    # Add biologically interpretable kNN aliases if present
    row["kNN_tumour_immune_edge_fraction"] = row.get("kNN_edge_frac__Inflammatory__Neoplastic", np.nan)
    row["kNN_immune_stroma_edge_fraction"] = row.get("kNN_edge_frac__Connective__Inflammatory", np.nan)
    row["kNN_tumour_stroma_edge_fraction"] = row.get("kNN_edge_frac__Connective__Neoplastic", np.nan)

    return row


def build_cell_feature_table():
    json_files = sorted(CELL_JSON_DIR.glob("*_cells.json"))
    if not json_files:
        raise FileNotFoundError(f"未找到 *_cells.json: {CELL_JSON_DIR}")

    print("Found cell json files:", len(json_files))
    rows = []
    for i, p in enumerate(json_files, start=1):
        try:
            rows.append(extract_cell_json_features(p))
        except Exception as e:
            rows.append({
                "slide_name_raw": p.name.replace("_cells.json", ""),
                "json_file": p.name,
                "error": str(e),
            })
        if i % 25 == 0:
            print(f"  processed {i}/{len(json_files)}")

    feat = pd.DataFrame(rows)
    feat = add_match_keys(feat, "slide_name_raw", prefix="slide_")
    feat.to_csv(CELL_FEATURE_CACHE, index=False, encoding="utf-8-sig")
    return feat


if CELL_FEATURE_CACHE.exists():
    cell_feat = pd.read_csv(CELL_FEATURE_CACHE)
    print("Loaded cached cell features:", cell_feat.shape)
else:
    cell_feat = build_cell_feature_table()
    print("Built cell features:", cell_feat.shape)

# Keep informative numeric cell-spatial features
cell_num_cols = cell_feat.select_dtypes(include=[np.number]).columns.tolist()
cell_num_cols = [
    c for c in cell_num_cols
    if cell_feat[c].notna().sum() >= 10 and cell_feat[c].nunique(dropna=True) > 1
]

# Prioritize TME features; exclude raw counts unless you want them
exclude_patterns = ["_count"]
cell_num_cols = [c for c in cell_num_cols if not any(p in c for p in exclude_patterns)]

cell8 = cell_feat.groupby("slide_key8")[cell_num_cols].mean().reset_index()
cell7 = cell_feat.groupby("slide_key7")[cell_num_cols].mean().reset_index()
cell8 = cell8.rename(columns={c: f"cell__{c}" for c in cell_num_cols})
cell7 = cell7.rename(columns={c: f"cell__{c}" for c in cell_num_cols})

print("Usable cell-spatial features:", len(cell_num_cols))


# ============================================================
# 4. Merge cell-spatial TME features with clinical survival data
# ============================================================
def merge_by_8_then_7(base, feat8, feat7):
    df8 = base.merge(feat8, left_on="path_key8", right_on="slide_key8", how="left")
    feat_cols = [c for c in df8.columns if c.startswith("cell__")]

    missing = df8[feat_cols].isna().all(axis=1)
    if missing.any():
        tmp = base.loc[missing].merge(feat7, left_on="path_key7", right_on="slide_key7", how="left")
        for c in feat_cols:
            if c in tmp.columns:
                df8.loc[missing, c] = tmp[c].values

    return df8


dat = merge_by_8_then_7(clin, cell8, cell7)

# Deduplicate by centre + pathology prefix; keep most outcome-complete
dat["outcome_completeness"] = dat[["ORR", "OS_time", "OS_status", "PFS_TTF_time",
                                   "PFS_TTF_status", "TTF_time", "TTF_status"]].notna().sum(axis=1)
dat = dat.sort_values(["centre", "path_key8", "outcome_completeness"], ascending=[True, True, False])
dat = dat.drop_duplicates(subset=["centre", "path_key8", "path_key7"], keep="first").reset_index(drop=True)

cell_cols = [c for c in dat.columns if c.startswith("cell__")]
print("Merged analytic rows:", dat.shape)
print("Cell-spatial matched patients:", dat[cell_cols].notna().any(axis=1).sum())

dat.to_csv(TABLE_DIR / "analytic_dataset_cell_spatial_TME_clinical.csv", index=False, encoding="utf-8-sig")


# ============================================================
# 5. Cell-spatial survival screening: Cox + KM log-rank
# ============================================================
def km_and_cox_for_marker(df, marker, time_col, status_col, endpoint_key):
    sub = df[[marker, time_col, status_col, "centre"]].copy()
    sub[marker] = pd.to_numeric(sub[marker], errors="coerce")
    sub[time_col] = pd.to_numeric(sub[time_col], errors="coerce")
    sub[status_col] = pd.to_numeric(sub[status_col], errors="coerce")
    sub = sub.dropna()
    sub = sub[(sub[time_col] > 0) & (sub[status_col].isin([0, 1]))]

    if len(sub) < MIN_TOTAL_N or sub[status_col].sum() < MIN_TOTAL_EVENTS:
        return None

    # Median stratification
    cut = sub[marker].median()
    sub["group"] = np.where(sub[marker] >= cut, "High", "Low")
    cut_method = "median"

    # If median groups are too imbalanced in events, fallback to upper/lower tertile
    n_high = (sub["group"] == "High").sum()
    n_low = (sub["group"] == "Low").sum()
    e_high = sub.loc[sub["group"] == "High", status_col].sum()
    e_low = sub.loc[sub["group"] == "Low", status_col].sum()

    if n_high < MIN_GROUP_N or n_low < MIN_GROUP_N or e_high < MIN_GROUP_EVENTS or e_low < MIN_GROUP_EVENTS:
        q33, q67 = sub[marker].quantile([0.33, 0.67])
        sub2 = sub[(sub[marker] <= q33) | (sub[marker] >= q67)].copy()
        sub2["group"] = np.where(sub2[marker] >= q67, "High", "Low")
        if (
            len(sub2) >= MIN_TOTAL_N and
            (sub2["group"] == "High").sum() >= MIN_GROUP_N and
            (sub2["group"] == "Low").sum() >= MIN_GROUP_N and
            sub2.loc[sub2["group"] == "High", status_col].sum() >= MIN_GROUP_EVENTS and
            sub2.loc[sub2["group"] == "Low", status_col].sum() >= MIN_GROUP_EVENTS
        ):
            sub = sub2
            cut = q67
            cut_method = "upper_vs_lower_tertile"
        else:
            return None

    high = sub[sub["group"] == "High"]
    low = sub[sub["group"] == "Low"]

    lr = logrank_test(
        high[time_col], low[time_col],
        event_observed_A=high[status_col],
        event_observed_B=low[status_col]
    )

    # Cox continuous z-score
    cox_df = sub[[marker, time_col, status_col]].copy()
    cox_df["marker_z"] = zscore_series(cox_df[marker])
    try:
        cph = CoxPHFitter()
        cph.fit(cox_df[["marker_z", time_col, status_col]],
                duration_col=time_col, event_col=status_col, robust=True)
        cox_s = cph.summary.loc["marker_z"]
        hr_cont = float(cox_s["exp(coef)"])
        hr_cont_low = float(cox_s["exp(coef) lower 95%"])
        hr_cont_high = float(cox_s["exp(coef) upper 95%"])
        p_cox_cont = float(cox_s["p"])
        coef_cont = float(cox_s["coef"])
    except Exception:
        hr_cont = hr_cont_low = hr_cont_high = p_cox_cont = coef_cont = np.nan

    # Cox high vs low
    cox_grp = sub[[time_col, status_col, "group"]].copy()
    cox_grp["High_vs_Low"] = (cox_grp["group"] == "High").astype(int)
    try:
        cph2 = CoxPHFitter()
        cph2.fit(cox_grp[[time_col, status_col, "High_vs_Low"]],
                 duration_col=time_col, event_col=status_col, robust=True)
        grp_s = cph2.summary.loc["High_vs_Low"]
        hr_group = float(grp_s["exp(coef)"])
        hr_group_low = float(grp_s["exp(coef) lower 95%"])
        hr_group_high = float(grp_s["exp(coef) upper 95%"])
        p_cox_group = float(grp_s["p"])
    except Exception:
        hr_group = hr_group_low = hr_group_high = p_cox_group = np.nan

    return {
        "feature": marker,
        "endpoint": endpoint_key,
        "n": int(len(sub)),
        "events": int(sub[status_col].sum()),
        "cut": float(cut) if np.isfinite(cut) else np.nan,
        "cut_method": cut_method,
        "n_high": int((sub["group"] == "High").sum()),
        "n_low": int((sub["group"] == "Low").sum()),
        "events_high": int(sub.loc[sub["group"] == "High", status_col].sum()),
        "events_low": int(sub.loc[sub["group"] == "Low", status_col].sum()),
        "logrank_p": float(lr.p_value),
        "HR_per_z": hr_cont,
        "HR_per_z_low": hr_cont_low,
        "HR_per_z_high": hr_cont_high,
        "cox_p_per_z": p_cox_cont,
        "coef_per_z": coef_cont,
        "HR_high_vs_low": hr_group,
        "HR_high_vs_low_low": hr_group_low,
        "HR_high_vs_low_high": hr_group_high,
        "cox_p_high_vs_low": p_cox_group,
    }


screen_rows = []
for endpoint_key, (time_col, status_col, endpoint_label) in ENDPOINTS.items():
    for marker in cell_cols:
        r = km_and_cox_for_marker(dat, marker, time_col, status_col, endpoint_key)
        if r is not None:
            screen_rows.append(r)

screen = pd.DataFrame(screen_rows)
if len(screen) == 0:
    raise RuntimeError("没有任何 cell-spatial 指标满足最小样本量/事件数要求，无法绘制有意义的生存曲线。")

# FDR within each endpoint
screen["q_logrank"] = np.nan
screen["q_cox_per_z"] = np.nan
for ep in screen["endpoint"].dropna().unique():
    idx = screen["endpoint"] == ep
    screen.loc[idx, "q_logrank"] = multipletests(screen.loc[idx, "logrank_p"].values, method="fdr_bh")[1]
    pvals = screen.loc[idx, "cox_p_per_z"].fillna(1).values
    screen.loc[idx, "q_cox_per_z"] = multipletests(pvals, method="fdr_bh")[1]

screen["meaningful"] = (
    (screen["logrank_p"] < P_LOGRANK_CUTOFF) &
    (screen["cox_p_per_z"] < P_COX_CUTOFF)
)

# Add mechanism labels
def classify_spatial_feature(feature):
    f = feature.lower()
    if "tumour_immune_contact" in f or "tumor_immune_contact" in f:
        return "Tumour–immune contact"
    if "inflammatory_to_neoplastic" in f or "neoplastic_to_inflammatory" in f:
        return "Tumour–immune proximity"
    if "knn_tumour_immune" in f or "inflammatory__neoplastic" in f:
        return "Tumour–immune graph contact"
    if "immune_exclusion" in f:
        return "Immune exclusion"
    if "stromal_barrier" in f:
        return "Stromal barrier"
    if "connective" in f:
        return "Stromal/connective state"
    if "dead" in f or "necrosis" in f:
        return "Cell death/necrosis state"
    if "inflammatory" in f:
        return "Inflammatory infiltration"
    if "neoplastic" in f:
        return "Tumour cell state"
    return "Other spatial/TME feature"

screen["mechanism_class"] = screen["feature"].apply(classify_spatial_feature)
screen = screen.sort_values(["meaningful", "endpoint", "logrank_p"], ascending=[False, True, True])

screen.to_csv(TABLE_DIR / "cell_spatial_TME_survival_screen_all_results.csv", index=False, encoding="utf-8-sig")

selected = screen[screen["meaningful"]].copy()
selected.to_csv(TABLE_DIR / "cell_spatial_TME_survival_selected_P005_results.csv", index=False, encoding="utf-8-sig")

print("All tested cell-spatial endpoint pairs:", screen.shape)
print("Selected meaningful cell-spatial endpoint pairs:", selected.shape)
if len(selected) > 0:
    print(selected[["feature", "mechanism_class", "endpoint", "n", "events", "logrank_p",
                    "cox_p_per_z", "HR_per_z", "HR_per_z_low", "HR_per_z_high"]].head(30).to_string(index=False))
else:
    print("No cell-spatial TME biomarker reached log-rank P < 0.05 and Cox P < 0.05.")


# ============================================================
# 6. Plot significant KM curves and save raw plotting data
# ============================================================
def plot_km_curve_for_selected(df, row):
    marker = row["feature"]
    endpoint_key = row["endpoint"]
    time_col, status_col, endpoint_label = ENDPOINTS[endpoint_key]

    sub = df[[marker, time_col, status_col, "centre"]].copy()
    sub[marker] = pd.to_numeric(sub[marker], errors="coerce")
    sub[time_col] = pd.to_numeric(sub[time_col], errors="coerce")
    sub[status_col] = pd.to_numeric(sub[status_col], errors="coerce")
    sub = sub.dropna()
    sub = sub[(sub[time_col] > 0) & (sub[status_col].isin([0, 1]))]

    if row["cut_method"] == "upper_vs_lower_tertile":
        q33, q67 = sub[marker].quantile([0.33, 0.67])
        sub = sub[(sub[marker] <= q33) | (sub[marker] >= q67)].copy()
        sub["group"] = np.where(sub[marker] >= q67, "High", "Low")
        cut_label = "upper vs lower tertile"
    else:
        cut = float(row["cut"])
        sub["group"] = np.where(sub[marker] >= cut, "High", "Low")
        cut_label = "median"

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
        f"{row['mechanism_class']}\n"
        f"{cut_label}; N={int(row['n'])}, events={int(row['events'])}\n"
        f"log-rank P={row['logrank_p']:.3g}\n"
        f"HR/z={row['HR_per_z']:.2g} "
        f"({row['HR_per_z_low']:.2g}-{row['HR_per_z_high']:.2g})\n"
        f"Cox P={row['cox_p_per_z']:.3g}"
    )
    ax.text(
        0.03, 0.05, txt,
        transform=ax.transAxes,
        fontsize=7.3,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.78)
    )
    ax.legend(fontsize=8, frameon=False, loc="best")

    base = f"KM_{endpoint_key}_{shorten_feature_name(marker, 45)}"
    png, svg = savefig_dual(fig, base)

    # Raw plotting data
    raw_name = re.sub(r'[\\/:*?"<>|]+', "_", base)
    raw_path = TABLE_DIR / f"{raw_name}_plot_data.csv"
    raw_cols = ["centre", marker, time_col, status_col, "group"]
    sub[raw_cols].to_csv(raw_path, index=False, encoding="utf-8-sig")

    return {
        "feature": marker,
        "endpoint": endpoint_key,
        "mechanism_class": row["mechanism_class"],
        "png": png,
        "svg": svg,
        "raw_plot_data": str(raw_path),
    }


plot_records = []
if len(selected) > 0:
    for _, row in selected.iterrows():
        try:
            rec = plot_km_curve_for_selected(dat, row)
            plot_records.append(rec)
        except Exception as e:
            print("Failed to plot:", row["feature"], row["endpoint"], e)

plot_index = pd.DataFrame(plot_records)
plot_index.to_csv(TABLE_DIR / "cell_spatial_TME_generated_curve_index.csv", index=False, encoding="utf-8-sig")


# ============================================================
# 7. Endpoint grid summary figures
# ============================================================
def plot_km_on_axis(ax, df, row):
    marker = row["feature"]
    endpoint_key = row["endpoint"]
    time_col, status_col, endpoint_label = ENDPOINTS[endpoint_key]

    sub = df[[marker, time_col, status_col]].copy()
    sub[marker] = pd.to_numeric(sub[marker], errors="coerce")
    sub[time_col] = pd.to_numeric(sub[time_col], errors="coerce")
    sub[status_col] = pd.to_numeric(sub[status_col], errors="coerce")
    sub = sub.dropna()
    sub = sub[(sub[time_col] > 0) & (sub[status_col].isin([0, 1]))]

    if row["cut_method"] == "upper_vs_lower_tertile":
        q33, q67 = sub[marker].quantile([0.33, 0.67])
        sub = sub[(sub[marker] <= q33) | (sub[marker] >= q67)].copy()
        sub["group"] = np.where(sub[marker] >= q67, "High", "Low")
    else:
        sub["group"] = np.where(sub[marker] >= float(row["cut"]), "High", "Low")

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
        f"P={row['logrank_p']:.2g}\nHR/z={row['HR_per_z']:.2g}",
        transform=ax.transAxes,
        fontsize=7,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75)
    )
    ax.legend(fontsize=6, frameon=False)


def plot_endpoint_grid(endpoint_key, top_n=6):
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
    fig.suptitle(f"Significant cell-spatial TME biomarkers associated with {endpoint_label}",
                 fontsize=12, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    return savefig_dual(fig, f"KM_grid_significant_cell_spatial_TME_{endpoint_key}")


for ep in ENDPOINTS.keys():
    plot_endpoint_grid(ep, top_n=6)


# ============================================================
# 8. Forest plot for significant cell-spatial survival biomarkers
# ============================================================
def plot_survival_forest(endpoint_key, top_n=20):
    tab = selected[selected["endpoint"] == endpoint_key].copy()
    if len(tab) == 0:
        return

    tab = tab.sort_values("logrank_p").head(top_n).iloc[::-1]
    y = np.arange(len(tab))

    fig_h = max(4, 0.36 * len(tab) + 1.5)
    fig, ax = plt.subplots(figsize=(7.6, fig_h))

    vals = tab["HR_per_z"].values
    lows = tab["HR_per_z_low"].values
    highs = tab["HR_per_z_high"].values

    ax.errorbar(vals, y, xerr=np.vstack([vals - lows, highs - vals]), fmt="o", capsize=3, lw=1)
    ax.axvline(1, ls="--", color="gray", lw=1)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels([shorten_feature_name(x) for x in tab["feature"]], fontsize=8)
    ax.set_xlabel("Hazard ratio per 1 s.d. increase")
    _, _, endpoint_label = ENDPOINTS[endpoint_key]
    ax.set_title(f"Significant cell-spatial TME biomarkers for {endpoint_label}",
                 fontsize=11, weight="bold")
    ax.grid(axis="x", alpha=0.25)

    xlim = ax.get_xlim()
    for i, (_, row) in enumerate(tab.iterrows()):
        ax.text(xlim[1], i, f"P={row['cox_p_per_z']:.2g}; LR={row['logrank_p']:.2g}",
                va="center", fontsize=7)

    savefig_dual(fig, f"Forest_significant_cell_spatial_TME_{endpoint_key}")


for ep in ENDPOINTS.keys():
    plot_survival_forest(ep, top_n=20)


# ============================================================
# 9. Save Excel workbook with all statistics and raw data
# ============================================================
excel_out = OUTPUT_DIR / "cell_spatial_TME_survival_significant_KM_curves_statistics_and_raw_data.xlsx"

with pd.ExcelWriter(excel_out, engine="openpyxl") as writer:
    dat.to_excel(writer, sheet_name="analytic_dataset", index=False)
    cell_feat.to_excel(writer, sheet_name="slide_cell_spatial_features", index=False)
    screen.to_excel(writer, sheet_name="all_cell_TME_survival_tests", index=False)
    selected.to_excel(writer, sheet_name="selected_P005", index=False)
    plot_index.to_excel(writer, sheet_name="generated_curves", index=False)

    notes = pd.DataFrame({
        "item": [
            "clinical_input_dir",
            "cell_json_dir",
            "output_dir",
            "matching_rule",
            "feature_classes",
            "selection_rule",
            "PFS_note",
            "minimum_sample_rule",
        ],
        "value": [
            str(SURVIVAL_INPUT_DIR),
            str(CELL_JSON_DIR),
            str(OUTPUT_DIR),
            "Pathology ID matched to slide_name prefix: first 8 alphanumeric characters, then first 7 characters.",
            "Cell density/fraction, tumour–immune proximity, immune-exclusion index, stromal barrier score, kNN cell-type edge fractions.",
            "Generate KM curves only when log-rank P < 0.05 and Cox P < 0.05.",
            "PFS_TTF is estimated unless an independent progression date is available.",
            f"Total N>={MIN_TOTAL_N}, group N>={MIN_GROUP_N}, total events>={MIN_TOTAL_EVENTS}, group events>={MIN_GROUP_EVENTS}.",
        ]
    })
    notes.to_excel(writer, sheet_name="analysis_notes", index=False)

print("\nDone.")
print("Output directory:", OUTPUT_DIR)
print("Figures:", FIG_DIR)
print("Tables:", TABLE_DIR)
print("Excel:", excel_out)

if len(selected) == 0:
    print("\nNo significant cell-spatial TME KM curves generated.")
    print("Inspect all_cell_TME_survival_tests for exploratory results:")
    print(TABLE_DIR / "cell_spatial_TME_survival_screen_all_results.csv")
else:
    print("\nGenerated significant cell-spatial TME survival curves:")
    print(plot_index.head(30).to_string(index=False))
