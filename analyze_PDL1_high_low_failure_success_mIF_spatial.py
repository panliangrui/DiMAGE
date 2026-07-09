# -*- coding: utf-8 -*-
"""
Explore why PD-L1-high patients may have worse immunotherapy outcomes, and why PD-L1-low patients may do better,
using mIF quantitative biomarkers and cell-spatial tumour microenvironment (TME) features.

Core analysis question
----------------------
Among patients stratified by PD-L1 high vs low:
1) Which mIF markers are enriched in PD-L1-high non-benefit / poor-survival cases?
2) Which mIF markers are enriched in PD-L1-low benefit / good-survival cases?
3) Which cell-spatial TME features explain PD-L1-high failure?
   Examples: immune exclusion, stromal barrier, myeloid/stromal dominance, poor tumour–immune contact.
4) Which cell-spatial TME features explain PD-L1-low success?
   Examples: tumour–immune contact, inflammatory proximity to neoplastic cells, low immune exclusion.

Strict output rules
-------------------
- Only generate "main" plots when P < 0.05.
- Save every figure as PNG and SVG.
- Save every figure's raw plotting data.
- Save all statistical results to Excel and CSV.
- Exploratory optimal cutpoint results are saved separately and should not be treated as validated clinical thresholds.

Inputs
------
Clinical/survival tables:
    Y:\project\liver\survival

mIF summary:
    Z:\liver_ai\TME_mianyi\all_slides_summary_from_dat.csv

Cell JSON files:
    Z:\liver_ai\cell_liver\*_cells.json

Outputs
-------
    Y:\project\liver\baseline_hnnh\survival\PDL1_high_low_mechanism_analysis
"""

from pathlib import Path
import re
import json
import math
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import mannwhitneyu, fisher_exact
from scipy.spatial import cKDTree
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score, precision_recall_curve

warnings.filterwarnings("ignore")

# ============================================================
# 0. Paths and thresholds
# ============================================================
SURVIVAL_INPUT_DIR = Path(r"Y:\project\liver\survival")
MIF_CSV_PATH = Path(r"Z:\liver_ai\TME_mianyi\all_slides_summary_from_dat.csv")
CELL_JSON_DIR = Path(r"Z:\liver_ai\cell_liver")

OUTPUT_DIR = Path(r"Y:\project\liver\baseline_hnnh\survival\PDL1_high_low_mechanism_analysis")
FIG_DIR = OUTPUT_DIR / "figures_png_svg"
TABLE_DIR = OUTPUT_DIR / "tables_raw_data"
EXPLORATORY_DIR = OUTPUT_DIR / "exploratory_not_for_main"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)
EXPLORATORY_DIR.mkdir(parents=True, exist_ok=True)

CELL_FEATURE_CACHE = TABLE_DIR / "cell_spatial_TME_features_for_PDL1_analysis.csv"

P_CUTOFF = 0.05
MIN_TOTAL_N = 30
MIN_GROUP_N = 8
MIN_TOTAL_EVENTS = 8
MIN_GROUP_EVENTS = 3

PDL1_HIGH_METHOD = "median"  # options: "median", "upper_vs_lower_tertile", "clinical_cut_if_available"
PDL1_CLINICAL_CUT = None     # set e.g. 1.0 or 5.0 if a clinically meaningful PD-L1 field exists and should be used

RANDOM_SEED = 123
MAX_CELLS_FOR_KNN = 50000

ENDPOINTS = {
    "OS": ("OS_time", "OS_status", "Overall survival"),
    "estimated_PFS_TTF": ("PFS_TTF_time", "PFS_TTF_status", "Estimated PFS/TTF"),
    "TTF": ("TTF_time", "TTF_status", "Time to treatment failure"),
}

TYPE_NAME = {
    1: "Neoplastic",
    2: "Inflammatory",
    3: "Connective",
    4: "Dead",
    5: "Epithelial",
}

MIF_CLASSES = {
    "PDL1_related": ["PD-L1", "PDL1"],
    "Checkpoint": ["PD-1", "PD1", "LAG", "TIM", "CTLA"],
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
# 1. Utilities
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


def safe_div(a, b):
    if b is None or b == 0 or not np.isfinite(b):
        return np.nan
    return a / b


def shorten_name(s, max_len=90):
    s = str(s)
    s = s.replace("mIF__", "")
    s = s.replace("cell__", "")
    s = s.replace("_area_fraction_pct", "_area%")
    s = s.replace("_density_per_mm2", "_density")
    s = s.replace("_within_50um_pct", "_≤50µm")
    s = s.replace("_within_100um_pct", "_≤100µm")
    s = s.replace("_within_20um_pct", "_≤20µm")
    s = s.replace("_median_dist_um", "_median_dist")
    s = s.replace("kNN_edge_frac__", "kNN edge ")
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


def classify_spatial_feature(feature):
    f = feature.lower()
    if "tumour_immune_contact" in f or "tumor_immune_contact" in f:
        return "Tumour–immune contact"
    if "inflammatory_to_neoplastic" in f or "neoplastic_to_inflammatory" in f:
        return "Tumour–immune proximity"
    if "inflammatory__neoplastic" in f or "knn_tumour_immune" in f:
        return "Tumour–immune graph contact"
    if "immune_exclusion" in f:
        return "Immune exclusion"
    if "stromal_barrier" in f:
        return "Stromal barrier"
    if "connective" in f:
        return "Stromal/connective state"
    if "dead" in f:
        return "Cell death/necrosis"
    if "inflammatory" in f:
        return "Inflammatory infiltration"
    return "Other_spatial_TME"


def cohen_d(x1, x0):
    x1 = pd.to_numeric(pd.Series(x1), errors="coerce").dropna().values
    x0 = pd.to_numeric(pd.Series(x0), errors="coerce").dropna().values
    if len(x1) < 2 or len(x0) < 2:
        return np.nan
    s1, s0 = np.var(x1, ddof=1), np.var(x0, ddof=1)
    sp = np.sqrt(((len(x1)-1)*s1 + (len(x0)-1)*s0) / (len(x1)+len(x0)-2))
    if not np.isfinite(sp) or sp == 0:
        return np.nan
    return (np.mean(x1) - np.mean(x0)) / sp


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
    os_time_col = find_col(df, exact=["OS时间（月）", "OS时间(月)", "OS_time_months", "OS_months", "OS"], contains=["OS时间"])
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

    for c in ["ORR", "OS_status", "PFS_TTF_status", "TTF_status"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df.loc[~df[c].isin([0, 1]), c] = np.nan
    for c in ["OS_time", "PFS_TTF_time", "TTF_time"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df.loc[df[c] <= 0, c] = np.nan

    return df


clin = standardize_clinical(load_survival_tables())


# ============================================================
# 3. Load mIF and merge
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

mif_num_cols = []
for c in mif.select_dtypes(include=[np.number]).columns:
    if c in {"slide_key_clean", "slide_key8", "slide_key7"}:
        continue
    x = pd.to_numeric(mif[c], errors="coerce")
    if x.notna().sum() >= 10 and x.nunique(dropna=True) > 1:
        mif_num_cols.append(c)

if len(mif_num_cols) == 0:
    raise RuntimeError("mIF CSV 中没有可用数值型指标。")

mif8 = mif.groupby("slide_key8")[mif_num_cols].mean().reset_index()
mif7 = mif.groupby("slide_key7")[mif_num_cols].mean().reset_index()
mif8 = mif8.rename(columns={c: f"mIF__{c}" for c in mif_num_cols})
mif7 = mif7.rename(columns={c: f"mIF__{c}" for c in mif_num_cols})


def merge_by_8_then_7(base, feat8, feat7, prefix):
    df8 = base.merge(feat8, left_on="path_key8", right_on="slide_key8", how="left")
    feat_cols = [c for c in df8.columns if c.startswith(prefix)]
    missing = df8[feat_cols].isna().all(axis=1)
    if missing.any():
        tmp = base.loc[missing].merge(feat7, left_on="path_key7", right_on="slide_key7", how="left")
        for c in feat_cols:
            if c in tmp.columns:
                df8.loc[missing, c] = tmp[c].values
    return df8


dat = merge_by_8_then_7(clin, mif8, mif7, "mIF__")
mif_cols = [c for c in dat.columns if c.startswith("mIF__")]
print("mIF features:", len(mif_cols))


# ============================================================
# 4. Extract cell-spatial TME features
# ============================================================
def infer_type_name(code, type_map):
    if type_map:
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


def canonicalize_label(label):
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


def extract_cell_json_features(path):
    with open(path, "r", encoding="utf-8") as f:
        js = json.load(f)
    meta = js.get("wsi_metadata", {})
    type_map = js.get("type_map", {})
    mpp = float(meta.get("base_mpp", meta.get("target_patch_mpp", 0.25)))
    patch_size = float(meta.get("patch_size", 1024))
    ncols = float(meta.get("orig_n_tiles_cols", np.nan))
    nrows = float(meta.get("orig_n_tiles_rows", np.nan))
    cells = js.get("cells", [])
    slide_name = path.name.replace("_cells.json", "")

    row = {"slide_name_raw": slide_name, "json_file": path.name, "n_cells_total": len(cells), "mpp": mpp}
    if len(cells) == 0:
        return row

    coords, labels, probs = [], [], []
    for cell in cells:
        cent = cell.get("centroid", None)
        typ = cell.get("type", None)
        prob = cell.get("type_prob", np.nan)
        if cent is None or typ is None:
            continue
        coords.append(cent)
        labels.append(canonicalize_label(infer_type_name(typ, type_map)))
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

    base_types = ["Neoplastic", "Inflammatory", "Connective", "Dead", "Epithelial"]
    total = len(labels)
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

    neo = coords[labels == "Neoplastic"]
    inf = coords[labels == "Inflammatory"]
    conn = coords[labels == "Connective"]
    dead = coords[labels == "Dead"]

    pairs = [
        ("Inflammatory_to_Neoplastic", inf, neo),
        ("Neoplastic_to_Inflammatory", neo, inf),
        ("Inflammatory_to_Connective", inf, conn),
        ("Neoplastic_to_Connective", neo, conn),
        ("Neoplastic_to_Dead", neo, dead),
    ]
    for prefix, a, b in pairs:
        feats = nearest_distance_features(a, b, mpp)
        for k, v in feats.items():
            row[f"{prefix}_{k}"] = v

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

    edge = knn_edge_fractions(coords, labels, k=6)
    row.update(edge)
    row["kNN_tumour_immune_edge_fraction"] = row.get("kNN_edge_frac__Inflammatory__Neoplastic", np.nan)
    row["kNN_immune_stroma_edge_fraction"] = row.get("kNN_edge_frac__Connective__Inflammatory", np.nan)
    row["kNN_tumour_stroma_edge_fraction"] = row.get("kNN_edge_frac__Connective__Neoplastic", np.nan)

    return row


def build_cell_feature_table():
    if CELL_FEATURE_CACHE.exists():
        feat = pd.read_csv(CELL_FEATURE_CACHE)
        print("Loaded cached cell features:", feat.shape)
        return feat
    json_files = sorted(CELL_JSON_DIR.glob("*_cells.json"))
    if not json_files:
        print("No cell JSON files found; spatial analysis will be skipped:", CELL_JSON_DIR)
        return pd.DataFrame()
    rows = []
    print("Found cell json:", len(json_files))
    for i, p in enumerate(json_files, 1):
        try:
            rows.append(extract_cell_json_features(p))
        except Exception as e:
            rows.append({"slide_name_raw": p.name.replace("_cells.json", ""), "json_file": p.name, "error": str(e)})
        if i % 25 == 0:
            print(" processed", i, "/", len(json_files))
    feat = pd.DataFrame(rows)
    feat = add_match_keys(feat, "slide_name_raw", prefix="slide_")
    feat.to_csv(CELL_FEATURE_CACHE, index=False, encoding="utf-8-sig")
    return feat


cell_feat = build_cell_feature_table()
if len(cell_feat) > 0:
    cell_num_cols = []
    for c in cell_feat.select_dtypes(include=[np.number]).columns:
        if "_count" in c:
            continue
        x = pd.to_numeric(cell_feat[c], errors="coerce")
        if x.notna().sum() >= 10 and x.nunique(dropna=True) > 1:
            cell_num_cols.append(c)

    cell8 = cell_feat.groupby("slide_key8")[cell_num_cols].mean().reset_index()
    cell7 = cell_feat.groupby("slide_key7")[cell_num_cols].mean().reset_index()
    cell8 = cell8.rename(columns={c: f"cell__{c}" for c in cell_num_cols})
    cell7 = cell7.rename(columns={c: f"cell__{c}" for c in cell_num_cols})
    dat = merge_by_8_then_7(dat, cell8, cell7, "cell__")
else:
    cell_num_cols = []

cell_cols = [c for c in dat.columns if c.startswith("cell__")]
print("cell-spatial features:", len(cell_cols))

# Deduplicate by centre + path key
dat["outcome_completeness"] = dat[["ORR", "OS_time", "OS_status", "PFS_TTF_time", "PFS_TTF_status", "TTF_time", "TTF_status"]].notna().sum(axis=1)
dat = dat.sort_values(["centre", "path_key8", "outcome_completeness"], ascending=[True, True, False])
dat = dat.drop_duplicates(subset=["centre", "path_key8", "path_key7"], keep="first").reset_index(drop=True)


# ============================================================
# 5. Define PD-L1 score and PD-L1 high/low groups
# ============================================================
def choose_pdl1_column(df):
    # Prefer area_fraction, then CPS/TPS, then any PDL1/PD-L1 numeric feature
    candidates = [c for c in df.columns if c.startswith("mIF__") and ("PDL1" in c.upper() or "PD-L1" in c.upper())]
    if not candidates:
        raise RuntimeError("未在 mIF 指标中找到 PD-L1 / PDL1 相关列。请检查 all_slides_summary_from_dat.csv 的列名。")

    def rank(c):
        cu = c.upper()
        score = 0
        if "AREA" in cu or "FRACTION" in cu:
            score -= 100
        if "CPS" in cu:
            score -= 80
        if "TPS" in cu:
            score -= 70
        if "DENSITY" in cu:
            score -= 60
        if "PCT" in cu or "%" in cu:
            score -= 40
        # prefer fewer separators / simpler names
        score += len(c) * 0.01
        return score

    candidates = sorted(candidates, key=rank)
    return candidates[0], candidates


PDL1_COL, PDL1_CANDIDATES = choose_pdl1_column(dat)
dat["PDL1_score"] = pd.to_numeric(dat[PDL1_COL], errors="coerce")
print("Using PD-L1 column:", PDL1_COL)
print("Other PD-L1 candidates:", PDL1_CANDIDATES[:20])

# Define PD-L1 groups
pdl1_sub = dat["PDL1_score"].dropna()
if PDL1_HIGH_METHOD == "clinical_cut_if_available" and PDL1_CLINICAL_CUT is not None:
    cut = float(PDL1_CLINICAL_CUT)
    dat["PDL1_group"] = np.where(dat["PDL1_score"] >= cut, "PDL1-high", "PDL1-low")
    pdl1_cut_label = f"clinical cut-off: {cut:g}"
elif PDL1_HIGH_METHOD == "upper_vs_lower_tertile":
    q33, q67 = pdl1_sub.quantile([0.33, 0.67])
    dat["PDL1_group"] = np.nan
    dat.loc[dat["PDL1_score"] <= q33, "PDL1_group"] = "PDL1-low"
    dat.loc[dat["PDL1_score"] >= q67, "PDL1_group"] = "PDL1-high"
    pdl1_cut_label = "upper vs lower tertile"
else:
    cut = pdl1_sub.median()
    dat["PDL1_group"] = np.where(dat["PDL1_score"] >= cut, "PDL1-high", "PDL1-low")
    dat.loc[dat["PDL1_score"].isna(), "PDL1_group"] = np.nan
    pdl1_cut_label = f"median cut-off: {cut:.4g}"

print(dat["PDL1_group"].value_counts(dropna=False))


# ============================================================
# 6. Define "PD-L1-high failure" and "PD-L1-low success" phenotypes
# ============================================================
# ORR-based phenotype if ORR available:
dat["PDL1_high_failure_ORR"] = np.where((dat["PDL1_group"] == "PDL1-high") & (dat["ORR"] == 0), 1,
                                np.where((dat["PDL1_group"] == "PDL1-high") & (dat["ORR"] == 1), 0, np.nan))

dat["PDL1_low_success_ORR"] = np.where((dat["PDL1_group"] == "PDL1-low") & (dat["ORR"] == 1), 1,
                               np.where((dat["PDL1_group"] == "PDL1-low") & (dat["ORR"] == 0), 0, np.nan))

# Survival-based phenotype: good/bad by endpoint median survival within PD-L1 subgroup
for ep, (time_col, status_col, label) in ENDPOINTS.items():
    # Poor outcome among PD-L1-high: event and shorter time than median among high
    high = dat[dat["PDL1_group"] == "PDL1-high"].copy()
    if high[time_col].notna().sum() >= 20:
        med_high = high[time_col].median()
        dat[f"PDL1_high_poor_{ep}"] = np.where(
            (dat["PDL1_group"] == "PDL1-high") & (dat[status_col] == 1) & (dat[time_col] <= med_high), 1,
            np.where((dat["PDL1_group"] == "PDL1-high") & (dat[time_col].notna()), 0, np.nan)
        )
    else:
        dat[f"PDL1_high_poor_{ep}"] = np.nan

    # Good outcome among PD-L1-low: no event or longer time than median among low
    low = dat[dat["PDL1_group"] == "PDL1-low"].copy()
    if low[time_col].notna().sum() >= 20:
        med_low = low[time_col].median()
        dat[f"PDL1_low_good_{ep}"] = np.where(
            (dat["PDL1_group"] == "PDL1-low") & ((dat[status_col] == 0) | (dat[time_col] > med_low)), 1,
            np.where((dat["PDL1_group"] == "PDL1-low") & (dat[time_col].notna()), 0, np.nan)
        )
    else:
        dat[f"PDL1_low_good_{ep}"] = np.nan

dat.to_csv(TABLE_DIR / "analytic_dataset_PDL1_high_low_mIF_spatial.csv", index=False, encoding="utf-8-sig")


# ============================================================
# 7. Feature modules and composite scores
# ============================================================
def cols_by_keywords(cols, keywords):
    out = []
    for c in cols:
        cu = c.upper()
        if any(k.upper() in cu for k in keywords):
            out.append(c)
    return sorted(set(out))


def module_score(df, cols, name, reverse=False):
    cols = [c for c in cols if c in df.columns and pd.to_numeric(df[c], errors="coerce").notna().sum() >= 10]
    if len(cols) == 0:
        df[name] = np.nan
        return []
    zmat = pd.concat([zscore_series(df[c]) for c in cols], axis=1)
    zmat.columns = cols
    score = zmat.mean(axis=1)
    df[name] = -score if reverse else score
    return cols


# mIF modules
tcell_mif_cols = cols_by_keywords(mif_cols, ["CD8", "CD3", "CD4", "T-bet", "TBET"])
checkpoint_mif_cols = cols_by_keywords(mif_cols, ["PD-1", "PD1", "PD-L1", "PDL1"])
myeloid_mif_cols = cols_by_keywords(mif_cols, ["CD68", "CD14", "CD16", "CD11c"])
stromal_mif_cols = cols_by_keywords(mif_cols, ["CD34", "Transgelin", "Actin"])
immune_engage_mif_cols = cols_by_keywords(mif_cols, ["Caspase3", "CD138", "Tryptase", "Ki67"])

used_tcell = module_score(dat, tcell_mif_cols, "mIF_Tcell_inflamed_score")
used_checkpoint = module_score(dat, checkpoint_mif_cols, "mIF_Checkpoint_score")
used_myeloid = module_score(dat, myeloid_mif_cols, "mIF_Myeloid_score")
used_stromal = module_score(dat, stromal_mif_cols, "mIF_Stromal_score")
used_engage = module_score(dat, immune_engage_mif_cols, "mIF_Immune_engagement_score")

# spatial modules
tumour_immune_contact_cols = cols_by_keywords(cell_cols, [
    "Tumour_immune_contact", "Inflammatory_to_Neoplastic_within",
    "Neoplastic_to_Inflammatory_within", "kNN_tumour_immune_edge",
    "Inflammatory__Neoplastic"
])
immune_exclusion_cols = cols_by_keywords(cell_cols, [
    "Immune_exclusion", "Inflammatory_to_Connective_within",
    "kNN_immune_stroma", "Connective__Inflammatory"
])
stromal_barrier_cols = cols_by_keywords(cell_cols, [
    "Stromal_barrier", "Connective_fraction", "Connective_density",
    "Connective_to_Neoplastic", "Tumour_stroma_contact",
    "kNN_tumour_stroma", "Connective__Neoplastic"
])
immune_desert_cols = cols_by_keywords(cell_cols, ["Immune_desert", "Inflammatory_fraction", "Inflammatory_density"])

used_tic = module_score(dat, tumour_immune_contact_cols, "Spatial_Tumour_immune_contact_score")
used_excl = module_score(dat, immune_exclusion_cols, "Spatial_Immune_exclusion_score")
used_stromal_sp = module_score(dat, stromal_barrier_cols, "Spatial_Stromal_barrier_score")
used_desert = module_score(dat, immune_desert_cols, "Spatial_Immune_desert_or_infiltration_score")

# Hypothesis-driven resistance and benefit scores
dat["PDL1_high_failure_score"] = (
    zscore_series(dat["mIF_Checkpoint_score"]) +
    zscore_series(dat["mIF_Myeloid_score"]) +
    zscore_series(dat["mIF_Stromal_score"]) +
    zscore_series(dat["Spatial_Immune_exclusion_score"]) +
    zscore_series(dat["Spatial_Stromal_barrier_score"]) -
    zscore_series(dat["Spatial_Tumour_immune_contact_score"])
)

dat["PDL1_low_success_score"] = (
    zscore_series(dat["mIF_Tcell_inflamed_score"]) +
    zscore_series(dat["mIF_Immune_engagement_score"]) +
    zscore_series(dat["Spatial_Tumour_immune_contact_score"]) -
    zscore_series(dat["mIF_Myeloid_score"]) -
    zscore_series(dat["Spatial_Immune_exclusion_score"]) -
    zscore_series(dat["Spatial_Stromal_barrier_score"])
)

module_features = [
    "mIF_Tcell_inflamed_score", "mIF_Checkpoint_score", "mIF_Myeloid_score",
    "mIF_Stromal_score", "mIF_Immune_engagement_score",
    "Spatial_Tumour_immune_contact_score", "Spatial_Immune_exclusion_score",
    "Spatial_Stromal_barrier_score", "Spatial_Immune_desert_or_infiltration_score",
    "PDL1_high_failure_score", "PDL1_low_success_score"
]


# ============================================================
# 8. Statistical tests: PDL1-high failure vs high responder; PDL1-low success vs low failure
# ============================================================
candidate_features = sorted(set(mif_cols + cell_cols + module_features))
candidate_features = [c for c in candidate_features if c in dat.columns and pd.to_numeric(dat[c], errors="coerce").notna().sum() >= 20 and pd.to_numeric(dat[c], errors="coerce").nunique(dropna=True) >= 3]


def group_compare(df, y_col, features, label):
    rows = []
    y = pd.to_numeric(df[y_col], errors="coerce")
    for f in features:
        x = pd.to_numeric(df[f], errors="coerce")
        sub = pd.DataFrame({"x": x, "y": y}).dropna()
        sub = sub[sub["y"].isin([0, 1])]
        if len(sub) < MIN_TOTAL_N or sub["y"].sum() < MIN_GROUP_N or (sub["y"] == 0).sum() < MIN_GROUP_N:
            continue
        x1 = sub.loc[sub["y"] == 1, "x"]
        x0 = sub.loc[sub["y"] == 0, "x"]
        try:
            p = mannwhitneyu(x1, x0, alternative="two-sided").pvalue
        except Exception:
            p = np.nan
        d = cohen_d(x1, x0)
        rows.append({
            "analysis": label,
            "outcome": y_col,
            "feature": f,
            "n": len(sub),
            "n_positive": int(sub["y"].sum()),
            "n_negative": int((sub["y"] == 0).sum()),
            "mean_positive": float(np.mean(x1)),
            "mean_negative": float(np.mean(x0)),
            "median_positive": float(np.median(x1)),
            "median_negative": float(np.median(x0)),
            "effect_cohen_d_pos_minus_neg": d,
            "p_mannwhitney": p,
            "feature_type": "mIF" if f.startswith("mIF__") or f.startswith("mIF_") else ("spatial" if f.startswith("cell__") or f.startswith("Spatial_") else "composite"),
            "mechanism_class": classify_mif_feature(f) if f.startswith("mIF") else classify_spatial_feature(f),
        })
    out = pd.DataFrame(rows)
    if len(out) > 0:
        out["q_FDR"] = multipletests(out["p_mannwhitney"].fillna(1).values, method="fdr_bh")[1]
        out = out.sort_values("p_mannwhitney")
    return out


high_failure_compare_ORR = group_compare(dat, "PDL1_high_failure_ORR", candidate_features, "PDL1-high failure vs PDL1-high responder")
low_success_compare_ORR = group_compare(dat, "PDL1_low_success_ORR", candidate_features, "PDL1-low success vs PDL1-low nonresponder")

# survival phenotype comparisons
comparison_tables = [high_failure_compare_ORR, low_success_compare_ORR]
for ep in ENDPOINTS:
    comparison_tables.append(group_compare(dat, f"PDL1_high_poor_{ep}", candidate_features, f"PDL1-high poor {ep} vs non-poor"))
    comparison_tables.append(group_compare(dat, f"PDL1_low_good_{ep}", candidate_features, f"PDL1-low good {ep} vs non-good"))

comparison_all = pd.concat([x for x in comparison_tables if x is not None and len(x) > 0], ignore_index=True) if any(len(x) for x in comparison_tables) else pd.DataFrame()
comparison_all.to_csv(TABLE_DIR / "PDL1_high_low_feature_group_comparisons_all.csv", index=False, encoding="utf-8-sig")
comparison_sig = comparison_all[comparison_all["p_mannwhitney"] < P_CUTOFF].copy() if len(comparison_all) > 0 else pd.DataFrame()
comparison_sig.to_csv(TABLE_DIR / "PDL1_high_low_feature_group_comparisons_P005.csv", index=False, encoding="utf-8-sig")


# ============================================================
# 9. Interaction analysis: does marker explain outcome differently by PD-L1 high/low?
# ============================================================
def logistic_interaction_ORR(df, features):
    rows = []
    sub0 = df[["ORR", "PDL1_group"] + features].copy()
    sub0["PDL1_high_binary"] = np.where(sub0["PDL1_group"] == "PDL1-high", 1, np.where(sub0["PDL1_group"] == "PDL1-low", 0, np.nan))
    for f in features:
        sub = sub0[["ORR", "PDL1_high_binary", f]].copy()
        sub["ORR"] = pd.to_numeric(sub["ORR"], errors="coerce")
        sub["PDL1_high_binary"] = pd.to_numeric(sub["PDL1_high_binary"], errors="coerce")
        sub[f] = pd.to_numeric(sub[f], errors="coerce")
        sub = sub.dropna()
        sub = sub[sub["ORR"].isin([0, 1])]
        if len(sub) < MIN_TOTAL_N or sub["ORR"].nunique() < 2 or sub[f].nunique() < 3:
            continue
        sub["x"] = zscore_series(sub[f])
        sub["interaction"] = sub["x"] * sub["PDL1_high_binary"]
        try:
            X = sm.add_constant(sub[["x", "PDL1_high_binary", "interaction"]])
            model = sm.Logit(sub["ORR"].astype(int), X).fit(disp=0, maxiter=200)
            rows.append({
                "feature": f,
                "n": len(sub),
                "events_response": int(sub["ORR"].sum()),
                "OR_feature": float(np.exp(model.params["x"])),
                "p_feature": float(model.pvalues["x"]),
                "OR_PDL1_high": float(np.exp(model.params["PDL1_high_binary"])),
                "p_PDL1_high": float(model.pvalues["PDL1_high_binary"]),
                "OR_interaction": float(np.exp(model.params["interaction"])),
                "p_interaction": float(model.pvalues["interaction"]),
                "feature_type": "mIF" if f.startswith("mIF__") or f.startswith("mIF_") else ("spatial" if f.startswith("cell__") or f.startswith("Spatial_") else "composite"),
                "mechanism_class": classify_mif_feature(f) if f.startswith("mIF") else classify_spatial_feature(f),
            })
        except Exception:
            continue
    out = pd.DataFrame(rows)
    if len(out) > 0:
        out["q_interaction"] = multipletests(out["p_interaction"].fillna(1).values, method="fdr_bh")[1]
        out = out.sort_values("p_interaction")
    return out


interaction_ORR = logistic_interaction_ORR(dat, candidate_features)
interaction_ORR.to_csv(TABLE_DIR / "PDL1_marker_interaction_ORR_all.csv", index=False, encoding="utf-8-sig")
interaction_sig = interaction_ORR[interaction_ORR["p_interaction"] < P_CUTOFF].copy() if len(interaction_ORR) > 0 else pd.DataFrame()
interaction_sig.to_csv(TABLE_DIR / "PDL1_marker_interaction_ORR_P005.csv", index=False, encoding="utf-8-sig")


# ============================================================
# 10. Survival curves within PD-L1 groups for meaningful explanatory features
# ============================================================
def km_within_pdl1_group(df, feature, pdl1_group, endpoint_key, cut_method="median"):
    time_col, status_col, label = ENDPOINTS[endpoint_key]
    sub = df[df["PDL1_group"] == pdl1_group][[feature, time_col, status_col, "centre"]].copy()
    sub[feature] = pd.to_numeric(sub[feature], errors="coerce")
    sub[time_col] = pd.to_numeric(sub[time_col], errors="coerce")
    sub[status_col] = pd.to_numeric(sub[status_col], errors="coerce")
    sub = sub.dropna()
    sub = sub[(sub[time_col] > 0) & (sub[status_col].isin([0, 1]))]

    if len(sub) < MIN_TOTAL_N or sub[status_col].sum() < MIN_TOTAL_EVENTS or sub[feature].nunique() < 3:
        return None

    if cut_method == "upper_vs_lower_tertile":
        q33, q67 = sub[feature].quantile([0.33, 0.67])
        sub = sub[(sub[feature] <= q33) | (sub[feature] >= q67)].copy()
        sub["feature_group"] = np.where(sub[feature] >= q67, "High", "Low")
        cut = q67
    else:
        cut = sub[feature].median()
        sub["feature_group"] = np.where(sub[feature] >= cut, "High", "Low")

    if (sub["feature_group"] == "High").sum() < MIN_GROUP_N or (sub["feature_group"] == "Low").sum() < MIN_GROUP_N:
        return None
    if sub.loc[sub["feature_group"] == "High", status_col].sum() < MIN_GROUP_EVENTS or sub.loc[sub["feature_group"] == "Low", status_col].sum() < MIN_GROUP_EVENTS:
        return None

    high = sub[sub["feature_group"] == "High"]
    low = sub[sub["feature_group"] == "Low"]
    lr = logrank_test(high[time_col], low[time_col], event_observed_A=high[status_col], event_observed_B=low[status_col])

    # Cox high vs low
    cox_df = sub[[time_col, status_col, "feature_group"]].copy()
    cox_df["High_vs_Low"] = (cox_df["feature_group"] == "High").astype(int)
    try:
        cph = CoxPHFitter()
        cph.fit(cox_df[[time_col, status_col, "High_vs_Low"]], duration_col=time_col, event_col=status_col, robust=True)
        s = cph.summary.loc["High_vs_Low"]
        hr = float(s["exp(coef)"])
        lo = float(s["exp(coef) lower 95%"])
        hi = float(s["exp(coef) upper 95%"])
        p_cox = float(s["p"])
    except Exception:
        hr = lo = hi = p_cox = np.nan

    return {
        "feature": feature,
        "PDL1_group": pdl1_group,
        "endpoint": endpoint_key,
        "cut_method": cut_method,
        "cut": float(cut) if np.isfinite(cut) else np.nan,
        "n": int(len(sub)),
        "events": int(sub[status_col].sum()),
        "logrank_p": float(lr.p_value),
        "HR_high_vs_low": hr,
        "HR_low": lo,
        "HR_high": hi,
        "cox_p": p_cox,
        "feature_type": "mIF" if feature.startswith("mIF__") or feature.startswith("mIF_") else ("spatial" if feature.startswith("cell__") or feature.startswith("Spatial_") else "composite"),
        "mechanism_class": classify_mif_feature(feature) if feature.startswith("mIF") else classify_spatial_feature(feature),
    }


# Choose explanatory candidates: significant group differences + interactions + composite scores
explanatory_candidates = set()
if len(comparison_sig) > 0:
    explanatory_candidates.update(comparison_sig["feature"].head(80).tolist())
if len(interaction_sig) > 0:
    explanatory_candidates.update(interaction_sig["feature"].head(50).tolist())
explanatory_candidates.update([
    "PDL1_high_failure_score",
    "PDL1_low_success_score",
    "mIF_Tcell_inflamed_score",
    "mIF_Checkpoint_score",
    "mIF_Myeloid_score",
    "mIF_Stromal_score",
    "mIF_Immune_engagement_score",
    "Spatial_Tumour_immune_contact_score",
    "Spatial_Immune_exclusion_score",
    "Spatial_Stromal_barrier_score",
])
explanatory_candidates = [f for f in explanatory_candidates if f in dat.columns]

km_rows = []
for f in explanatory_candidates:
    for group in ["PDL1-high", "PDL1-low"]:
        for ep in ENDPOINTS:
            for method in ["median", "upper_vs_lower_tertile"]:
                r = km_within_pdl1_group(dat, f, group, ep, method)
                if r is not None:
                    km_rows.append(r)

km_table = pd.DataFrame(km_rows)
if len(km_table) > 0:
    km_table["q_logrank"] = np.nan
    for ep in km_table["endpoint"].unique():
        idx = km_table["endpoint"] == ep
        km_table.loc[idx, "q_logrank"] = multipletests(km_table.loc[idx, "logrank_p"].fillna(1).values, method="fdr_bh")[1]
    km_table = km_table.sort_values("logrank_p")
else:
    km_table = pd.DataFrame()

km_table.to_csv(TABLE_DIR / "PDL1_group_within_survival_KM_all.csv", index=False, encoding="utf-8-sig")
km_sig = km_table[km_table["logrank_p"] < P_CUTOFF].copy() if len(km_table) else pd.DataFrame()
km_sig.to_csv(TABLE_DIR / "PDL1_group_within_survival_KM_P005.csv", index=False, encoding="utf-8-sig")


# ============================================================
# 11. Plotting functions
# ============================================================
def plot_feature_bar(results, title, filename, max_features=25, feature_type_filter=None):
    if results is None or len(results) == 0:
        return None
    tab = results.copy()
    if feature_type_filter is not None:
        tab = tab[tab["feature_type"] == feature_type_filter].copy()
    tab = tab[tab["p_mannwhitney"] < P_CUTOFF].copy()
    if len(tab) == 0:
        return None
    tab = tab.sort_values("p_mannwhitney").head(max_features).iloc[::-1]

    fig_h = max(4, 0.35 * len(tab) + 1.4)
    fig, ax = plt.subplots(figsize=(8.2, fig_h))
    y = np.arange(len(tab))
    ax.barh(y, tab["effect_cohen_d_pos_minus_neg"].values)
    ax.axvline(0, ls="--", color="gray", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([shorten_name(x, 75) for x in tab["feature"]], fontsize=8)
    ax.set_xlabel("Effect size, positive phenotype minus negative phenotype")
    ax.set_title(title, fontsize=11, weight="bold")
    ax.grid(axis="x", alpha=0.25)

    xlim = ax.get_xlim()
    for i, (_, row) in enumerate(tab.iterrows()):
        ax.text(xlim[1], i, f"P={row['p_mannwhitney']:.2g}", va="center", fontsize=7)

    png, svg = savefig_dual(fig, filename)
    raw_path = TABLE_DIR / f"{filename}_raw_data.csv"
    tab.to_csv(raw_path, index=False, encoding="utf-8-sig")
    return {"png": png, "svg": svg, "raw": str(raw_path)}


# group comparison plots
plot_records = []
if len(high_failure_compare_ORR):
    r = plot_feature_bar(high_failure_compare_ORR, "PD-L1-high failure: enriched mIF features", "PDL1_high_failure_mIF_features", feature_type_filter="mIF")
    if r: plot_records.append({"plot": "PDL1_high_failure_mIF_features", **r})
    r = plot_feature_bar(high_failure_compare_ORR, "PD-L1-high failure: enriched spatial/TME features", "PDL1_high_failure_spatial_features", feature_type_filter="spatial")
    if r: plot_records.append({"plot": "PDL1_high_failure_spatial_features", **r})

if len(low_success_compare_ORR):
    r = plot_feature_bar(low_success_compare_ORR, "PD-L1-low success: enriched mIF features", "PDL1_low_success_mIF_features", feature_type_filter="mIF")
    if r: plot_records.append({"plot": "PDL1_low_success_mIF_features", **r})
    r = plot_feature_bar(low_success_compare_ORR, "PD-L1-low success: enriched spatial/TME features", "PDL1_low_success_spatial_features", feature_type_filter="spatial")
    if r: plot_records.append({"plot": "PDL1_low_success_spatial_features", **r})


def plot_module_box(module_name, phenotype_col, title, filename):
    if module_name not in dat.columns or phenotype_col not in dat.columns:
        return None
    sub = dat[[module_name, phenotype_col, "PDL1_group"]].copy()
    sub[module_name] = pd.to_numeric(sub[module_name], errors="coerce")
    sub[phenotype_col] = pd.to_numeric(sub[phenotype_col], errors="coerce")
    sub = sub.dropna()
    sub = sub[sub[phenotype_col].isin([0, 1])]
    if len(sub) < MIN_TOTAL_N or sub[phenotype_col].sum() < MIN_GROUP_N or (sub[phenotype_col] == 0).sum() < MIN_GROUP_N:
        return None

    x1 = sub.loc[sub[phenotype_col] == 1, module_name]
    x0 = sub.loc[sub[phenotype_col] == 0, module_name]
    p = mannwhitneyu(x1, x0, alternative="two-sided").pvalue
    if p >= P_CUTOFF:
        return None

    fig, ax = plt.subplots(figsize=(4.3, 3.8))
    data = [x0, x1]
    ax.boxplot(data, labels=["Negative", "Positive"], showfliers=False)
    rng = np.random.default_rng(RANDOM_SEED)
    ax.scatter(rng.normal(1, 0.04, len(x0)), x0, s=12, alpha=0.45)
    ax.scatter(rng.normal(2, 0.04, len(x1)), x1, s=12, alpha=0.45)
    ax.set_ylabel(module_name)
    ax.set_title(title, fontsize=10, weight="bold")
    ax.text(0.05, 0.95, f"P={p:.3g}", transform=ax.transAxes, va="top",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8), fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    png, svg = savefig_dual(fig, filename)

    raw_path = TABLE_DIR / f"{filename}_raw_data.csv"
    sub.to_csv(raw_path, index=False, encoding="utf-8-sig")
    return {"plot": filename, "png": png, "svg": svg, "raw": str(raw_path), "p": p}


for module, phen, title, filename in [
    ("PDL1_high_failure_score", "PDL1_high_failure_ORR", "PD-L1-high failure score", "PDL1_high_failure_score_box"),
    ("PDL1_low_success_score", "PDL1_low_success_ORR", "PD-L1-low success score", "PDL1_low_success_score_box"),
    ("Spatial_Immune_exclusion_score", "PDL1_high_failure_ORR", "Immune exclusion in PD-L1-high failure", "PDL1_high_failure_immune_exclusion_box"),
    ("Spatial_Tumour_immune_contact_score", "PDL1_low_success_ORR", "Tumour–immune contact in PD-L1-low success", "PDL1_low_success_tumour_immune_contact_box"),
    ("mIF_Myeloid_score", "PDL1_high_failure_ORR", "Myeloid score in PD-L1-high failure", "PDL1_high_failure_myeloid_box"),
    ("mIF_Tcell_inflamed_score", "PDL1_low_success_ORR", "T-cell inflamed score in PD-L1-low success", "PDL1_low_success_tcell_box"),
]:
    rec = plot_module_box(module, phen, title, filename)
    if rec:
        plot_records.append(rec)


def plot_km_from_row(row):
    f = row["feature"]
    ep = row["endpoint"]
    group = row["PDL1_group"]
    time_col, status_col, label = ENDPOINTS[ep]
    sub = dat[dat["PDL1_group"] == group][[f, time_col, status_col, "centre"]].copy()
    sub[f] = pd.to_numeric(sub[f], errors="coerce")
    sub[time_col] = pd.to_numeric(sub[time_col], errors="coerce")
    sub[status_col] = pd.to_numeric(sub[status_col], errors="coerce")
    sub = sub.dropna()
    sub = sub[(sub[time_col] > 0) & (sub[status_col].isin([0, 1]))]
    if row["cut_method"] == "upper_vs_lower_tertile":
        q33, q67 = sub[f].quantile([0.33, 0.67])
        sub = sub[(sub[f] <= q33) | (sub[f] >= q67)].copy()
        sub["feature_group"] = np.where(sub[f] >= q67, "High", "Low")
        cut_label = "upper vs lower tertile"
    else:
        cut = sub[f].median()
        sub["feature_group"] = np.where(sub[f] >= cut, "High", "Low")
        cut_label = "median"

    fig, ax = plt.subplots(figsize=(4.7, 3.9))
    kmf = KaplanMeierFitter()
    for fg in ["High", "Low"]:
        g = sub[sub["feature_group"] == fg]
        kmf.fit(g[time_col], event_observed=g[status_col], label=fg)
        kmf.plot_survival_function(ax=ax, ci_show=True, lw=2)
    ax.set_title(f"{group}: {label}\n{shorten_name(f, 60)}", fontsize=10, weight="bold")
    ax.set_xlabel("Time (months)")
    ax.set_ylabel("Survival probability")
    ax.grid(alpha=0.25)
    ax.text(0.04, 0.06,
            f"{cut_label}\nN={int(row['n'])}, events={int(row['events'])}\nlog-rank P={row['logrank_p']:.3g}\nHR={row['HR_high_vs_low']:.2g}",
            transform=ax.transAxes, fontsize=7.5,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.78))
    ax.legend(frameon=False, fontsize=8)

    base = f"KM_{group}_{ep}_{row['cut_method']}_{shorten_name(f, 45)}"
    png, svg = savefig_dual(fig, base)
    raw_path = TABLE_DIR / f"{base}_raw_data.csv"
    raw_path = Path(re.sub(r'[\\/:*?"<>|]+', "_", str(raw_path)))
    # safer raw file name in TABLE_DIR
    raw_path = TABLE_DIR / (re.sub(r'[\\/:*?"<>|]+', "_", base) + "_plot_data.csv")
    sub[["centre", f, time_col, status_col, "feature_group"]].to_csv(raw_path, index=False, encoding="utf-8-sig")
    return {"plot": base, "png": png, "svg": svg, "raw": str(raw_path)}


km_plot_records = []
if len(km_sig) > 0:
    for _, row in km_sig.sort_values("logrank_p").head(30).iterrows():
        try:
            km_plot_records.append(plot_km_from_row(row))
        except Exception as e:
            print("Failed KM plot:", row.get("feature"), row.get("endpoint"), e)

plot_records.extend(km_plot_records)

# ============================================================
# 12. Heatmap summary: mechanisms for PD-L1-high failure and PD-L1-low success
# ============================================================
def plot_mechanism_heatmap():
    rows = []
    key_features = [
        "mIF_Tcell_inflamed_score", "mIF_Checkpoint_score", "mIF_Myeloid_score",
        "mIF_Stromal_score", "mIF_Immune_engagement_score",
        "Spatial_Tumour_immune_contact_score", "Spatial_Immune_exclusion_score",
        "Spatial_Stromal_barrier_score",
        "PDL1_high_failure_score", "PDL1_low_success_score"
    ]
    for f in key_features:
        if f not in dat.columns:
            continue
        vals = {"feature": f}
        for y_col, label in [
            ("PDL1_high_failure_ORR", "PDL1-high failure"),
            ("PDL1_low_success_ORR", "PDL1-low success"),
            ("PDL1_high_poor_OS", "PDL1-high poor OS"),
            ("PDL1_low_good_OS", "PDL1-low good OS"),
        ]:
            sub = dat[[f, y_col]].copy()
            sub[f] = pd.to_numeric(sub[f], errors="coerce")
            sub[y_col] = pd.to_numeric(sub[y_col], errors="coerce")
            sub = sub.dropna()
            sub = sub[sub[y_col].isin([0, 1])]
            if len(sub) >= MIN_TOTAL_N and sub[y_col].sum() >= MIN_GROUP_N and (sub[y_col] == 0).sum() >= MIN_GROUP_N:
                d = cohen_d(sub.loc[sub[y_col] == 1, f], sub.loc[sub[y_col] == 0, f])
                p = mannwhitneyu(sub.loc[sub[y_col] == 1, f], sub.loc[sub[y_col] == 0, f], alternative="two-sided").pvalue
                vals[label] = d if p < P_CUTOFF else 0
            else:
                vals[label] = np.nan
        rows.append(vals)
    hm = pd.DataFrame(rows)
    if len(hm) == 0:
        return None
    hm.to_csv(TABLE_DIR / "PDL1_mechanism_module_heatmap_values.csv", index=False, encoding="utf-8-sig")
    mat = hm.drop(columns=["feature"]).values.astype(float)
    if np.all(np.isnan(mat)):
        return None
    vmax = np.nanmax(np.abs(mat))
    if not np.isfinite(vmax) or vmax == 0:
        return None
    fig, ax = plt.subplots(figsize=(7.5, max(4, 0.35*len(hm)+1.5)))
    im = ax.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_yticks(np.arange(len(hm)))
    ax.set_yticklabels([shorten_name(x, 70) for x in hm["feature"]], fontsize=8)
    ax.set_xticks(np.arange(mat.shape[1]))
    ax.set_xticklabels(hm.columns[1:], rotation=30, ha="right", fontsize=8)
    ax.set_title("Significant module shifts explaining PD-L1-high failure and PD-L1-low success", fontsize=11, weight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.04)
    cbar.set_label("Cohen's d; non-significant set to 0")
    png, svg = savefig_dual(fig, "PDL1_high_low_mechanism_module_heatmap")
    return {"plot": "PDL1_high_low_mechanism_module_heatmap", "png": png, "svg": svg,
            "raw": str(TABLE_DIR / "PDL1_mechanism_module_heatmap_values.csv")}


rec = plot_mechanism_heatmap()
if rec:
    plot_records.append(rec)


# ============================================================
# 13. Save outputs
# ============================================================
plot_index = pd.DataFrame(plot_records)
plot_index.to_csv(TABLE_DIR / "generated_plot_index.csv", index=False, encoding="utf-8-sig")

excel_out = OUTPUT_DIR / "PDL1_high_low_mechanism_mIF_spatial_analysis_results.xlsx"
with pd.ExcelWriter(excel_out, engine="openpyxl") as writer:
    dat.to_excel(writer, sheet_name="analytic_dataset", index=False)
    pd.DataFrame({"PDL1_candidates": PDL1_CANDIDATES}).to_excel(writer, sheet_name="PDL1_columns", index=False)
    comparison_all.to_excel(writer, sheet_name="group_comparisons_all", index=False)
    comparison_sig.to_excel(writer, sheet_name="group_comparisons_P005", index=False)
    interaction_ORR.to_excel(writer, sheet_name="PDL1_interaction_ORR_all", index=False)
    interaction_sig.to_excel(writer, sheet_name="PDL1_interaction_ORR_P005", index=False)
    km_table.to_excel(writer, sheet_name="within_PDL1_KM_all", index=False)
    km_sig.to_excel(writer, sheet_name="within_PDL1_KM_P005", index=False)
    plot_index.to_excel(writer, sheet_name="generated_plots", index=False)
    pd.DataFrame({
        "module": [
            "mIF_Tcell_inflamed_score", "mIF_Checkpoint_score", "mIF_Myeloid_score",
            "mIF_Stromal_score", "mIF_Immune_engagement_score",
            "Spatial_Tumour_immune_contact_score", "Spatial_Immune_exclusion_score",
            "Spatial_Stromal_barrier_score"
        ],
        "used_features": [
            "; ".join(used_tcell), "; ".join(used_checkpoint), "; ".join(used_myeloid),
            "; ".join(used_stromal), "; ".join(used_engage),
            "; ".join(used_tic), "; ".join(used_excl), "; ".join(used_stromal_sp)
        ]
    }).to_excel(writer, sheet_name="module_feature_definitions", index=False)
    notes = pd.DataFrame({
        "item": [
            "analysis_goal",
            "PDL1_score_column",
            "PDL1_grouping",
            "matching_rule",
            "clinical_input_dir",
            "mIF_csv",
            "cell_json_dir",
            "output_dir",
            "main_significance_rule",
            "interpretation_note"
        ],
        "value": [
            "Explore why PD-L1-high may have poor immunotherapy outcome and why PD-L1-low may have good outcome using mIF and cell-spatial TME features.",
            PDL1_COL,
            pdl1_cut_label,
            "Pathology ID matched to slide_name first 8 alphanumeric characters, then first 7 characters.",
            str(SURVIVAL_INPUT_DIR),
            str(MIF_CSV_PATH),
            str(CELL_JSON_DIR),
            str(OUTPUT_DIR),
            "Main plots are generated only when P < 0.05.",
            "Associations are exploratory and require external validation; PFS_TTF is estimated unless independent progression date is available."
        ]
    })
    notes.to_excel(writer, sheet_name="analysis_notes", index=False)

print("\nDone.")
print("Output directory:", OUTPUT_DIR)
print("Figures:", FIG_DIR)
print("Tables:", TABLE_DIR)
print("Excel:", excel_out)
print("Generated plots:")
print(plot_index.to_string(index=False) if len(plot_index) else "No P<0.05 plots generated. Inspect tables.")
