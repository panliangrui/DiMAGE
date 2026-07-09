# -*- coding: utf-8 -*-
"""
heatmap_liver.py

修订版功能：
1. 读取 train / val CSV；
2. 加载训练好的多尺度模型；
3. 对每张 SVS 的 conch / gigapath patch 计算 contribution；
4. 将每个 patch 的 contribution 按 level-0 坐标和 patch_size 回贴到原始 SVS；
5. 不再生成任何 cell contribution 可视化图；
6. fusion heatmap 只由 conch + gigapath 构成，不包含 cell contribution；
7. 仍然保留 cell 分支参与模型前向推理，因为模型结构需要 cell branch；
8. 新增：保存高 / 中 / 低贡献 patch 到新文件夹；
9. patch 文件名包含：
   slide_id、scale、贡献等级、rank、x坐标、y坐标、归一化贡献度、原始贡献度。

默认 SVS 路径：
Z:\\liver_ai\\heatmap\\svs

默认 patch 保存路径：
Z:\\liver_ai\\heatmap\\high_mid_low_patches

输出：
- conch_patch_contribution_heatmap.png
- conch_patch_contribution_overlay.png
- gigapath_patch_contribution_heatmap.png
- gigapath_patch_contribution_overlay.png
- fusion_patch_contribution_no_cell_heatmap.png
- fusion_patch_contribution_no_cell_overlay.png
- conch / gigapath patch contribution CSV
- high / medium / low contribution patches
- heatmap_info.json

不再输出：
- cell_contribution_heatmap.png
- cell_contribution_overlay.png
- cell_contribution_raw.npy
- cell_contribution.csv
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple, List

import cv2
import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import openslide
from PIL import Image
from tqdm import tqdm


# ============================================================
# 1. 基础配置
# ============================================================

CELL_META_KEYS = [
    "cell_type",
    "cell_type_prob",
    "cell_status",
    "cell_patch_coordinates",
    "cell_bbox",
    "cell_edge_position",
    "cell_area",
]


# ============================================================
# 2. H5 读取函数
# ============================================================

def _decode_if_needed(x):
    if isinstance(x, bytes):
        return x.decode("utf-8", errors="ignore")
    return x


def _stable_hash_to_float(s: str) -> float:
    v = 0
    for ch in s:
        v = (v * 131 + ord(ch)) % 1000003
    return float(v) / 1000003.0


def array_to_float32(arr, rows: Optional[int] = None, width: Optional[int] = None) -> np.ndarray:
    if arr is None:
        if rows is None or width is None:
            return np.empty((0, 0), dtype=np.float32)
        return np.zeros((rows, width), dtype=np.float32)

    arr = np.asarray(arr)

    if arr.size == 0:
        if rows is not None and width is not None:
            return np.zeros((rows, width), dtype=np.float32)
        return np.empty((0, 0), dtype=np.float32)

    if arr.dtype.kind in ("S", "U", "O"):
        flat = [_stable_hash_to_float(str(_decode_if_needed(v))) for v in arr.reshape(-1)]
        arr = np.asarray(flat, dtype=np.float32).reshape(arr.shape)
    else:
        arr = arr.astype(np.float32, copy=False)

    if arr.ndim == 1:
        arr = arr[:, None]
    elif arr.ndim > 2:
        arr = arr.reshape(arr.shape[0], -1)

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)

    if rows is not None and arr.shape[0] != rows:
        w = width if width is not None else (arr.shape[1] if arr.ndim == 2 else 1)
        return np.zeros((rows, w), dtype=np.float32)

    if width is not None:
        if arr.shape[1] < width:
            arr = np.concatenate(
                [arr, np.zeros((arr.shape[0], width - arr.shape[1]), dtype=np.float32)],
                axis=1,
            )
        elif arr.shape[1] > width:
            arr = arr[:, :width]

    return arr


def read_array(hf: h5py.File, key: str, default=None):
    if key not in hf:
        return default
    return hf[key][:]


def read_edge(hf: h5py.File, key: str) -> np.ndarray:
    arr = read_array(hf, key, default=None)

    if arr is None or np.asarray(arr).size == 0:
        return np.empty((2, 0), dtype=np.int64)

    arr = np.asarray(arr)

    if arr.ndim != 2:
        arr = arr.reshape(2, -1) if arr.size % 2 == 0 else np.empty((2, 0), dtype=np.int64)

    if arr.shape[0] == 2:
        edge = arr
    elif arr.shape[1] == 2:
        edge = arr.T
    else:
        edge = np.empty((2, 0), dtype=np.int64)

    return edge.astype(np.int64, copy=False)


def infer_cell_meta_schema(first_h5_path: str) -> Dict[str, int]:
    schema = {k: 0 for k in CELL_META_KEYS}

    if not os.path.exists(first_h5_path):
        return {
            "cell_type": 1,
            "cell_type_prob": 1,
            "cell_status": 1,
            "cell_patch_coordinates": 2,
            "cell_bbox": 4,
            "cell_edge_position": 1,
            "cell_area": 1,
        }

    with h5py.File(first_h5_path, "r") as hf:
        n = int(hf["x_cell"].shape[0]) if "x_cell" in hf else 0

        for key in CELL_META_KEYS:
            if key not in hf:
                continue

            arr = np.asarray(hf[key])

            if arr.size == 0 or arr.ndim == 0:
                continue

            if arr.shape[0] != n:
                continue

            if arr.ndim == 1:
                schema[key] = 1
            else:
                schema[key] = int(np.prod(arr.shape[1:]))

    return schema


def read_node_meta(hf: h5py.File, n: int, meta_schema: Dict[str, int]) -> np.ndarray:
    metas = []

    for key in CELL_META_KEYS:
        width = int(meta_schema.get(key, 0))

        if width <= 0:
            continue

        metas.append(
            array_to_float32(
                read_array(hf, key, default=None),
                rows=n,
                width=width,
            )
        )

    if not metas:
        return np.empty((n, 0), dtype=np.float32)

    return np.concatenate(metas, axis=1).astype(np.float32, copy=False)


def read_h5_sample(h5_path: str, meta_schema: Dict[str, int]) -> Dict[str, torch.Tensor]:
    with h5py.File(h5_path, "r") as hf:
        x_conch = array_to_float32(hf["x_conch"][:])
        x_gigapath = array_to_float32(hf["x_gigapath"][:])
        x_cell = array_to_float32(hf["x_cell"][:])

        edge_index_conch = read_edge(hf, "edge_index_conch")
        edge_index_gigapath = read_edge(hf, "edge_index_gigapath")
        edge_index_cell = read_edge(hf, "edge_index_cell")

        coords_conch = array_to_float32(
            read_array(hf, "coords_conch", default=None),
            rows=x_conch.shape[0],
            width=2,
        )
        coords_gigapath = array_to_float32(
            read_array(hf, "coords_gigapath", default=None),
            rows=x_gigapath.shape[0],
            width=2,
        )
        cell_coords_xy = array_to_float32(
            read_array(hf, "cell_coords_xy", default=None),
            rows=x_cell.shape[0],
            width=2,
        )

        cell_meta = read_node_meta(hf, x_cell.shape[0], meta_schema)

    return {
        "x_conch": torch.as_tensor(x_conch, dtype=torch.float32),
        "x_gigapath": torch.as_tensor(x_gigapath, dtype=torch.float32),
        "x_cell": torch.as_tensor(x_cell, dtype=torch.float32),

        "edge_index_conch": torch.as_tensor(edge_index_conch, dtype=torch.long),
        "edge_index_gigapath": torch.as_tensor(edge_index_gigapath, dtype=torch.long),
        "edge_index_cell": torch.as_tensor(edge_index_cell, dtype=torch.long),

        "coords_conch": torch.as_tensor(coords_conch, dtype=torch.float32),
        "coords_gigapath": torch.as_tensor(coords_gigapath, dtype=torch.float32),
        "cell_coords_xy": torch.as_tensor(cell_coords_xy, dtype=torch.float32),
        "cell_meta": torch.as_tensor(cell_meta, dtype=torch.float32),
    }


def move_sample_to_device(sample: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {
        k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
        for k, v in sample.items()
    }


# ============================================================
# 3. 路径解析
# ============================================================

def resolve_h5_path(row: pd.Series, h5_root: str) -> str:
    raw_path = str(row.iloc[0])

    candidates = []

    if os.path.isabs(raw_path):
        candidates.append(raw_path)

    candidates.extend([
        os.path.join(h5_root, raw_path),
        os.path.join(h5_root, os.path.basename(raw_path)),
        raw_path,
    ])

    extra = []
    for p in candidates:
        root, ext = os.path.splitext(p)
        if ext.lower() not in [".h5", ".hdf5"]:
            extra.append(root + ".h5")
            extra.append(root + ".hdf5")
    candidates.extend(extra)

    seen = set()
    for p in candidates:
        if p in seen:
            continue
        seen.add(p)

        if os.path.exists(p):
            return p

    return candidates[0]


def glob_svs_files(svs_root: str) -> List[str]:
    exts = ["*.svs", "*.SVS", "*.tif", "*.tiff", "*.ndpi"]
    files = []
    for ext in exts:
        files.extend(str(p) for p in Path(svs_root).glob(ext))
    return files


def resolve_svs_path(h5_path: str, svs_root: str) -> Optional[str]:
    stem = Path(h5_path).stem

    candidates = [
        os.path.join(svs_root, stem + ".svs"),
        os.path.join(svs_root, stem + ".SVS"),
        os.path.join(svs_root, stem + ".tif"),
        os.path.join(svs_root, stem + ".tiff"),
        os.path.join(svs_root, stem + ".ndpi"),
    ]

    for p in candidates:
        if os.path.exists(p):
            return p

    for svs_file in glob_svs_files(svs_root):
        if Path(svs_file).stem == stem:
            return svs_file

    return None


# ============================================================
# 4. 模型加载
# ============================================================

def load_model_module(model_file: str):
    model_file = str(model_file)

    if os.path.exists(model_file):
        spec = importlib.util.spec_from_file_location("our_fixed_for_heatmap", model_file)
        module = importlib.util.module_from_spec(spec)
        sys.modules["our_fixed_for_heatmap"] = module
        spec.loader.exec_module(module)
        return module

    import Models.our_fixed as module
    return module


def build_model(args, model_module, device: torch.device):
    model = model_module.ImprovedMultiScaleFusionModel(
        dim_10x=args.dim_conch,
        dim_20x=args.dim_gigapath,
        dim_cell=args.dim_cell,
        hidden_dim=args.hidden_dim,
        num_classes=args.num_classes,
        dropout=args.dropout,
        max_patch_tokens=args.max_patch_tokens,
        max_cell_nodes=args.max_cell_nodes,
        max_global_tokens=args.max_global_tokens,
        num_heads=args.nhead,
        patch_layers=args.patch_layers,
        cell_layers=args.cell_layers,
        keep_top_ratio=args.keep_top_ratio,
        transformer_layers=args.transformer_layers,
        fusion_layers=args.fusion_layers,
        pool_heads=args.pool_heads,
        drop_path=args.drop_path,
    ).to(device)

    return model


def initialize_lazy_model(model, sample: Dict[str, torch.Tensor], device: torch.device):
    model.eval()
    sample = move_sample_to_device(sample, device)

    with torch.no_grad():
        _ = model(
            sample["x_conch"].float(),
            sample["x_gigapath"].float(),
            sample["x_cell"].float(),
            sample["edge_index_cell"],
            sample["edge_index_conch"],
            sample["edge_index_gigapath"],
            sample["coords_conch"].float(),
            sample["coords_gigapath"].float(),
            sample["cell_coords_xy"].float(),
            sample["cell_meta"].float(),
        )


def clean_state_dict(state):
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    if isinstance(state, dict) and "model" in state:
        state = state["model"]

    new_state = {}

    for k, v in state.items():
        if k.startswith("module."):
            k = k[len("module."):]
        new_state[k] = v

    return new_state


def load_checkpoint(model, ckpt_path: str, device: torch.device, strict: bool = False):
    print(f"加载模型权重：{ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device)
    state = clean_state_dict(ckpt)

    missing, unexpected = model.load_state_dict(state, strict=strict)

    if missing:
        print("Missing keys:")
        for k in missing[:30]:
            print("  ", k)
        if len(missing) > 30:
            print(f"  ... 共 {len(missing)} 个")

    if unexpected:
        print("Unexpected keys:")
        for k in unexpected[:30]:
            print("  ", k)
        if len(unexpected) > 30:
            print(f"  ... 共 {len(unexpected)} 个")

    model.eval()


def find_fold_checkpoint(ckpt_dir: str, fold: int) -> Optional[str]:
    ckpt_dir = Path(ckpt_dir)

    patterns = [
        f"*_{fold}.pth",
        f"*fold{fold}*.pth",
        f"*_{fold}_best.pth",
        f"*best*{fold}*.pth",
    ]

    candidates = []
    for pat in patterns:
        candidates.extend(list(ckpt_dir.rglob(pat)))

    candidates = [p for p in candidates if p.is_file()]

    if not candidates:
        return None

    candidates = sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)
    return str(candidates[0])


# ============================================================
# 5. 前向推理
# ============================================================

@torch.no_grad()
def forward_with_multiscale_attention(model, sample: Dict[str, torch.Tensor], device: torch.device):
    """
    注意：
    cell branch 仍然参与模型前向推理，因为 fusion 需要 z_cell。
    但本版本不使用 attn_cell / idx_cell / cell_coords_xy 生成任何热力图或 patch 图。
    """
    sample = move_sample_to_device(sample, device)

    x_conch = sample["x_conch"].float()
    x_gigapath = sample["x_gigapath"].float()
    x_cell = sample["x_cell"].float()

    coords_conch = sample["coords_conch"].float()
    coords_gigapath = sample["coords_gigapath"].float()
    cell_coords_xy = sample["cell_coords_xy"].float()
    cell_meta = sample["cell_meta"].float()

    edge_index_conch = sample["edge_index_conch"]
    edge_index_gigapath = sample["edge_index_gigapath"]
    edge_index_cell = sample["edge_index_cell"]

    z_conch, attn_conch, idx_conch = model.conch_branch(
        x_conch,
        edge_index_conch,
        coords_conch,
        None,
    )

    z_gigapath, attn_gigapath, idx_gigapath = model.gigapath_branch(
        x_gigapath,
        edge_index_gigapath,
        coords_gigapath,
        None,
    )

    z_cell, attn_cell, idx_cell = model.cell_branch(
        x_cell,
        edge_index_cell,
        cell_coords_xy,
        cell_meta,
    )

    fused, view_weight, expert_weight = model.fusion(z_conch, z_gigapath, z_cell)

    logits_main = model.classifier(fused)
    logits_conch = model.aux_conch(z_conch)
    logits_gigapath = model.aux_gigapath(z_gigapath)
    logits_cell = model.aux_cell(z_cell)

    if logits_main.shape[-1] > 1:
        prob_main = F.softmax(logits_main.float(), dim=-1)
        prob_conch = F.softmax(logits_conch.float(), dim=-1)
        prob_gigapath = F.softmax(logits_gigapath.float(), dim=-1)
        prob_cell = F.softmax(logits_cell.float(), dim=-1)
    else:
        prob_main = torch.sigmoid(logits_main.float())
        prob_conch = torch.sigmoid(logits_conch.float())
        prob_gigapath = torch.sigmoid(logits_gigapath.float())
        prob_cell = torch.sigmoid(logits_cell.float())

    def attn_to_numpy(attn):
        return attn.detach().float().cpu().reshape(-1).numpy()

    return {
        "prob_main": prob_main.detach().cpu().numpy().reshape(-1),
        "prob_conch": prob_conch.detach().cpu().numpy().reshape(-1),
        "prob_gigapath": prob_gigapath.detach().cpu().numpy().reshape(-1),
        "prob_cell": prob_cell.detach().cpu().numpy().reshape(-1),

        "view_weight": view_weight.detach().cpu().numpy().reshape(-1),
        "expert_weight": expert_weight.detach().cpu().numpy().reshape(-1),

        "attn_conch": attn_to_numpy(attn_conch),
        "attn_gigapath": attn_to_numpy(attn_gigapath),

        "idx_conch": idx_conch.detach().cpu().numpy().astype(np.int64),
        "idx_gigapath": idx_gigapath.detach().cpu().numpy().astype(np.int64),

        "coords_conch": coords_conch.detach().cpu().numpy(),
        "coords_gigapath": coords_gigapath.detach().cpu().numpy(),
    }


# ============================================================
# 6. Patch contribution 计算
# ============================================================

def get_class_prob(prob: np.ndarray, target_class: int) -> float:
    prob = np.asarray(prob, dtype=np.float32).reshape(-1)

    if prob.size == 0:
        return 1.0

    if prob.size == 1:
        return float(prob[0])

    target_class = int(target_class)

    if 0 <= target_class < prob.size:
        return float(prob[target_class])

    return float(prob[-1])


def normalize_scores_for_visualization(scores: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)

    if scores.size == 0:
        return scores

    scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)

    lo = np.percentile(scores, 1)
    hi = np.percentile(scores, 99)

    if hi <= lo + eps:
        lo = float(scores.min())
        hi = float(scores.max())

    if hi <= lo + eps:
        return np.zeros_like(scores, dtype=np.float32)

    out = (scores - lo) / (hi - lo)
    out = np.clip(out, 0.0, 1.0)

    return out.astype(np.float32)


def normalize_heatmap_for_visualization(heat: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    heat = np.asarray(heat, dtype=np.float32)
    flat = heat.reshape(-1)
    norm = normalize_scores_for_visualization(flat, eps=eps).reshape(heat.shape)
    return np.clip(norm, 0.0, 1.0).astype(np.float32)


def select_coords_by_idx(coords: np.ndarray, idx: np.ndarray, attn: np.ndarray):
    coords = np.asarray(coords, dtype=np.float32)
    idx = np.asarray(idx, dtype=np.int64).reshape(-1)
    attn = np.asarray(attn, dtype=np.float32).reshape(-1)

    n = min(idx.size, attn.size)
    idx = idx[:n]
    attn = attn[:n]

    valid = (idx >= 0) & (idx < coords.shape[0])
    idx = idx[valid]
    attn = attn[valid]

    return coords[idx, :2], attn, idx


def compute_scale_patch_contribution(
    outputs: Dict[str, np.ndarray],
    scale_name: str,
    coords_key: str,
    idx_key: str,
    attn_key: str,
    prob_key: str,
    view_index: int,
    target_class: int,
    coord_scale: float = 1.0,
):
    coords, attn, idx = select_coords_by_idx(
        outputs[coords_key],
        outputs[idx_key],
        outputs[attn_key],
    )

    coords = coords.astype(np.float32) * float(coord_scale)
    attn = np.asarray(attn, dtype=np.float32).reshape(-1)

    prob_scale = get_class_prob(outputs[prob_key], target_class)

    view_weight = outputs.get("view_weight", np.asarray([], dtype=np.float32))
    view_weight = np.asarray(view_weight, dtype=np.float32).reshape(-1)

    if view_weight.size > view_index:
        w_view = float(view_weight[view_index])
    else:
        w_view = 1.0 / 3.0

    contribution_raw = attn * float(prob_scale) * float(w_view)
    contribution_vis = normalize_scores_for_visualization(contribution_raw)

    return {
        "scale": scale_name,
        "coords": coords,
        "idx": idx,
        "attention": attn,
        "prob_scale": float(prob_scale),
        "view_weight": float(w_view),
        "contribution_raw": contribution_raw.astype(np.float32),
        "contribution_vis": contribution_vis.astype(np.float32),
    }


# ============================================================
# 7. Patch-based heatmap
# ============================================================

def get_overview_size(slide_w: int, slide_h: int, max_side: int) -> Tuple[int, int]:
    if max_side is None or max_side <= 0:
        return slide_w, slide_h

    scale = min(1.0, max_side / float(max(slide_w, slide_h)))

    out_w = int(round(slide_w * scale))
    out_h = int(round(slide_h * scale))

    return max(1, out_w), max(1, out_h)


def filter_valid_patch_coords(
    coords: np.ndarray,
    scores: np.ndarray,
    slide_w: int,
    slide_h: int,
    patch_size_level0: int,
    coords_are_centers: bool = False,
):
    coords = np.asarray(coords, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)

    if coords.ndim != 2 or coords.shape[1] < 2:
        return np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.float32)

    n = min(coords.shape[0], scores.shape[0])
    coords = coords[:n, :2]
    scores = scores[:n]

    if coords_are_centers:
        tl = coords - patch_size_level0 / 2.0
    else:
        tl = coords.copy()

    br = tl + float(patch_size_level0)

    mask = np.isfinite(tl).all(axis=1)
    mask &= np.isfinite(scores)
    mask &= br[:, 0] > 0
    mask &= br[:, 1] > 0
    mask &= tl[:, 0] < slide_w
    mask &= tl[:, 1] < slide_h

    return coords[mask], scores[mask]


def rasterize_patch_contribution_heatmap(
    coords_level0: np.ndarray,
    scores: np.ndarray,
    slide_w: int,
    slide_h: int,
    out_w: int,
    out_h: int,
    patch_size_level0: int,
    coords_are_centers: bool = False,
    aggregate: str = "mean",
) -> np.ndarray:
    coords_level0 = np.asarray(coords_level0, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)

    heat = np.zeros((out_h, out_w), dtype=np.float32)
    count = np.zeros((out_h, out_w), dtype=np.float32)

    if coords_level0.size == 0 or scores.size == 0:
        return heat

    coords_level0, scores = filter_valid_patch_coords(
        coords=coords_level0,
        scores=scores,
        slide_w=slide_w,
        slide_h=slide_h,
        patch_size_level0=patch_size_level0,
        coords_are_centers=coords_are_centers,
    )

    if coords_level0.size == 0:
        return heat

    sx = out_w / float(slide_w)
    sy = out_h / float(slide_h)

    if coords_are_centers:
        tl = coords_level0 - patch_size_level0 / 2.0
    else:
        tl = coords_level0.copy()

    br = tl + float(patch_size_level0)

    x0 = np.floor(tl[:, 0] * sx).astype(np.int64)
    y0 = np.floor(tl[:, 1] * sy).astype(np.int64)
    x1 = np.ceil(br[:, 0] * sx).astype(np.int64)
    y1 = np.ceil(br[:, 1] * sy).astype(np.int64)

    for i in range(scores.shape[0]):
        xs = max(0, int(x0[i]))
        ys = max(0, int(y0[i]))
        xe = min(out_w, int(x1[i]))
        ye = min(out_h, int(y1[i]))

        if xs >= xe or ys >= ye:
            continue

        val = float(scores[i])

        if aggregate == "max":
            heat[ys:ye, xs:xe] = np.maximum(heat[ys:ye, xs:xe], val)
        else:
            heat[ys:ye, xs:xe] += val
            count[ys:ye, xs:xe] += 1.0

    if aggregate == "mean":
        heat = heat / np.maximum(count, 1e-6)
        heat[count <= 0] = 0.0

    heat = np.nan_to_num(heat, nan=0.0, posinf=0.0, neginf=0.0)

    return np.clip(heat, 0.0, 1.0).astype(np.float32)


def smooth_heatmap(heat: np.ndarray, sigma: float = 0.0) -> np.ndarray:
    if sigma is None or sigma <= 0:
        return heat.astype(np.float32)

    return cv2.GaussianBlur(
        heat.astype(np.float32),
        ksize=(0, 0),
        sigmaX=float(sigma),
        sigmaY=float(sigma),
    )


def colorize_heatmap(heat: np.ndarray, colormap=cv2.COLORMAP_JET) -> np.ndarray:
    heat = np.asarray(heat, dtype=np.float32)
    heat_u8 = np.clip(heat * 255.0, 0, 255).astype(np.uint8)

    color_bgr = cv2.applyColorMap(heat_u8, colormap)
    color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)

    return color_rgb


def overlay_heatmap_on_slide(
    slide: openslide.OpenSlide,
    heat: np.ndarray,
    alpha: float = 0.45,
    blank_canvas: bool = False,
) -> Image.Image:
    out_h, out_w = heat.shape[:2]

    if blank_canvas:
        bg_np = np.ones((out_h, out_w, 3), dtype=np.float32) * 255.0
    else:
        bg = slide.get_thumbnail((out_w, out_h)).convert("RGB")
        bg_np = np.asarray(bg, dtype=np.float32)

        if bg_np.shape[0] != out_h or bg_np.shape[1] != out_w:
            bg_np = cv2.resize(bg_np, (out_w, out_h), interpolation=cv2.INTER_AREA)

    color = colorize_heatmap(heat).astype(np.float32)

    mask = (heat > 0).astype(np.float32)[..., None]
    out = bg_np * (1.0 - alpha * mask) + color * (alpha * mask)
    out = np.clip(out, 0, 255).astype(np.uint8)

    return Image.fromarray(out)


def save_heatmap_outputs(
    slide: openslide.OpenSlide,
    heat: np.ndarray,
    out_prefix: Path,
    overlay_alpha: float = 0.45,
    blank_canvas: bool = False,
):
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    np.save(str(out_prefix) + "_raw.npy", heat.astype(np.float32))

    heat_color = colorize_heatmap(heat)
    Image.fromarray(heat_color).save(str(out_prefix) + "_heatmap.png")

    overlay = overlay_heatmap_on_slide(
        slide=slide,
        heat=heat,
        alpha=overlay_alpha,
        blank_canvas=blank_canvas,
    )
    overlay.save(str(out_prefix) + "_overlay.png")


def save_patch_contribution_csv(scale_data: Dict, out_csv: Path):
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    coords = scale_data["coords"]
    df = pd.DataFrame({
        "idx": scale_data["idx"].astype(np.int64),
        "x_level0": coords[:, 0].astype(np.float32),
        "y_level0": coords[:, 1].astype(np.float32),
        "attention": scale_data["attention"].astype(np.float32),
        "prob_scale": float(scale_data["prob_scale"]),
        "view_weight": float(scale_data["view_weight"]),
        "contribution_raw": scale_data["contribution_raw"].astype(np.float32),
        "contribution_vis": scale_data["contribution_vis"].astype(np.float32),
    })

    df.to_csv(out_csv, index=False, encoding="utf-8-sig")


# ============================================================
# 8. 新增：保存高 / 中 / 低贡献 patch
# ============================================================

def safe_score_text(value: float, ndigits: int = 6) -> str:
    """
    将贡献度转换成适合文件名的字符串。
    例如：
    0.923456 -> 0p923456
    -0.000123 -> m0p000123
    """
    try:
        v = float(value)
    except Exception:
        v = 0.0

    s = f"{v:.{ndigits}f}"
    s = s.replace("-", "m")
    s = s.replace(".", "p")
    return s


def get_patch_top_left(
    x: float,
    y: float,
    patch_size_level0: int,
    coords_are_centers: bool,
) -> Tuple[int, int]:
    if coords_are_centers:
        x0 = int(round(float(x) - patch_size_level0 / 2.0))
        y0 = int(round(float(y) - patch_size_level0 / 2.0))
    else:
        x0 = int(round(float(x)))
        y0 = int(round(float(y)))

    return x0, y0


def clip_patch_region(
    slide_w: int,
    slide_h: int,
    x0: int,
    y0: int,
    patch_size_level0: int,
) -> Tuple[int, int, int, int]:
    x0 = int(x0)
    y0 = int(y0)
    patch_size_level0 = int(patch_size_level0)

    x0 = max(0, min(x0, slide_w - 1))
    y0 = max(0, min(y0, slide_h - 1))

    w = min(patch_size_level0, slide_w - x0)
    h = min(patch_size_level0, slide_h - y0)

    w = int(max(1, w))
    h = int(max(1, h))

    return x0, y0, w, h


def choose_high_medium_low_indices(
    scores: np.ndarray,
    num_each: int,
) -> Dict[str, np.ndarray]:
    """
    根据 contribution_vis 选择高 / 中 / 低贡献 patch。

    high:
        贡献度最高的 num_each 个。

    low:
        贡献度最低的 num_each 个。

    medium:
        最接近中位数贡献度的 num_each 个。
    """
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)

    if scores.size == 0:
        return {
            "high": np.asarray([], dtype=np.int64),
            "medium": np.asarray([], dtype=np.int64),
            "low": np.asarray([], dtype=np.int64),
        }

    valid = np.where(np.isfinite(scores))[0]

    if valid.size == 0:
        return {
            "high": np.asarray([], dtype=np.int64),
            "medium": np.asarray([], dtype=np.int64),
            "low": np.asarray([], dtype=np.int64),
        }

    valid_scores = scores[valid]
    num_each = int(max(1, min(num_each, valid.size)))

    order_asc_local = np.argsort(valid_scores)
    order_desc_local = order_asc_local[::-1]

    low_idx = valid[order_asc_local[:num_each]]
    high_idx = valid[order_desc_local[:num_each]]

    median_score = float(np.median(valid_scores))
    medium_order_local = np.argsort(np.abs(valid_scores - median_score))
    medium_idx = valid[medium_order_local[:num_each]]

    return {
        "high": high_idx.astype(np.int64),
        "medium": medium_idx.astype(np.int64),
        "low": low_idx.astype(np.int64),
    }


def save_selected_patch_images(
    slide: openslide.OpenSlide,
    scale_data: Dict,
    slide_id: str,
    split_name: str,
    fold: int,
    scale_name: str,
    patch_size_level0: int,
    coords_are_centers: bool,
    args,
) -> List[Dict]:
    """
    保存某一尺度下 high / medium / low contribution patches。

    保存目录结构：
    patch_export_root/
        fold_0/
            train/
                slide_id/
                    conch/
                        high/
                        medium/
                        low/
                    gigapath/
                        high/
                        medium/
                        low/
    """
    records = []

    if not args.export_patches:
        return records

    coords = np.asarray(scale_data["coords"], dtype=np.float32)
    contribution_vis = np.asarray(scale_data["contribution_vis"], dtype=np.float32).reshape(-1)
    contribution_raw = np.asarray(scale_data["contribution_raw"], dtype=np.float32).reshape(-1)
    attention = np.asarray(scale_data["attention"], dtype=np.float32).reshape(-1)
    idx_arr = np.asarray(scale_data["idx"], dtype=np.int64).reshape(-1)

    n = min(coords.shape[0], contribution_vis.shape[0], contribution_raw.shape[0], attention.shape[0], idx_arr.shape[0])

    if n <= 0:
        return records

    coords = coords[:n, :2]
    contribution_vis = contribution_vis[:n]
    contribution_raw = contribution_raw[:n]
    attention = attention[:n]
    idx_arr = idx_arr[:n]

    slide_w, slide_h = slide.dimensions

    selected = choose_high_medium_low_indices(
        scores=contribution_vis,
        num_each=args.num_patches_per_group,
    )

    patch_root = Path(args.patch_export_root)

    for group_name, selected_indices in selected.items():
        out_dir = (
            patch_root
            / f"fold_{fold}"
            / split_name
            / slide_id
            / scale_name
            / group_name
        )
        out_dir.mkdir(parents=True, exist_ok=True)

        # high 按贡献度从高到低保存；
        # low 按贡献度从低到高保存；
        # medium 按接近中位数的顺序保存。
        if group_name == "high":
            selected_indices = selected_indices[np.argsort(contribution_vis[selected_indices])[::-1]]
        elif group_name == "low":
            selected_indices = selected_indices[np.argsort(contribution_vis[selected_indices])]

        for rank, local_i in enumerate(selected_indices, start=1):
            x = float(coords[local_i, 0])
            y = float(coords[local_i, 1])

            x0, y0 = get_patch_top_left(
                x=x,
                y=y,
                patch_size_level0=patch_size_level0,
                coords_are_centers=coords_are_centers,
            )

            x0, y0, w, h = clip_patch_region(
                slide_w=slide_w,
                slide_h=slide_h,
                x0=x0,
                y0=y0,
                patch_size_level0=patch_size_level0,
            )

            score_vis = float(contribution_vis[local_i])
            score_raw = float(contribution_raw[local_i])
            attn_value = float(attention[local_i])
            original_idx = int(idx_arr[local_i])

            score_text = safe_score_text(score_vis, ndigits=6)
            raw_text = safe_score_text(score_raw, ndigits=8)

            filename = (
                f"{slide_id}"
                f"_{scale_name}"
                f"_{group_name}"
                f"_rank{rank:03d}"
                f"_x{x0}"
                f"_y{y0}"
                f"_score{score_text}"
                f"_raw{raw_text}"
                f".{args.patch_image_ext}"
            )

            out_path = out_dir / filename

            try:
                patch_img = slide.read_region(
                    location=(int(x0), int(y0)),
                    level=0,
                    size=(int(w), int(h)),
                ).convert("RGB")

                patch_img.save(out_path)

                records.append({
                    "slide_id": slide_id,
                    "fold": int(fold),
                    "split": split_name,
                    "scale": scale_name,
                    "group": group_name,
                    "rank": int(rank),
                    "idx": int(original_idx),
                    "x_level0": int(x0),
                    "y_level0": int(y0),
                    "width": int(w),
                    "height": int(h),
                    "patch_size_level0": int(patch_size_level0),
                    "coords_are_centers": bool(coords_are_centers),
                    "attention": attn_value,
                    "contribution_vis": score_vis,
                    "contribution_raw": score_raw,
                    "saved_path": str(out_path),
                })

            except Exception as e:
                print(f"[WARNING] 保存 patch 失败: {out_path}")
                print(f"          原因: {repr(e)}")

    return records


def save_patch_export_summary(records: List[Dict], out_csv: Path):
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    if len(records) == 0:
        pd.DataFrame().to_csv(out_csv, index=False, encoding="utf-8-sig")
        return

    df = pd.DataFrame(records)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")


# ============================================================
# 9. 单张 WSI 生成 heatmap + 保存 high/mid/low patches
# ============================================================

def generate_one_wsi_heatmaps(
    model,
    h5_path: str,
    svs_path: str,
    meta_schema: Dict[str, int],
    out_dir: Path,
    split_name: str,
    fold: int,
    label_value,
    args,
    device: torch.device,
):
    slide_id = Path(svs_path).stem

    sample = read_h5_sample(h5_path, meta_schema)
    outputs = forward_with_multiscale_attention(model, sample, device)

    slide = openslide.OpenSlide(svs_path)
    slide_w, slide_h = slide.dimensions

    out_w, out_h = get_overview_size(
        slide_w=slide_w,
        slide_h=slide_h,
        max_side=args.heatmap_max_side,
    )

    base_out = out_dir / f"fold_{fold}" / split_name / slide_id
    base_out.mkdir(parents=True, exist_ok=True)

    print(f"[{split_name}] {slide_id}")
    print(f"  SVS path: {svs_path}")
    print(f"  SVS size: {slide_w} x {slide_h}")
    print(f"  heatmap size: {out_w} x {out_h}")
    print("  cell contribution visualization: disabled")

    patch_export_records = []

    # -----------------------------
    # 1. CONCH patch contribution
    # -----------------------------
    conch_data = compute_scale_patch_contribution(
        outputs=outputs,
        scale_name="conch",
        coords_key="coords_conch",
        idx_key="idx_conch",
        attn_key="attn_conch",
        prob_key="prob_conch",
        view_index=0,
        target_class=args.target_class,
        coord_scale=args.coord_scale,
    )

    save_patch_contribution_csv(
        conch_data,
        base_out / f"{slide_id}_conch_patch_contribution.csv",
    )

    heat_conch = rasterize_patch_contribution_heatmap(
        coords_level0=conch_data["coords"],
        scores=conch_data["contribution_vis"],
        slide_w=slide_w,
        slide_h=slide_h,
        out_w=out_w,
        out_h=out_h,
        patch_size_level0=args.conch_patch_size,
        coords_are_centers=args.coords_are_centers,
        aggregate=args.aggregate,
    )
    heat_conch = smooth_heatmap(heat_conch, sigma=args.smooth_sigma)

    save_heatmap_outputs(
        slide=slide,
        heat=heat_conch,
        out_prefix=base_out / f"{slide_id}_conch_patch_contribution",
        overlay_alpha=args.overlay_alpha,
        blank_canvas=args.blank_canvas,
    )

    conch_patch_records = save_selected_patch_images(
        slide=slide,
        scale_data=conch_data,
        slide_id=slide_id,
        split_name=split_name,
        fold=fold,
        scale_name="conch",
        patch_size_level0=args.conch_patch_size,
        coords_are_centers=args.coords_are_centers,
        args=args,
    )
    patch_export_records.extend(conch_patch_records)

    # -----------------------------
    # 2. GigaPath patch contribution
    # -----------------------------
    gigapath_data = compute_scale_patch_contribution(
        outputs=outputs,
        scale_name="gigapath",
        coords_key="coords_gigapath",
        idx_key="idx_gigapath",
        attn_key="attn_gigapath",
        prob_key="prob_gigapath",
        view_index=1,
        target_class=args.target_class,
        coord_scale=args.coord_scale,
    )

    save_patch_contribution_csv(
        gigapath_data,
        base_out / f"{slide_id}_gigapath_patch_contribution.csv",
    )

    heat_gigapath = rasterize_patch_contribution_heatmap(
        coords_level0=gigapath_data["coords"],
        scores=gigapath_data["contribution_vis"],
        slide_w=slide_w,
        slide_h=slide_h,
        out_w=out_w,
        out_h=out_h,
        patch_size_level0=args.gigapath_patch_size,
        coords_are_centers=args.coords_are_centers,
        aggregate=args.aggregate,
    )
    heat_gigapath = smooth_heatmap(heat_gigapath, sigma=args.smooth_sigma)

    save_heatmap_outputs(
        slide=slide,
        heat=heat_gigapath,
        out_prefix=base_out / f"{slide_id}_gigapath_patch_contribution",
        overlay_alpha=args.overlay_alpha,
        blank_canvas=args.blank_canvas,
    )

    gigapath_patch_records = save_selected_patch_images(
        slide=slide,
        scale_data=gigapath_data,
        slide_id=slide_id,
        split_name=split_name,
        fold=fold,
        scale_name="gigapath",
        patch_size_level0=args.gigapath_patch_size,
        coords_are_centers=args.coords_are_centers,
        args=args,
    )
    patch_export_records.extend(gigapath_patch_records)

    # -----------------------------
    # 3. Fusion heatmap without cell
    # -----------------------------
    # 重要：
    # 这里不使用 heat_cell。
    # fusion_no_cell 只包含 conch 与 gigapath 的 patch contribution。
    heat_fusion_no_cell = heat_conch + heat_gigapath
    heat_fusion_no_cell = normalize_heatmap_for_visualization(heat_fusion_no_cell)
    heat_fusion_no_cell = np.clip(heat_fusion_no_cell, 0.0, 1.0).astype(np.float32)

    save_heatmap_outputs(
        slide=slide,
        heat=heat_fusion_no_cell,
        out_prefix=base_out / f"{slide_id}_fusion_patch_contribution_no_cell",
        overlay_alpha=args.overlay_alpha,
        blank_canvas=args.blank_canvas,
    )

    # -----------------------------
    # 4. 保存 patch 导出汇总
    # -----------------------------
    patch_summary_csv = base_out / f"{slide_id}_high_medium_low_patch_summary.csv"
    save_patch_export_summary(patch_export_records, patch_summary_csv)

    # 同时在 patch_export_root 下保存一份汇总，方便直接查找
    patch_root_summary_csv = (
        Path(args.patch_export_root)
        / f"fold_{fold}"
        / split_name
        / slide_id
        / f"{slide_id}_high_medium_low_patch_summary.csv"
    )
    save_patch_export_summary(patch_export_records, patch_root_summary_csv)

    info = {
        "slide_id": slide_id,
        "split": split_name,
        "fold": int(fold),
        "label": str(label_value),
        "h5_path": h5_path,
        "svs_path": svs_path,
        "slide_width_level0": int(slide_w),
        "slide_height_level0": int(slide_h),
        "heatmap_width": int(out_w),
        "heatmap_height": int(out_h),

        "target_class": int(args.target_class),
        "coord_scale": float(args.coord_scale),
        "coords_are_centers": bool(args.coords_are_centers),
        "aggregate": str(args.aggregate),

        "cell_contribution_visualization": "disabled",
        "fusion_contains_cell_contribution": False,
        "fusion_visualization": "conch + gigapath only",

        "patch_export": {
            "enabled": bool(args.export_patches),
            "patch_export_root": str(args.patch_export_root),
            "num_patches_per_group": int(args.num_patches_per_group),
            "groups": ["high", "medium", "low"],
            "patch_image_ext": str(args.patch_image_ext),
            "summary_csv": str(patch_summary_csv),
            "num_exported_patches": int(len(patch_export_records)),
        },

        "patch_size_level0": {
            "conch": int(args.conch_patch_size),
            "gigapath": int(args.gigapath_patch_size),
        },

        "prob_main": outputs["prob_main"].tolist(),
        "prob_conch": outputs["prob_conch"].tolist(),
        "prob_gigapath": outputs["prob_gigapath"].tolist(),
        "prob_cell": outputs["prob_cell"].tolist(),

        "view_weight_raw": outputs["view_weight"].tolist(),
        "expert_weight": outputs["expert_weight"].tolist(),

        "scale_prob_and_weight_for_visualization": {
            "conch": {
                "prob_scale": float(conch_data["prob_scale"]),
                "view_weight": float(conch_data["view_weight"]),
                "num_patches": int(len(conch_data["coords"])),
            },
            "gigapath": {
                "prob_scale": float(gigapath_data["prob_scale"]),
                "view_weight": float(gigapath_data["view_weight"]),
                "num_patches": int(len(gigapath_data["coords"])),
            },
        },
    }

    with open(base_out / f"{slide_id}_heatmap_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    slide.close()


# ============================================================
# 10. Train / Val 批量处理
# ============================================================

def prepare_dataframe(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    if "Fold" not in df.columns:
        raise ValueError("CSV 中必须包含 Fold 列，用于区分 train / val。")

    if df.shape[1] < 3:
        raise ValueError("CSV 至少需要包含：H5路径列、label列、Fold列。")

    return df


def get_first_valid_h5(df: pd.DataFrame, h5_root: str) -> str:
    for _, row in df.drop(columns=["Fold"]).iterrows():
        h5_path = resolve_h5_path(row, h5_root)

        if os.path.exists(h5_path):
            return h5_path

    raise FileNotFoundError("没有找到任何有效 H5 文件，请检查 --h5_root 和 CSV 第一列路径。")


def process_split(
    model,
    split_df: pd.DataFrame,
    split_name: str,
    fold: int,
    meta_schema: Dict[str, int],
    args,
    device: torch.device,
):
    heatmap_root = Path(args.heatmap_root)
    split_df_no_fold = split_df.drop(columns=["Fold"])

    for _, row in tqdm(
        split_df_no_fold.iterrows(),
        total=len(split_df_no_fold),
        desc=f"fold {fold} {split_name}",
    ):
        h5_path = resolve_h5_path(row, args.h5_root)

        if not os.path.exists(h5_path):
            print(f"[跳过] H5 不存在：{h5_path}")
            continue

        svs_path = resolve_svs_path(h5_path, args.svs_root)

        if svs_path is None or not os.path.exists(svs_path):
            print(f"[跳过] 找不到对应 SVS：H5={h5_path}")
            print(f"       当前 SVS 根目录：{args.svs_root}")
            continue

        label_value = row.iloc[1] if len(row) > 1 else "NA"

        try:
            generate_one_wsi_heatmaps(
                model=model,
                h5_path=h5_path,
                svs_path=svs_path,
                meta_schema=meta_schema,
                out_dir=heatmap_root,
                split_name=split_name,
                fold=fold,
                label_value=label_value,
                args=args,
                device=device,
            )
        except Exception as e:
            print(f"[错误] 生成失败：{svs_path}")
            print(f"原因：{repr(e)}")


def main():
    args = parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    device = torch.device(
        "cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    print(f"使用设备：{device}")

    df = prepare_dataframe(args.csv_path)

    first_h5 = get_first_valid_h5(df, args.h5_root)
    meta_schema = infer_cell_meta_schema(first_h5)

    print("cell_meta schema:")
    for k, v in meta_schema.items():
        print(f"  {k}: {v}")

    model_module = load_model_module(args.model_file)
    model = build_model(args, model_module, device)

    first_sample = read_h5_sample(first_h5, meta_schema)
    initialize_lazy_model(model, first_sample, device)

    folds = sorted(df["Fold"].dropna().astype(int).unique().tolist())

    if args.only_fold is not None:
        folds = [int(args.only_fold)]

    for fold in folds:
        print("=" * 80)
        print(f"开始处理 Fold {fold}")
        print("=" * 80)

        ckpt_path = args.checkpoint

        if ckpt_path is None or ckpt_path == "":
            ckpt_path = find_fold_checkpoint(args.checkpoint_dir, fold)

        if ckpt_path is None or not os.path.exists(ckpt_path):
            print(f"[跳过 fold {fold}] 找不到 checkpoint。请设置 --checkpoint 或 --checkpoint_dir")
            continue

        load_checkpoint(model, ckpt_path, device, strict=False)

        train_df = df[df["Fold"].astype(int) != fold].copy()
        val_df = df[df["Fold"].astype(int) == fold].copy()

        if args.generate_train:
            process_split(
                model=model,
                split_df=train_df,
                split_name="train",
                fold=fold,
                meta_schema=meta_schema,
                args=args,
                device=device,
            )

        if args.generate_val:
            process_split(
                model=model,
                split_df=val_df,
                split_name="val",
                fold=fold,
                meta_schema=meta_schema,
                args=args,
                device=device,
            )

    print("全部 patch contribution heatmap 生成完成。")
    print(f"heatmap 结果保存在：{args.heatmap_root}")
    print(f"高 / 中 / 低贡献 patch 保存在：{args.patch_export_root}")
    print("注意：本版本未生成任何 cell contribution overlay，fusion 图也不包含 cell contribution。")


# ============================================================
# 11. 参数
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        "Generate patch-level contribution heatmaps and export high/middle/low contribution patches"
    )

    # 数据路径
    parser.add_argument("--csv_path", type=str, default=r"datasets_csv\waibu.csv")
    parser.add_argument("--h5_root", type=str, default=r"Z:\liver_ai\graph_multi_view")

    # 这里按你的要求改成：
    # Z:\liver_ai\heatmap\svs
    parser.add_argument("--svs_root", type=str, default=r"Y:\project\liver\baseline_hnnh\waibuceshi\svs_to_tiff\svs")

    parser.add_argument("--heatmap_root", type=str, default=r"Y:\project\liver\baseline_hnnh\waibuceshi\svs_to_tiff\heatmap")

    # 新增：高 / 中 / 低贡献 patch 保存路径
    parser.add_argument("--patch_export_root", type=str, default=r"Y:\project\liver\baseline_hnnh\waibuceshi\svs_to_tiff\heatmap_top_high")

    # 模型文件与权重
    parser.add_argument("--model_file", type=str, default=r"Models\our_fixed.py")
    parser.add_argument("--checkpoint_dir", type=str, default=r"baseline_hnnh")
    parser.add_argument("--checkpoint", type=str, default="")

    # fold 控制
    parser.add_argument("--only_fold", type=int, default=None)
    parser.add_argument("--generate_train", action="store_true", default=True)
    parser.add_argument("--generate_val", action="store_true", default=True)
    parser.add_argument("--no_train", dest="generate_train", action="store_false")
    parser.add_argument("--no_val", dest="generate_val", action="store_false")

    # 模型结构参数：必须与你训练时一致
    parser.add_argument("--num_classes", default=2, type=int)
    parser.add_argument("--target_class", default=1, type=int)

    parser.add_argument("--dim_conch", type=int, default=768)
    parser.add_argument("--dim_gigapath", type=int, default=1536)
    parser.add_argument("--dim_cell", type=int, default=11)

    parser.add_argument("--hidden_dim", type=int, default=160)
    parser.add_argument("--dropout", type=float, default=0.48)
    parser.add_argument("--max_patch_tokens", type=int, default=4096)
    parser.add_argument("--max_cell_nodes", type=int, default=6144)
    parser.add_argument("--max_global_tokens", type=int, default=256)
    parser.add_argument("--transformer_layers", type=int, default=1)
    parser.add_argument("--fusion_layers", type=int, default=1)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--patch_layers", type=int, default=1)
    parser.add_argument("--cell_layers", type=int, default=1)
    parser.add_argument("--keep_top_ratio", type=float, default=0.85)
    parser.add_argument("--pool_heads", type=int, default=8)
    parser.add_argument("--drop_path", type=float, default=0.08)

    # 坐标与 patch 写回参数
    parser.add_argument("--coord_scale", type=float, default=1.0)
    parser.add_argument("--coords_are_centers", action="store_true", default=False)

    # 根据你的特征提取实际 patch 大小修改
    parser.add_argument("--conch_patch_size", type=int, default=1024)
    parser.add_argument("--gigapath_patch_size", type=int, default=512)

    # heatmap 输出尺寸
    parser.add_argument("--heatmap_max_side", type=int, default=6000)

    # 显示参数
    parser.add_argument("--overlay_alpha", type=float, default=0.45)
    parser.add_argument("--smooth_sigma", type=float, default=0.0)
    parser.add_argument("--aggregate", type=str, default="mean", choices=["mean", "max", "sum"])
    parser.add_argument("--blank_canvas", action="store_true", default=False)

    # 新增：是否保存高 / 中 / 低贡献 patch
    parser.add_argument("--export_patches", action="store_true", default=True)
    parser.add_argument("--no_export_patches", dest="export_patches", action="store_false")

    # 每一类保存多少个 patch
    # 例如 10 表示：
    # high 保存 10 个，medium 保存 10 个，low 保存 10 个。
    # 每个尺度 conch / gigapath 都会分别保存。
    parser.add_argument("--num_patches_per_group", type=int, default=100)

    # patch 图像格式
    parser.add_argument("--patch_image_ext", type=str, default="png", choices=["png", "jpg", "jpeg", "tif", "tiff"])

    # 设备
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--cpu", action="store_true", default=False)

    return parser.parse_args()


if __name__ == "__main__":
    main()
