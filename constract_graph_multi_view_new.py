# -*- coding: utf-8 -*-
"""
构建多视图图数据：
1) CONCH patch 特征图：K:\\liver_ai\\features_conch_v15\\{case_id}.h5
2) GigaPath patch 特征图：K:\\liver_ai\\features_gigapath\\{case_id}.h5
3) 细胞 JSON 图：K:\\liver_ai\\cell_liver\\{case_id}_cells.json

输出：K:\\liver_ai\\graph_multi_view\\{case_id}.h5

H5 输出字段：
- x_conch, edge_index_conch, coords_conch
- x_gigapath, edge_index_gigapath, coords_gigapath
- x_cell, edge_index_cell, cell_coords_xy, cell_type, cell_type_prob, cell_status,
  cell_patch_coordinates, cell_bbox, cell_edge_position
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import h5py
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler


# ==========================
# 默认路径：按你的新目录设置
# ==========================
#DEFAULT_CONCH_DIR = r"Z:\liver_ai\features_conch_v15"
#DEFAULT_GIGAPATH_DIR = r"Z:\liver_ai\features_gigapath"
#DEFAULT_CELL_DIR = r"Z:\liver_ai\cell_liver"
#DEFAULT_OUT_DIR = r"Z:\liver_ai\graph_multi_view"
DEFAULT_CONCH_DIR = r"Z:\liver_ai\qianzhan\features_conch_v15"
DEFAULT_GIGAPATH_DIR = r"Z:\liver_ai\qianzhan\features_gigapath"
DEFAULT_CELL_DIR = r"Z:\liver_ai\qianzhan\cell_liver"
DEFAULT_OUT_DIR = r"Z:\liver_ai\qianzhan\graph_multi_view"

# ==========================
# 基础工具函数
# ==========================
def list_h5_cases(folder: str) -> Dict[str, Path]:
    """返回 {case_id: h5_path}。"""
    p = Path(folder)
    if not p.exists():
        raise FileNotFoundError(f"目录不存在: {folder}")
    return {x.stem: x for x in p.glob("*.h5") if x.is_file()}


def list_cell_json_cases(folder: str) -> Dict[str, Path]:
    """
    支持以下命名：
    - 281683_cells.json -> case_id = 281683
    - 281683.json       -> case_id = 281683
    """
    p = Path(folder)
    if not p.exists():
        raise FileNotFoundError(f"目录不存在: {folder}")

    out: Dict[str, Path] = {}
    for x in p.glob("*.json"):
        if not x.is_file():
            continue
        stem = x.stem
        case_id = stem[:-6] if stem.endswith("_cells") else stem
        out[case_id] = x
    return out


def read_h5_feature_file(h5_path: Path) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    读取特征 h5。
    优先读取 keys: features, coords；如 coords 不存在，返回 None。
    """
    with h5py.File(h5_path, "r") as f:
        keys = list(f.keys())
        if "features" not in f:
            raise KeyError(f"{h5_path} 缺少 'features' dataset，当前 keys={keys}")

        features = np.asarray(f["features"][:], dtype=np.float32)
        coords = np.asarray(f["coords"][:]) if "coords" in f else None

    if features.ndim != 2:
        features = features.reshape(features.shape[0], -1).astype(np.float32)
    return features, coords


def build_knn_edge_index(x: np.ndarray, k: int = 8, metric: str = "euclidean") -> np.ndarray:
    """
    基于节点特征或坐标构建 KNN 边。
    返回 PyG 风格 edge_index，shape=[2, E]，有向边；如需无向，可保留双向邻居或后续在 PyG 中处理。
    """
    n = int(x.shape[0])
    if n <= 1:
        return np.empty((2, 0), dtype=np.int64)

    n_neighbors = min(k + 1, n)  # 包含自己，后面去掉自己
    nbrs = NearestNeighbors(n_neighbors=n_neighbors, metric=metric)
    nbrs.fit(x)
    _, indices = nbrs.kneighbors(x)

    src: List[int] = []
    dst: List[int] = []
    for i, neigh in enumerate(indices):
        for j in neigh:
            j = int(j)
            if j == i:
                continue
            src.append(i)
            dst.append(j)

    return np.asarray([src, dst], dtype=np.int64)


def safe_one_hot(label: int, num_classes: int, unknown_index: Optional[int] = None) -> np.ndarray:
    """
    label 按 1-based 处理；非法类别放到 unknown_index。
    默认 num_classes=9，可兼容原脚本中 labels=-100 -> 8 的做法。
    """
    vec = np.zeros(num_classes, dtype=np.float32)
    idx = int(label) - 1
    if 0 <= idx < num_classes:
        vec[idx] = 1.0
    elif unknown_index is not None and 0 <= unknown_index < num_classes:
        vec[unknown_index] = 1.0
    return vec


def bbox_area_from_json_bbox(bbox) -> float:
    """
    JSON 示例 bbox = [[x_min, y_min], [x_max, y_max]]。
    """
    try:
        x1, y1 = bbox[0]
        x2, y2 = bbox[1]
        return float(max(0.0, x2 - x1) * max(0.0, y2 - y1))
    except Exception:
        return 0.0


def read_cell_json(json_path: Path, num_cell_classes: int = 9) -> Dict[str, np.ndarray]:
    """
    将 *_cells.json 转成细胞节点特征和元信息。

    注意：你给的 JSON 中 bbox 形如 [[813,21865],[828,21880]]，
    centroid 为 [21872.0,820.0]，即 centroid 更像 [y, x]。
    这里构图坐标统一输出为 [x, y]。
    """
    with open(json_path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    cells = obj.get("cells", [])
    n = len(cells)
    if n == 0:
        return {
            "x_cell": np.empty((0, num_cell_classes + 6), dtype=np.float32),
            "cell_coords_xy": np.empty((0, 2), dtype=np.float32),
            "cell_type": np.empty((0,), dtype=np.int64),
            "cell_type_prob": np.empty((0,), dtype=np.float32),
            "cell_status": np.empty((0,), dtype=np.int64),
            "cell_patch_coordinates": np.empty((0, 2), dtype=np.int64),
            "cell_bbox": np.empty((0, 4), dtype=np.float32),
            "cell_edge_position": np.empty((0,), dtype=np.int8),
            "cell_area": np.empty((0,), dtype=np.float32),
        }

    coords_xy = []
    labels = []
    probs = []
    statuses = []
    patch_coords = []
    bboxes = []
    edge_flags = []
    areas = []

    for c in cells:
        centroid = c.get("centroid", [np.nan, np.nan])
        # centroid in json: [y, x] -> convert to [x, y]
        if len(centroid) >= 2:
            y, x = float(centroid[0]), float(centroid[1])
        else:
            x, y = np.nan, np.nan
        coords_xy.append([x, y])

        label = int(c.get("type", 0))
        labels.append(label)
        probs.append(float(c.get("type_prob", 0.0)))
        statuses.append(int(c.get("cell_status", 0)))

        pc = c.get("patch_coordinates", [-1, -1])
        if len(pc) < 2:
            pc = [-1, -1]
        patch_coords.append([int(pc[0]), int(pc[1])])

        bbox = c.get("bbox", [[0, 0], [0, 0]])
        try:
            x1, y1 = bbox[0]
            x2, y2 = bbox[1]
        except Exception:
            x1 = y1 = x2 = y2 = 0
        bboxes.append([float(x1), float(y1), float(x2), float(y2)])
        areas.append(bbox_area_from_json_bbox(bbox))
        edge_flags.append(1 if bool(c.get("edge_position", False)) else 0)

    coords_xy = np.asarray(coords_xy, dtype=np.float32)
    labels_arr = np.asarray(labels, dtype=np.int64)
    probs_arr = np.asarray(probs, dtype=np.float32)
    statuses_arr = np.asarray(statuses, dtype=np.int64)
    patch_coords_arr = np.asarray(patch_coords, dtype=np.int64)
    bboxes_arr = np.asarray(bboxes, dtype=np.float32)
    edge_flags_arr = np.asarray(edge_flags, dtype=np.int8)
    areas_arr = np.asarray(areas, dtype=np.float32)

    if n > 1 and np.max(areas_arr) > np.min(areas_arr):
        area_norm = MinMaxScaler().fit_transform(areas_arr.reshape(-1, 1)).ravel().astype(np.float32)
    else:
        area_norm = np.zeros_like(areas_arr, dtype=np.float32)

    # 细胞节点特征：type one-hot + type_prob + area_norm + cell_status + edge_position + patch_x + patch_y
    # patch 坐标做一个简单缩放，避免数值量级过大。
    patch_coords_float = patch_coords_arr.astype(np.float32)
    patch_scale = np.maximum(np.max(np.abs(patch_coords_float), axis=0), 1.0)
    patch_coords_norm = patch_coords_float / patch_scale

    one_hot = np.vstack([
        safe_one_hot(label, num_cell_classes, unknown_index=num_cell_classes - 1)
        for label in labels_arr
    ]).astype(np.float32)

    x_cell = np.concatenate([
        one_hot,
        probs_arr.reshape(-1, 1),
        area_norm.reshape(-1, 1),
        statuses_arr.astype(np.float32).reshape(-1, 1),
        edge_flags_arr.astype(np.float32).reshape(-1, 1),
        patch_coords_norm.astype(np.float32),
    ], axis=1).astype(np.float32)

    return {
        "x_cell": x_cell,
        "cell_coords_xy": coords_xy,
        "cell_type": labels_arr,
        "cell_type_prob": probs_arr,
        "cell_status": statuses_arr,
        "cell_patch_coordinates": patch_coords_arr,
        "cell_bbox": bboxes_arr,
        "cell_edge_position": edge_flags_arr,
        "cell_area": areas_arr,
    }


def write_h5(out_path: Path, data: Dict[str, Optional[np.ndarray]], compression: str = "gzip") -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as hf:
        for key, value in data.items():
            if value is None:
                continue
            arr = np.asarray(value)
            if arr.dtype.kind in {"U", "O"}:
                arr = arr.astype(h5py.string_dtype(encoding="utf-8"))
            hf.create_dataset(key, data=arr, compression=compression, compression_opts=4)


def build_one_case(
    case_id: str,
    conch_h5: Path,
    gigapath_h5: Path,
    cell_json: Path,
    out_path: Path,
    patch_k: int = 8,
    cell_k: int = 8,
    overwrite: bool = False,
) -> None:
    if out_path.exists() and not overwrite:
        print(f"[SKIP] 已存在: {out_path}")
        return

    x_conch, coords_conch = read_h5_feature_file(conch_h5)
    x_gigapath, coords_gigapath = read_h5_feature_file(gigapath_h5)

    edge_conch = build_knn_edge_index(x_conch, k=patch_k, metric="euclidean")
    edge_gigapath = build_knn_edge_index(x_gigapath, k=patch_k, metric="euclidean")

    cell_data = read_cell_json(cell_json, num_cell_classes=9)
    edge_cell = build_knn_edge_index(cell_data["cell_coords_xy"], k=cell_k, metric="euclidean")

    save_data: Dict[str, Optional[np.ndarray]] = {
        "x_conch": x_conch,
        "edge_index_conch": edge_conch,
        "coords_conch": coords_conch,
        "x_gigapath": x_gigapath,
        "edge_index_gigapath": edge_gigapath,
        "coords_gigapath": coords_gigapath,
        "x_cell": cell_data["x_cell"],
        "edge_index_cell": edge_cell,
        "cell_coords_xy": cell_data["cell_coords_xy"],
        "cell_type": cell_data["cell_type"],
        "cell_type_prob": cell_data["cell_type_prob"],
        "cell_status": cell_data["cell_status"],
        "cell_patch_coordinates": cell_data["cell_patch_coordinates"],
        "cell_bbox": cell_data["cell_bbox"],
        "cell_edge_position": cell_data["cell_edge_position"],
        "cell_area": cell_data["cell_area"],
        "case_id": np.asarray([case_id], dtype=h5py.string_dtype(encoding="utf-8")),
    }
    write_h5(out_path, save_data)
    print(f"[OK] {case_id} -> {out_path}")


def find_common_cases(conch_dir: str, gigapath_dir: str, cell_dir: str) -> List[Tuple[str, Path, Path, Path]]:
    conch = list_h5_cases(conch_dir)
    gigapath = list_h5_cases(gigapath_dir)
    cells = list_cell_json_cases(cell_dir)

    common = sorted(set(conch) & set(gigapath) & set(cells))
    print(f"CONCH h5 数量: {len(conch)}")
    print(f"GigaPath h5 数量: {len(gigapath)}")
    print(f"Cell JSON 数量: {len(cells)}")
    print(f"三者均存在的病例数量: {len(common)}")

    if len(common) == 0:
        only_conch = sorted(set(conch) - set(gigapath) - set(cells))[:5]
        print(f"未找到共同病例。示例 only_conch={only_conch}")

    return [(cid, conch[cid], gigapath[cid], cells[cid]) for cid in common]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Construct multi-view graph h5 from CONCH, GigaPath and cell JSON features.")
    parser.add_argument("--conch_dir", default=DEFAULT_CONCH_DIR, help="CONCH h5 特征目录")
    parser.add_argument("--gigapath_dir", default=DEFAULT_GIGAPATH_DIR, help="GigaPath h5 特征目录")
    parser.add_argument("--cell_dir", default=DEFAULT_CELL_DIR, help="细胞 *_cells.json 目录")
    parser.add_argument("--out_dir", default=DEFAULT_OUT_DIR, help="输出 h5 目录")
    parser.add_argument("--patch_k", type=int, default=8, help="patch 特征图 KNN 的 k")
    parser.add_argument("--cell_k", type=int, default=8, help="细胞空间图 KNN 的 k")
    parser.add_argument("--case_id", default=None, help="只处理指定病例，例如 281683；默认处理三目录共同病例")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在输出")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.case_id:
        case_id = str(args.case_id)
        conch_h5 = Path(args.conch_dir) / f"{case_id}.h5"
        gigapath_h5 = Path(args.gigapath_dir) / f"{case_id}.h5"
        cell_json_1 = Path(args.cell_dir) / f"{case_id}_cells.json"
        cell_json_2 = Path(args.cell_dir) / f"{case_id}.json"
        cell_json = cell_json_1 if cell_json_1.exists() else cell_json_2

        missing = [str(p) for p in [conch_h5, gigapath_h5, cell_json] if not p.exists()]
        if missing:
            raise FileNotFoundError("以下文件不存在：\n" + "\n".join(missing))

        build_one_case(
            case_id=case_id,
            conch_h5=conch_h5,
            gigapath_h5=gigapath_h5,
            cell_json=cell_json,
            out_path=Path(args.out_dir) / f"{case_id}.h5",
            patch_k=args.patch_k,
            cell_k=args.cell_k,
            overwrite=args.overwrite,
        )
        return

    cases = find_common_cases(args.conch_dir, args.gigapath_dir, args.cell_dir)
    for case_id, conch_h5, gigapath_h5, cell_json in cases:
        try:
            build_one_case(
                case_id=case_id,
                conch_h5=conch_h5,
                gigapath_h5=gigapath_h5,
                cell_json=cell_json,
                out_path=Path(args.out_dir) / f"{case_id}.h5",
                patch_k=args.patch_k,
                cell_k=args.cell_k,
                overwrite=args.overwrite,
            )
        except Exception as e:
            print(f"[ERROR] {case_id}: {repr(e)}")


if __name__ == "__main__":
    main()
