# -*- coding: utf-8 -*-
"""
train_c2aug.py

一个与你的 train_dsmil.py 风格一致的 C2Aug-style MIL 训练脚本。

需要先把 c2aug_mil.py 放到：
    Y:\project\liver\Models\c2aug_mil.py

然后把本文件放到：
    Y:\project\liver\train_c2aug.py

运行示例：
    python train_c2aug.py --dataset hnnh --feature_view gigapath --feats_size 1536 --gpu 0

输出：
    baseline_hnnh/<date>/hnnh_c2aug_None_fulltune/<run>/
        config.json
        log.txt
        1_0.pth ... 1_4.pth
        fold_results.txt
        fold_csv/fold_0_predictions.csv ...
"""

from __future__ import annotations

import argparse
import copy
import datetime
import glob
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset

try:
    from torch.amp import autocast, GradScaler
except Exception:
    from torch.cuda.amp import autocast, GradScaler

from Models.c2aug_mil import (
    C2AugMIL,
    FeatureMemoryBank,
    group_consistency_loss,
    supervised_contrastive_loss,
)


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# ============================================================
# 1. 随机种子与数据读取
# ============================================================

def set_seed(seed):
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False


def build_h5_path(file_value, graph_dir):
    """
    根据 CSV 第一列内容构建 h5 路径。

    支持：
    1. 281683.h5
    2. 281683
    3. Z:\\liver_ai\\graph_multi_view\\281683.h5
    """
    file_value = str(file_value)

    if os.path.isabs(file_value) and os.path.exists(file_value):
        return file_value

    file_name = os.path.basename(file_value)
    if not file_name.lower().endswith(".h5"):
        file_name = file_name + ".h5"

    return os.path.join(graph_dir, file_name)


def sample_patches(feats, max_patches=0):
    if max_patches is None or max_patches <= 0:
        return feats
    n = feats.shape[0]
    if n <= max_patches:
        return feats
    idx = np.random.choice(np.arange(n), size=max_patches, replace=False)
    idx = np.sort(idx)
    return feats[idx]


def pad_feature_dim(feats, target_dim):
    if feats.shape[1] == target_dim:
        return feats
    if feats.shape[1] > target_dim:
        return feats[:, :target_dim]
    pad_width = target_dim - feats.shape[1]
    pad = np.zeros((feats.shape[0], pad_width), dtype=feats.dtype)
    return np.concatenate([feats, pad], axis=1)


def infer_feature_dim(feature_view):
    if feature_view == "conch":
        return 768
    if feature_view in ["gigapath", "concat"]:
        return 1536
    raise ValueError("feature_view 只能是 conch、gigapath 或 concat")


class BagDataset(Dataset):
    def __init__(self, train_path, args) -> None:
        super().__init__()
        self.train_path = train_path.reset_index(drop=True)
        self.args = args

    def get_bag_feats(self, row, args):
        h5_path = build_h5_path(row.iloc[0], args.graph_dir)

        if not os.path.exists(h5_path):
            raise FileNotFoundError(
                f"找不到图特征文件: {h5_path}\n"
                f"CSV 第一列: {row.iloc[0]}\n"
                f"graph_dir: {args.graph_dir}"
            )

        with h5py.File(h5_path, "r") as hf:
            if args.feature_view == "gigapath":
                feats = hf["x_gigapath"][:].astype(np.float32)

            elif args.feature_view == "conch":
                feats = hf["x_conch"][:].astype(np.float32)

            elif args.feature_view == "concat":
                x_conch = hf["x_conch"][:].astype(np.float32)
                x_gigapath = hf["x_gigapath"][:].astype(np.float32)

                x_conch = pad_feature_dim(x_conch, target_dim=1536)
                x_gigapath = pad_feature_dim(x_gigapath, target_dim=1536)

                if args.max_patches > 0:
                    half = max(1, args.max_patches // 2)
                    x_conch = sample_patches(x_conch, half)
                    x_gigapath = sample_patches(x_gigapath, half)

                feats = np.concatenate([x_conch, x_gigapath], axis=0)

            else:
                raise ValueError(f"未知 feature_view: {args.feature_view}")

        if args.feature_view != "concat":
            feats = sample_patches(feats, args.max_patches)

        label = np.zeros(args.num_classes, dtype=np.float32)
        if "label" in row.index:
            y = row["label"]
        else:
            y = row.iloc[1]

        if args.num_classes == 1:
            label[0] = float(y)
            label_idx = int(float(y) > 0.5)
        else:
            y = int(y)
            label_idx = y
            if 0 <= y <= len(label) - 1:
                label[y] = 1.0

        label = torch.from_numpy(label).float()
        feats = torch.from_numpy(feats).float()
        sample_id = str(row.iloc[0])
        return label, feats, label_idx, sample_id

    def __getitem__(self, idx):
        return self.get_bag_feats(self.train_path.iloc[idx], self.args)

    def __len__(self):
        return len(self.train_path)


# ============================================================
# 2. C2Aug：同类 cross-bag pseudo-bag 构造
# ============================================================

@torch.no_grad()
def build_class_feature_bank(trainset: BagDataset, args) -> Dict[int, torch.Tensor]:
    """从训练集构建 class -> instance feature bank。

    为控制内存，每个 bag 只采样 bank_instances_per_bag 个实例，
    每个 class 最多保留 bank_max_instances_per_class 个实例。
    """
    banks: Dict[int, List[torch.Tensor]] = {c: [] for c in range(args.num_classes)}

    for idx in range(len(trainset)):
        label, feats, label_idx, _ = trainset[idx]
        label_idx = int(label_idx)
        if label_idx < 0 or label_idx >= args.num_classes:
            continue

        n = feats.shape[0]
        if args.bank_instances_per_bag > 0 and n > args.bank_instances_per_bag:
            sel = torch.randperm(n)[:args.bank_instances_per_bag]
            feats = feats[sel]
        banks[label_idx].append(feats.cpu())

    out: Dict[int, torch.Tensor] = {}
    for c, chunks in banks.items():
        if len(chunks) == 0:
            out[c] = torch.empty(0, args.feats_size)
            continue
        cat = torch.cat(chunks, dim=0).float()
        if args.bank_max_instances_per_class > 0 and cat.shape[0] > args.bank_max_instances_per_class:
            sel = torch.randperm(cat.shape[0])[:args.bank_max_instances_per_class]
            cat = cat[sel]
        out[c] = cat.contiguous()
        print(f"Class {c} feature bank: {tuple(out[c].shape)}")
    return out


def make_cross_bag_pseudo_bag(
    feats: torch.Tensor,
    label_idx: int,
    class_bank: Dict[int, torch.Tensor],
    args,
    dev: torch.device,
) -> torch.Tensor:
    """构造 pseudo bag。

    保留当前 bag 的一部分实例，再从同类别全训练集实例池中补充实例。
    这对应 C2Aug 的 cross-bag augmentation 思想。
    """
    if feats.dim() == 3:
        feats = feats.squeeze(0)
    feats = feats.float()

    n = feats.shape[0]
    if n <= 1:
        return feats

    bank = class_bank.get(int(label_idx), None)
    if bank is None or bank.numel() == 0:
        return feats

    keep_ratio = float(np.clip(args.c2aug_keep_ratio, 0.0, 1.0))
    keep_n = max(1, int(round(n * keep_ratio)))
    add_n = max(1, n - keep_n)

    perm = torch.randperm(n, device=feats.device)
    keep_feats = feats[perm[:keep_n]]

    bank_n = bank.shape[0]
    if bank_n == 0:
        return feats

    add_n = min(add_n, bank_n)
    sel = torch.randint(low=0, high=bank_n, size=(add_n,))
    aug_feats = bank[sel].to(dev, non_blocking=True).float()

    pseudo = torch.cat([keep_feats, aug_feats], dim=0)

    if args.pseudo_max_patches > 0 and pseudo.shape[0] > args.pseudo_max_patches:
        idx = torch.randperm(pseudo.shape[0], device=pseudo.device)[:args.pseudo_max_patches]
        pseudo = pseudo[idx]

    return pseudo.contiguous()


# ============================================================
# 3. 指标函数
# ============================================================

def optimal_thresh(fpr, tpr, thresholds, p=0):
    loss = (fpr - tpr) - p * tpr / (fpr + tpr + 1)
    idx = np.argmin(loss, axis=0)
    return fpr[idx], tpr[idx], thresholds[idx]


def multi_label_roc(labels, predictions, num_classes, pos_label=1):
    thresholds = []
    thresholds_optimal = []
    aucs = []

    if len(predictions.shape) == 1:
        predictions = predictions[:, None]

    for c in range(0, num_classes):
        label = labels[:, c]
        prediction = predictions[:, c]

        if np.sum(label) == 0 or np.sum(label) == len(label):
            aucs.append(0.5)
            thresholds.append(np.array([0.5]))
            thresholds_optimal.append(0.5)
            continue

        fpr, tpr, threshold = roc_curve(label, prediction, pos_label=pos_label)
        _, _, threshold_optimal = optimal_thresh(fpr, tpr, threshold)
        c_auc = roc_auc_score(label, prediction)

        aucs.append(float(c_auc))
        thresholds.append(threshold)
        thresholds_optimal.append(float(threshold_optimal))

    return aucs, thresholds, thresholds_optimal


def array_text(arr):
    return np.array2string(
        np.asarray(arr),
        separator=", ",
        precision=8,
        suppress_small=False,
        max_line_width=120,
    )


# ============================================================
# 4. Train / Test
# ============================================================

def train_one_epoch(train_loader, milnet, criterion, optimizer, scaler, args, class_bank, log_path, epoch):
    milnet.train()
    total_loss = 0.0
    cls_loss_meter = 0.0
    bag_contrast_meter = 0.0
    group_contrast_meter = 0.0

    memory_bank = FeatureMemoryBank(max_size=args.memory_size)

    for i, (bag_label, bag_feats, label_idx, sample_id) in enumerate(train_loader):
        torch.cuda.empty_cache()

        bag_label = bag_label.to(device, non_blocking=True).view(1, -1).float()
        bag_feats = bag_feats.to(device, non_blocking=True).squeeze(0).float()
        label_idx_int = int(label_idx.view(-1)[0].item())

        if bag_feats.shape[-1] != args.feats_size:
            raise RuntimeError(
                f"输入特征维度 {bag_feats.shape[-1]} 与 args.feats_size={args.feats_size} 不一致。"
                f"请检查 --feature_view 和 --feats_size。"
            )

        pseudo_feats = make_cross_bag_pseudo_bag(
            feats=bag_feats,
            label_idx=label_idx_int,
            class_bank=class_bank,
            args=args,
            dev=device,
        )

        optimizer.zero_grad(set_to_none=True)

        amp_enabled = bool(args.amp and torch.cuda.is_available())
        with autocast(device_type="cuda", enabled=amp_enabled) if hasattr(torch, "amp") else autocast(enabled=amp_enabled):
            out_ori = milnet(bag_feats)
            out_aug = milnet(pseudo_feats)

            loss_ori = criterion(out_ori["logits"].view(1, -1), bag_label)
            loss_aug = criterion(out_aug["logits"].view(1, -1), bag_label)
            cls_loss = loss_ori + args.c2aug_cls_weight * loss_aug

            mem_feats, mem_labels = memory_bank.get(device)
            current_feats = torch.stack([out_ori["bag_proj"], out_aug["bag_proj"]], dim=0)
            current_labels = torch.tensor([label_idx_int, label_idx_int], dtype=torch.long, device=device)

            if mem_feats is not None:
                contrast_feats = torch.cat([current_feats, mem_feats], dim=0)
                contrast_labels = torch.cat([current_labels, mem_labels], dim=0)
            else:
                contrast_feats = current_feats
                contrast_labels = current_labels

            bag_contrast = supervised_contrastive_loss(
                contrast_feats,
                contrast_labels,
                temperature=args.contrast_temperature,
            )

            group_contrast = group_consistency_loss(
                out_ori["instance_feature"],
                out_ori["attention"],
                out_aug["instance_feature"],
                out_aug["attention"],
                num_groups=args.num_groups,
            )

            loss = cls_loss + args.bag_contrast_weight * bag_contrast + args.group_contrast_weight * group_contrast

        scaler.scale(loss).backward()
        if args.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(milnet.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        memory_bank.add(out_ori["bag_proj"], label_idx_int)

        total_loss += float(loss.item())
        cls_loss_meter += float(cls_loss.item())
        bag_contrast_meter += float(bag_contrast.item())
        group_contrast_meter += float(group_contrast.item())

        sys.stdout.write(
            f"\r Epoch {epoch} Training bag [{i + 1}/{len(train_loader)}] "
            f"loss={loss.item():.4f}, cls={cls_loss.item():.4f}, "
            f"bagCL={bag_contrast.item():.4f}, groupCL={group_contrast.item():.4f}"
        )

    n = max(1, len(train_loader))
    msg = (
        f"\nEpoch {epoch} train loss={total_loss / n:.6f}, "
        f"cls={cls_loss_meter / n:.6f}, "
        f"bagCL={bag_contrast_meter / n:.6f}, "
        f"groupCL={group_contrast_meter / n:.6f}"
    )
    print(msg)
    with open(log_path, "a+", encoding="utf-8") as f:
        f.write(msg + "\n")

    return total_loss / n


@torch.no_grad()
def test(test_loader, milnet, criterion, args, log_path, epoch):
    milnet.eval()
    total_loss = 0.0
    test_labels = []
    test_predictions = []
    sample_ids = []

    for i, (bag_label, bag_feats, label_idx, sample_id) in enumerate(test_loader):
        torch.cuda.empty_cache()

        label_np = bag_label.numpy()
        bag_label = bag_label.to(device, non_blocking=True).view(1, -1).float()
        bag_feats = bag_feats.to(device, non_blocking=True).squeeze(0).float()

        out = milnet(bag_feats)
        logits = out["logits"].view(1, -1)
        loss = criterion(logits, bag_label)
        prob = torch.sigmoid(logits).view(-1)

        total_loss += float(loss.item())
        test_labels.extend(label_np)
        test_predictions.extend([prob.detach().cpu().numpy()])
        sample_ids.extend(list(sample_id))

        sys.stdout.write(f"\r Testing bag [{i + 1}/{len(test_loader)}] bag loss: {loss.item():.4f}")

    print()

    test_labels = np.asarray(test_labels, dtype=np.float32)
    test_predictions = np.asarray(test_predictions, dtype=np.float32)

    if test_predictions.ndim == 1:
        test_predictions = test_predictions[:, None]

    aucs, _, thresholds_optimal = multi_label_roc(
        test_labels,
        test_predictions,
        args.num_classes,
        pos_label=1,
    )

    if args.num_classes == 2:
        y_true = np.argmax(test_labels, axis=1).astype(np.int64)
        pos_thr = thresholds_optimal[1] if len(thresholds_optimal) > 1 else 0.5
        y_pred = (test_predictions[:, 1] >= pos_thr).astype(np.int64)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        acc = float(np.mean(y_true == y_pred))
        cls_report = classification_report(y_true, y_pred, digits=4, zero_division=0)
    else:
        bin_predictions = copy.deepcopy(test_predictions)
        for c in range(args.num_classes):
            thr = thresholds_optimal[c] if c < len(thresholds_optimal) else 0.5
            bin_predictions[:, c] = (bin_predictions[:, c] >= thr).astype(np.float32)
        y_true = test_labels.astype(np.int64)
        y_pred = bin_predictions.astype(np.int64)
        cm = []
        for c in range(args.num_classes):
            cm.append(confusion_matrix(y_true[:, c], y_pred[:, c], labels=[0, 1]))
        acc = float(np.mean([np.array_equal(y_true[i], y_pred[i]) for i in range(len(y_true))]))
        cls_report = classification_report(y_true, y_pred, digits=4, zero_division=0)

    mean_auc = float(np.mean(aucs)) if len(aucs) else 0.0
    print(f"\nTest epoch={epoch}, loss={total_loss / max(1, len(test_loader)):.6f}, acc={acc:.6f}, mean_auc={mean_auc:.6f}")
    print("Confusion Matrix:\n", np.asarray(cm))
    print(cls_report)

    with open(log_path, "a+", encoding="utf-8") as f:
        f.write(f"\nTest epoch={epoch}, loss={total_loss / max(1, len(test_loader)):.6f}, acc={acc:.6f}, mean_auc={mean_auc:.6f}\n")
        f.write("Confusion Matrix:\n" + str(np.asarray(cm)) + "\n")
        f.write(cls_report + "\n")

    return {
        "test_loss": total_loss / max(1, len(test_loader)),
        "avg_score": acc,
        "auc": aucs,
        "thresholds": thresholds_optimal,
        "labels": test_labels,
        "predictions": test_predictions,
        "confusion_matrix": np.asarray(cm),
        "classification_report": cls_report,
        "sample_ids": np.asarray(sample_ids),
        "y_true": np.asarray(y_true),
        "y_pred": np.asarray(y_pred),
    }


# ============================================================
# 5. 输出 fold_results.txt 和 CSV
# ============================================================

def write_fold_results(best_results: Dict[int, dict], output_txt: str):
    output_txt = Path(output_txt)
    output_txt.parent.mkdir(parents=True, exist_ok=True)

    with open(output_txt, "w", encoding="utf-8") as f:
        for fold in sorted(best_results.keys()):
            res = best_results[fold]
            f.write(f"Fold {fold} Results:\n")
            f.write(f"Best Epoch: {res['epoch']}\n")
            f.write(f"Best Model: {res['model_path']}\n")
            f.write("Confusion Matrix:\n")
            f.write(array_text(res["confusion_matrix"]) + "\n")
            f.write("Test Labels:\n")
            f.write(array_text(res["labels"]) + "\n")
            f.write(f"Test Predictions{fold}:\n")
            f.write(array_text(res["predictions"]) + "\n\n")

        f.write("Summary:\n")
        for fold in sorted(best_results.keys()):
            res = best_results[fold]
            mean_auc = float(np.mean(res["auc"])) if len(res["auc"]) else 0.0
            f.write(
                f"Fold {fold}: "
                f"epoch={res['epoch']}, "
                f"train_loss={res['train_loss']:.6f}, "
                f"test_loss={res['test_loss']:.6f}, "
                f"acc={res['avg_score']:.6f}, "
                f"mean_auc={mean_auc:.6f}, "
                f"auc={res['auc']}, "
                f"thresholds={res['thresholds']}, "
                f"model={res['model_path']}\n"
            )


def save_fold_csv(best_results: Dict[int, dict], output_dir: str):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for fold, res in best_results.items():
        labels = np.asarray(res["labels"])
        preds = np.asarray(res["predictions"])
        data = {
            "sample_id": res["sample_ids"],
            "y_true": res["y_true"].reshape(-1),
            "y_pred": res["y_pred"].reshape(-1),
        }
        for c in range(labels.shape[1]):
            data[f"label_{c}"] = labels[:, c]
        for c in range(preds.shape[1]):
            data[f"pred_{c}"] = preds[:, c]

        pd.DataFrame(data).to_csv(
            output_dir / f"fold_{fold}_predictions.csv",
            index=False,
            encoding="utf-8-sig",
        )


# ============================================================
# 6. 主函数
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Train C2Aug-style MIL for WSI classification")

    parser.add_argument("--num_classes", default=2, type=int)
    parser.add_argument("--feats_size", default=1536, type=int)
    parser.add_argument("--hidden_dim", default=512, type=int)
    parser.add_argument("--attn_dim", default=256, type=int)
    parser.add_argument("--proj_dim", default=128, type=int)
    parser.add_argument("--dropout", default=0.25, type=float)

    parser.add_argument("--lr", default=2e-4, type=float)
    parser.add_argument("--num_epochs", default=200, type=int)
    parser.add_argument("--weight_decay", default=1e-4, type=float)
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--seed", default=2026, type=int)
    parser.add_argument("--num_workers", default=4, type=int)
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no_amp", action="store_false", dest="amp")
    parser.add_argument("--grad_clip", default=5.0, type=float)

    parser.add_argument("--dataset", default="hnnh", type=str)
    parser.add_argument("--model", default="c2aug", type=str)
    parser.add_argument("--agg", default=None, type=str)
    parser.add_argument("--graph_dir", default=r"Z:\liver_ai\graph_multi_view", type=str)
    parser.add_argument("--data_csv", default=None, type=str)
    parser.add_argument("--feature_view", default="gigapath", choices=["gigapath", "conch", "concat"])
    parser.add_argument("--max_patches", default=200000, type=int)
    parser.add_argument("--pseudo_max_patches", default=200000, type=int)

    # C2Aug 相关超参数
    parser.add_argument("--c2aug_keep_ratio", default=0.60, type=float, help="pseudo bag 中保留当前 bag 实例的比例")
    parser.add_argument("--c2aug_cls_weight", default=1.0, type=float, help="pseudo bag 分类损失权重")
    parser.add_argument("--bag_contrast_weight", default=0.10, type=float)
    parser.add_argument("--group_contrast_weight", default=0.05, type=float)
    parser.add_argument("--contrast_temperature", default=0.20, type=float)
    parser.add_argument("--num_groups", default=3, type=int)
    parser.add_argument("--memory_size", default=128, type=int)

    # feature bank 相关
    parser.add_argument("--bank_instances_per_bag", default=512, type=int)
    parser.add_argument("--bank_max_instances_per_class", default=50000, type=int)

    # 不平衡类别正样本权重
    parser.add_argument("--pos_weight_0", default=1.0, type=float)
    parser.add_argument("--pos_weight_1", default=3.0, type=float)

    parser.add_argument("--save_fold_csv", action="store_true", default=True)
    parser.add_argument("--no_save_fold_csv", action="store_false", dest="save_fold_csv")

    return parser.parse_args()


def main():
    args = parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    set_seed(args.seed)

    # 自动修正 feats_size，避免 gigapath 默认维度写错
    inferred_dim = infer_feature_dim(args.feature_view)
    if args.feats_size != inferred_dim:
        print(f"[Info] feature_view={args.feature_view}, 自动将 feats_size 从 {args.feats_size} 改为 {inferred_dim}")
        args.feats_size = inferred_dim

    arg_dict = vars(args)
    dict_json = json.dumps(arg_dict, indent=2, ensure_ascii=False)

    date_str = datetime.date.today().strftime("%m%d%Y")
    save_path = os.path.join(
        "baseline_hnnh",
        date_str,
        f"{args.dataset}_{args.model}_{args.agg}_fulltune",
    )
    run = len(glob.glob(os.path.join(save_path, "*")))
    save_path = os.path.join(save_path, str(run))
    os.makedirs(save_path, exist_ok=True)

    with open(os.path.join(save_path, "config.json"), "w", encoding="utf-8") as f:
        f.write(dict_json)

    log_path = os.path.join(save_path, "log.txt")

    if args.data_csv is not None:
        bags_csv = args.data_csv
    else:
        bags_csv = os.path.join("datasets_csv", args.dataset + "_with_labels_5fold.csv")

    bags_path = pd.read_csv(bags_csv)
    if "Fold" not in bags_path.columns:
        raise ValueError(f"{bags_csv} 中没有 Fold 列，无法进行五折训练。")

    print("Save path:", save_path)
    print("Data CSV:", bags_csv)
    print("Graph dir:", args.graph_dir)
    print("Device:", device)

    best_results = {}

    for fold in range(5):
        print("\n" + "=" * 80)
        print(f"Fold at: {fold}")
        print("=" * 80)

        with open(log_path, "a+", encoding="utf-8") as log_txt:
            log_txt.write("\n" + "Fold at: " + str(fold) + "\n")

        train_path = bags_path[bags_path["Fold"] != fold].drop(columns=["Fold"])
        test_path = bags_path[bags_path["Fold"] == fold].drop(columns=["Fold"])

        trainset = BagDataset(train_path, args)
        testset = BagDataset(test_path, args)

        train_loader = DataLoader(
            trainset,
            batch_size=1,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        test_loader = DataLoader(
            testset,
            batch_size=1,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

        print("Building class feature bank for C2Aug...")
        class_bank = build_class_feature_bank(trainset, args)

        milnet = C2AugMIL(
            input_dim=args.feats_size,
            hidden_dim=args.hidden_dim,
            attn_dim=args.attn_dim,
            num_classes=args.num_classes,
            dropout=args.dropout,
            proj_dim=args.proj_dim,
        ).to(device)

        for name, p in milnet.named_parameters():
            if p.requires_grad:
                print("Training", name)
                with open(log_path, "a+", encoding="utf-8") as f:
                    f.write("\nTraining " + name)

        if args.num_classes == 2:
            pos_weights = torch.tensor([args.pos_weight_0, args.pos_weight_1], dtype=torch.float32, device=device)
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)
        else:
            criterion = nn.BCEWithLogitsLoss()

        optimizer = torch.optim.AdamW(milnet.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epochs, eta_min=1e-6)
        scaler = GradScaler(enabled=bool(args.amp and torch.cuda.is_available()))

        best_score = -1e9
        best_epoch = -1

        for epoch in range(1, args.num_epochs + 1):
            start_time = time.time()
            train_loss = train_one_epoch(
                train_loader=train_loader,
                milnet=milnet,
                criterion=criterion,
                optimizer=optimizer,
                scaler=scaler,
                args=args,
                class_bank=class_bank,
                log_path=log_path,
                epoch=epoch,
            )
            elapsed = time.time() - start_time
            print(f"epoch time: {elapsed:.2f}s")

            res = test(
                test_loader=test_loader,
                milnet=milnet,
                criterion=criterion,
                args=args,
                log_path=log_path,
                epoch=epoch,
            )

            mean_auc = float(np.mean(res["auc"])) if len(res["auc"]) else 0.0
            avg_score = float(res["avg_score"])
            current_score = (mean_auc + avg_score) / 2.0

            info = (
                f"Epoch [{epoch}/{args.num_epochs}] "
                f"train loss: {train_loss:.4f} "
                f"test loss: {res['test_loss']:.4f}, "
                f"average score: {avg_score:.4f}, "
                f"mean_auc: {mean_auc:.4f}, "
                + "|".join(f"class-{i}>>{v}" for i, v in enumerate(res["auc"]))
                + "\n"
            )
            print(info)
            with open(log_path, "a+", encoding="utf-8") as f:
                f.write(info)

            scheduler.step()

            if current_score >= best_score:
                best_score = current_score
                best_epoch = epoch
                save_name = os.path.join(save_path, str(run + 1) + f"_{fold}.pth")
                torch.save(milnet.state_dict(), save_name)

                best_results[fold] = dict(res)
                best_results[fold].update({
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "model_path": save_name,
                })

                write_fold_results(best_results, os.path.join(save_path, "fold_results.txt"))
                if args.save_fold_csv:
                    save_fold_csv(best_results, os.path.join(save_path, "fold_csv"))

                with open(log_path, "a+", encoding="utf-8") as f:
                    f.write("Best model saved at: " + save_name + "\n")
                    f.write(
                        "Best thresholds ===>>> "
                        + "|".join(f"class-{i}>>{v}" for i, v in enumerate(res["thresholds"]))
                        + "\n"
                    )

                print("Best model saved at:", save_name)
                print("Best thresholds ===>>> " + "|".join(f"class-{i}>>{v}" for i, v in enumerate(res["thresholds"])))

        last_name = os.path.join(save_path, f"_{fold}_last.pth")
        torch.save(milnet.state_dict(), last_name)
        print(f"Fold {fold} finished. Best epoch={best_epoch}, best_score={best_score:.6f}")

        torch.cuda.empty_cache()

    write_fold_results(best_results, os.path.join(save_path, "fold_results.txt"))
    if args.save_fold_csv:
        save_fold_csv(best_results, os.path.join(save_path, "fold_csv"))

    print("\nAll folds finished.")
    print("Results saved to:", save_path)


if __name__ == "__main__":
    main()
