# -*- coding: utf-8 -*-
"""
Models/c2aug_mil.py

一个适配 WSI 多实例学习的 C2Aug-style MIL 模型文件。

参考思想：
- Cross-Bag Augmentation: 从同类别 bag 的实例池中采样实例，构造 pseudo bag。
- Bag-level Contrastive Learning: 原 bag 与 pseudo bag 的 bag 表征作为正样本。
- Group-level Contrastive Learning: 基于 attention 将实例划分成 top/mid/bottom 组，约束原 bag 与 pseudo bag 的组级表征一致。

说明：
该文件是 standalone PyTorch 实现，用于配合 train_c2aug.py 使用；
不依赖 PyTorch Lightning，便于与你的 train_dsmil.py 风格保持一致。
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedAttentionPooling(nn.Module):
    """ABMIL 风格 gated attention pooling。"""

    def __init__(self, hidden_dim: int = 512, attn_dim: int = 256, dropout: float = 0.25):
        super().__init__()
        self.attn_v = nn.Sequential(
            nn.Linear(hidden_dim, attn_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
        )
        self.attn_u = nn.Sequential(
            nn.Linear(hidden_dim, attn_dim),
            nn.Sigmoid(),
            nn.Dropout(dropout),
        )
        self.attn_w = nn.Linear(attn_dim, 1)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            h: [N, hidden_dim]

        Returns:
            bag_feature: [hidden_dim]
            attention: [N]
        """
        if h.dim() != 2:
            raise ValueError(f"GatedAttentionPooling expects [N, D], got {tuple(h.shape)}")

        a = self.attn_w(self.attn_v(h) * self.attn_u(h)).squeeze(-1)  # [N]
        a = torch.softmax(a, dim=0)                                   # [N]
        bag_feature = torch.sum(a.unsqueeze(-1) * h, dim=0)            # [D]
        return bag_feature, a


class C2AugMIL(nn.Module):
    """C2Aug-style MIL backbone。

    输入 patch/instance 特征 [N, input_dim]，输出 bag-level logits。
    同时返回 instance 表征、bag 表征和 attention，供 bag/group contrastive loss 使用。
    """

    def __init__(
        self,
        input_dim: int = 1536,
        hidden_dim: int = 512,
        attn_dim: int = 256,
        num_classes: int = 2,
        dropout: float = 0.25,
        proj_dim: int = 128,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_classes = int(num_classes)

        self.instance_encoder = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.pool = GatedAttentionPooling(hidden_dim=hidden_dim, attn_dim=attn_dim, dropout=dropout)
        self.classifier = nn.Linear(hidden_dim, num_classes)

        self.proj_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, proj_dim),
        )

    def encode_instances(self, feats: torch.Tensor) -> torch.Tensor:
        """把原始实例特征编码成 hidden_dim。"""
        if feats.dim() == 3:
            # DataLoader batch_size=1 时常见形状：[1, N, D]
            feats = feats.squeeze(0)
        if feats.dim() != 2:
            raise ValueError(f"C2AugMIL expects feats [N, D] or [1, N, D], got {tuple(feats.shape)}")
        return self.instance_encoder(feats.float())

    def forward(self, feats: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.encode_instances(feats)              # [N, H]
        bag_feature, attention = self.pool(h)         # [H], [N]
        logits = self.classifier(bag_feature).view(-1)
        proj = F.normalize(self.proj_head(bag_feature), dim=0)
        return {
            "logits": logits,
            "bag_feature": bag_feature,
            "bag_proj": proj,
            "instance_feature": h,
            "attention": attention,
        }

    @torch.no_grad()
    def predict_proba(self, feats: torch.Tensor) -> torch.Tensor:
        out = self.forward(feats)
        if self.num_classes > 1:
            return torch.sigmoid(out["logits"])
        return torch.sigmoid(out["logits"])


def attention_group_features(
    instance_feature: torch.Tensor,
    attention: torch.Tensor,
    num_groups: int = 3,
) -> torch.Tensor:
    """根据 attention 强弱把实例分组，返回 group-level 表征。

    默认 3 组：高 attention、中 attention、低 attention。
    每组内部取均值。若某组为空，用全 bag 均值兜底。

    Returns:
        group_features: [num_groups, hidden_dim]
    """
    if instance_feature.dim() != 2:
        raise ValueError("instance_feature must be [N, D]")
    if attention.dim() != 1:
        attention = attention.view(-1)

    n = instance_feature.size(0)
    if n == 0:
        raise ValueError("empty instance_feature")

    num_groups = max(1, int(num_groups))
    if n < num_groups:
        return instance_feature.mean(dim=0, keepdim=True).repeat(num_groups, 1)

    order = torch.argsort(attention, descending=True)
    chunks = torch.chunk(order, num_groups)
    global_mean = instance_feature.mean(dim=0)

    groups = []
    for idx in chunks:
        if idx.numel() == 0:
            groups.append(global_mean)
        else:
            groups.append(instance_feature[idx].mean(dim=0))
    return torch.stack(groups, dim=0)


def group_consistency_loss(
    ori_instance_feature: torch.Tensor,
    ori_attention: torch.Tensor,
    aug_instance_feature: torch.Tensor,
    aug_attention: torch.Tensor,
    num_groups: int = 3,
) -> torch.Tensor:
    """原 bag 与 pseudo bag 的 group-level consistency loss。"""
    g1 = attention_group_features(ori_instance_feature, ori_attention, num_groups=num_groups)
    g2 = attention_group_features(aug_instance_feature, aug_attention, num_groups=num_groups)
    g1 = F.normalize(g1, dim=1)
    g2 = F.normalize(g2, dim=1)
    return 1.0 - F.cosine_similarity(g1, g2, dim=1).mean()


def supervised_contrastive_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.2,
) -> torch.Tensor:
    """监督式对比损失，支持 memory bank。

    Args:
        features: [M, D]，建议已经 L2 normalize；函数内部会再 normalize 一次。
        labels: [M]，同标签为正样本。
        temperature: 温度系数。

    Returns:
        scalar loss。
    """
    if features.size(0) <= 1:
        return features.new_tensor(0.0)

    device = features.device
    features = F.normalize(features, dim=1)
    labels = labels.view(-1).to(device)

    logits = torch.matmul(features, features.t()) / max(float(temperature), 1e-6)
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()

    self_mask = torch.eye(features.size(0), dtype=torch.bool, device=device)
    pos_mask = labels.unsqueeze(0).eq(labels.unsqueeze(1)) & (~self_mask)

    exp_logits = torch.exp(logits) * (~self_mask).float()
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))

    pos_count = pos_mask.sum(dim=1)
    valid = pos_count > 0
    if valid.sum() == 0:
        return features.new_tensor(0.0)

    loss = -(pos_mask.float() * log_prob).sum(dim=1) / pos_count.clamp_min(1)
    return loss[valid].mean()


class FeatureMemoryBank:
    """保存历史 bag projection，用于 bag-level contrastive learning。"""

    def __init__(self, max_size: int = 128):
        self.max_size = int(max_size)
        self.features = []
        self.labels = []

    def __len__(self) -> int:
        return len(self.features)

    @torch.no_grad()
    def add(self, feature: torch.Tensor, label: int) -> None:
        feature = feature.detach().float().cpu().view(-1)
        self.features.append(feature)
        self.labels.append(int(label))
        if len(self.features) > self.max_size:
            overflow = len(self.features) - self.max_size
            self.features = self.features[overflow:]
            self.labels = self.labels[overflow:]

    def get(self, device: torch.device) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if len(self.features) == 0:
            return None, None
        feats = torch.stack(self.features, dim=0).to(device)
        labels = torch.tensor(self.labels, dtype=torch.long, device=device)
        return feats, labels
