# -*- coding: utf-8 -*-
"""
our_fixed_auc80_final.py
AUC-oriented hybrid WSI model: multi-scale GraphSAGE/GATv2 branches +
multi-head gated MIL pooling + diffusion smoothing + mixture-of-attention experts fusion.

Revised by ChatGPT:
- adds std pooling to every MIL pooling block;
- expands cross-view fusion with agreement and disagreement pair features;
- keeps the original 10-input forward signature used by train_our_new.py.

This file is a drop-in replacement for Models/our_fixed.py.
It keeps the original 10-input forward signature used by train_our_new.py.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # Prefer PyG when available on the training machine.
    from torch_geometric.nn import SAGEConv, GATv2Conv
    from torch_geometric.utils import subgraph
except Exception:  # Safe fallback so the file can still be imported/tested.
    SAGEConv = None
    GATv2Conv = None

    def subgraph(subset, edge_index, relabel_nodes: bool = True, num_nodes: Optional[int] = None):
        if edge_index is None or edge_index.numel() == 0:
            return torch.empty((2, 0), dtype=torch.long, device=subset.device), None
        subset = subset.to(edge_index.device).long()
        keep_node = torch.zeros(int(num_nodes or (edge_index.max().item() + 1)), dtype=torch.bool, device=edge_index.device)
        keep_node[subset] = True
        mask = keep_node[edge_index[0]] & keep_node[edge_index[1]]
        out = edge_index[:, mask]
        if relabel_nodes and out.numel() > 0:
            mapping = torch.full((keep_node.numel(),), -1, dtype=torch.long, device=edge_index.device)
            mapping[subset] = torch.arange(subset.numel(), device=edge_index.device)
            out = mapping[out]
        return out.contiguous(), mask


# -----------------------------------------------------------------------------
# Safe tensor helpers
# -----------------------------------------------------------------------------

def _safe_standardize(x: Optional[torch.Tensor], eps: float = 1e-6) -> Optional[torch.Tensor]:
    if x is None:
        return None
    if not torch.is_tensor(x):
        x = torch.as_tensor(x)
    x = x.float()
    if x.numel() == 0:
        if x.dim() == 0:
            return x.reshape(1, 1)
        return x.reshape(x.shape[0], -1) if x.dim() > 1 else x.reshape(-1, 1)
    if x.dim() == 1:
        x = x[:, None]
    elif x.dim() > 2:
        x = x.reshape(x.shape[0], -1)
    x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if x.size(0) <= 1:
        return x
    mean = x.mean(dim=0, keepdim=True)
    std = x.std(dim=0, keepdim=True, unbiased=False).clamp_min(eps)
    return torch.nan_to_num((x - mean) / std, nan=0.0, posinf=0.0, neginf=0.0)


def _ensure_edge_index(edge_index: Optional[torch.Tensor], num_nodes: int, device=None) -> torch.Tensor:
    if device is None:
        device = edge_index.device if torch.is_tensor(edge_index) else torch.device("cpu")
    if edge_index is None:
        return torch.empty((2, 0), dtype=torch.long, device=device)
    if not torch.is_tensor(edge_index):
        edge_index = torch.as_tensor(edge_index)
    edge_index = edge_index.to(device=device, dtype=torch.long)
    if edge_index.numel() == 0 or num_nodes <= 0:
        return torch.empty((2, 0), dtype=torch.long, device=device)
    if edge_index.dim() != 2:
        if edge_index.numel() % 2 == 0:
            edge_index = edge_index.reshape(2, -1)
        else:
            return torch.empty((2, 0), dtype=torch.long, device=device)
    if edge_index.size(0) == 2:
        out = edge_index.contiguous()
    elif edge_index.size(1) == 2:
        out = edge_index.t().contiguous()
    else:
        return torch.empty((2, 0), dtype=torch.long, device=device)
    valid = (out[0] >= 0) & (out[0] < num_nodes) & (out[1] >= 0) & (out[1] < num_nodes)
    return out[:, valid].contiguous()


def _align_rows(x: Optional[torch.Tensor], rows: int, device, width: int = 0) -> Optional[torch.Tensor]:
    if x is None:
        if width > 0:
            return torch.zeros((rows, width), dtype=torch.float32, device=device)
        return None
    x = _safe_standardize(x).to(device)
    if x.size(0) != rows:
        if width > 0:
            return torch.zeros((rows, width), dtype=torch.float32, device=device)
        return None
    if width > 0:
        if x.size(1) < width:
            pad = torch.zeros((rows, width - x.size(1)), dtype=x.dtype, device=device)
            x = torch.cat([x, pad], dim=1)
        elif x.size(1) > width:
            x = x[:, :width]
    return x


def _coord_features(coords: Optional[torch.Tensor], rows: int, device) -> Optional[torch.Tensor]:
    coords = _align_rows(coords, rows, device, width=2)
    if coords is None:
        return None
    coords = coords[:, :2]
    coords = _safe_standardize(coords)
    r = torch.sqrt(torch.clamp((coords * coords).sum(dim=1, keepdim=True), min=0.0))
    theta = torch.atan2(coords[:, 1:2], coords[:, 0:1])
    pi = math.pi
    pe = torch.cat(
        [
            coords,
            torch.sin(coords * pi),
            torch.cos(coords * pi),
            torch.sin(coords * 2.0 * pi),
            torch.cos(coords * 2.0 * pi),
            r,
            torch.sin(theta),
            torch.cos(theta),
        ],
        dim=1,
    )
    return torch.nan_to_num(pe, nan=0.0, posinf=0.0, neginf=0.0)


def _edge_relative_features(edge_index: torch.Tensor, coords: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if coords is None or edge_index is None or edge_index.numel() == 0:
        return None
    coords = _safe_standardize(coords)
    if coords is None or coords.size(1) < 2:
        return None
    src, dst = edge_index[0], edge_index[1]
    diff = coords[dst, :2] - coords[src, :2]
    dist = torch.sqrt(torch.clamp((diff * diff).sum(dim=1, keepdim=True), min=0.0))
    angle = torch.atan2(diff[:, 1:2], diff[:, 0:1])
    edge_attr = torch.cat([diff, dist, torch.sin(angle), torch.cos(angle)], dim=1)
    return torch.nan_to_num(_safe_standardize(edge_attr), nan=0.0, posinf=0.0, neginf=0.0)


def _importance_sample(
    x: torch.Tensor,
    max_nodes: int,
    training: bool,
    keep_top_ratio: float = 0.85,
) -> Tuple[torch.Tensor, torch.Tensor]:
    n = int(x.size(0))
    if max_nodes is None or max_nodes <= 0 or n <= max_nodes:
        idx = torch.arange(n, device=x.device)
        return x, idx

    score = torch.nan_to_num(x.detach().float().abs().mean(dim=1), nan=0.0, posinf=0.0, neginf=0.0)
    top_k = max(1, min(max_nodes, int(max_nodes * keep_top_ratio)))
    rest_k = max_nodes - top_k
    top_idx = torch.topk(score, k=top_k, largest=True, sorted=False).indices

    if rest_k > 0:
        mask = torch.ones(n, dtype=torch.bool, device=x.device)
        mask[top_idx] = False
        rest_pool = torch.nonzero(mask, as_tuple=False).view(-1)
        if rest_pool.numel() > 0:
            if training:
                perm = torch.randperm(rest_pool.numel(), device=x.device)[:rest_k]
                rest_idx = rest_pool[perm]
            else:
                if rest_pool.numel() <= rest_k:
                    rest_idx = rest_pool
                else:
                    lin = torch.linspace(0, rest_pool.numel() - 1, steps=rest_k, device=x.device).long()
                    rest_idx = rest_pool[lin]
            idx = torch.cat([top_idx, rest_idx], dim=0)
        else:
            idx = top_idx
    else:
        idx = top_idx
    idx = torch.unique(idx, sorted=True)
    if idx.numel() > max_nodes:
        idx = idx[:max_nodes]
    return x.index_select(0, idx), idx


def _select_global_tokens(h: torch.Tensor, max_tokens: int, training: bool, keep_top_ratio: float = 0.85) -> torch.Tensor:
    if h.size(0) <= max_tokens or max_tokens <= 0:
        return h
    sampled, _ = _importance_sample(h, max_tokens, training=training, keep_top_ratio=keep_top_ratio)
    return sampled


def _make_transformer_encoder(hidden_dim: int, num_heads: int, dropout: float, layers: int) -> nn.TransformerEncoder:
    heads = max(1, int(num_heads))
    while heads > 1 and hidden_dim % heads != 0:
        heads -= 1
    enc_layer = nn.TransformerEncoderLayer(
        d_model=hidden_dim,
        nhead=heads,
        dim_feedforward=hidden_dim * 3,
        dropout=dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(enc_layer, num_layers=max(1, int(layers)))


def _drop_path(x: torch.Tensor, drop_prob: float, training: bool) -> torch.Tensor:
    if drop_prob <= 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1) if x.ndim > 1 else x.shape
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor


def _diffuse_features(h: torch.Tensor, edge_index: torch.Tensor, alpha: float = 0.18, steps: int = 2) -> torch.Tensor:
    """Lightweight diffusion attention/smoothing over the patch graph.

    It keeps the original representation through a residual coefficient, while
    repeatedly mixing neighbor information. This is intentionally dependency-free
    and works even when PyG operators are unavailable.
    """
    if edge_index is None or edge_index.numel() == 0 or h.size(0) <= 1 or steps <= 0:
        return h
    src, dst = edge_index[0], edge_index[1]
    out = h
    for _ in range(int(steps)):
        neigh = torch.zeros_like(out)
        neigh.index_add_(0, dst, out[src])
        deg = torch.zeros((out.size(0), 1), dtype=out.dtype, device=out.device)
        deg.index_add_(0, dst, torch.ones((dst.numel(), 1), dtype=out.dtype, device=out.device))
        neigh = neigh / deg.clamp_min(1.0)
        out = (1.0 - alpha) * out + alpha * neigh
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


# -----------------------------------------------------------------------------
# Building blocks
# -----------------------------------------------------------------------------

class DenseSAGEFallback(nn.Module):
    """Small GraphSAGE fallback used only when torch_geometric is unavailable."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.lin_self = nn.Linear(hidden_dim, hidden_dim)
        self.lin_neigh = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if edge_index is None or edge_index.numel() == 0:
            neigh = torch.zeros_like(x)
        else:
            src, dst = edge_index[0], edge_index[1]
            neigh = torch.zeros_like(x)
            neigh.index_add_(0, dst, x[src])
            deg = torch.zeros((x.size(0), 1), dtype=x.dtype, device=x.device)
            deg.index_add_(0, dst, torch.ones((dst.numel(), 1), dtype=x.dtype, device=x.device))
            neigh = neigh / deg.clamp_min(1.0)
        return self.lin_self(x) + self.lin_neigh(neigh)


class MultiHeadGatedAttnMeanMaxPooling(nn.Module):
    """Multi-head gated attention pooling with mean/max residual statistics.

    Compared with a single attention head, the heads can focus on different
    morphology/region patterns and are less likely to collapse on one patch.
    """

    def __init__(self, hidden_dim: int, attn_dim: int = 128, dropout: float = 0.35, num_heads: int = 4):
        super().__init__()
        self.num_heads = max(1, int(num_heads))
        self.attn_dim = attn_dim
        self.attention_v = nn.Linear(hidden_dim, attn_dim * self.num_heads)
        self.attention_u = nn.Linear(hidden_dim, attn_dim * self.num_heads)
        self.attention_weights = nn.Sequential(nn.Dropout(dropout), nn.Linear(attn_dim, 1))
        self.head_proj = nn.Sequential(
            nn.Linear(hidden_dim * self.num_heads, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            # attention + mean + max + std statistics; std helps small WSI folds
            # because it captures intrabag heterogeneity that mean/max can miss.
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, h: torch.Tensor):
        if h.dim() == 2:
            x = h.unsqueeze(0)
        else:
            x = h
        bsz, n, dim = x.shape
        v = torch.tanh(self.attention_v(x)).view(bsz, n, self.num_heads, self.attn_dim)
        u = torch.sigmoid(self.attention_u(x)).view(bsz, n, self.num_heads, self.attn_dim)
        score = self.attention_weights(v * u).squeeze(-1).permute(0, 2, 1)  # [B, H, N]
        a = F.softmax(score, dim=-1)
        head_pool = torch.einsum("bhn,bnd->bhd", a, x).reshape(bsz, self.num_heads * dim)
        attn_pool = self.head_proj(head_pool)
        mean_pool = x.mean(dim=1)
        max_pool = x.max(dim=1).values
        std_pool = x.std(dim=1, unbiased=False)
        out = self.proj(torch.cat([attn_pool, mean_pool, max_pool, std_pool], dim=-1))
        return out, a.mean(dim=1, keepdim=True)


# Backward-compatible name used in older experiments.
GatedAttnMeanMaxPooling = MultiHeadGatedAttnMeanMaxPooling


class ResidualGraphBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        dropout: float = 0.35,
        num_heads: int = 4,
        use_gatv2: bool = False,
        drop_path: float = 0.08,
    ):
        super().__init__()
        self.dropout = float(dropout)
        self.drop_path = float(drop_path)
        self.use_gatv2 = bool(use_gatv2 and GATv2Conv is not None)
        if self.use_gatv2:
            heads = max(1, int(num_heads))
            while heads > 1 and hidden_dim % heads != 0:
                heads -= 1
            self.conv = GATv2Conv(
                hidden_dim,
                hidden_dim // heads,
                heads=heads,
                concat=True,
                dropout=dropout,
                edge_dim=5,
                add_self_loops=True,
                fill_value=0.0,
            )
        else:
            if SAGEConv is not None:
                try:
                    self.conv = SAGEConv(hidden_dim, hidden_dim, aggr="mean", project=True)
                except TypeError:
                    self.conv = SAGEConv(hidden_dim, hidden_dim, aggr="mean")
            else:
                self.conv = DenseSAGEFallback(hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.use_gatv2:
            if edge_attr is None:
                edge_attr = h.new_zeros((edge_index.size(1), 5))
            h_new = self.conv(h, edge_index, edge_attr=edge_attr)
        else:
            h_new = self.conv(h, edge_index)
        h_new = F.gelu(h_new)
        h_new = F.dropout(h_new, p=self.dropout, training=self.training)
        h = self.norm(h + _drop_path(h_new, self.drop_path, self.training))
        h = self.ffn_norm(h + _drop_path(self.ffn(h), self.drop_path, self.training))
        return h


class HybridGraphTransformerBranch(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 192,
        num_layers: int = 1,
        dropout: float = 0.34,
        max_nodes: int = 4096,
        max_global_tokens: int = 256,
        keep_top_ratio: float = 0.85,
        num_heads: int = 4,
        use_gatv2: bool = False,
        transformer_layers: int = 1,
        pool_heads: int = 8,
        drop_path: float = 0.08,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_nodes = max_nodes
        self.max_global_tokens = max_global_tokens
        self.keep_top_ratio = keep_top_ratio
        self.dropout = dropout

        self.input_linear = nn.LazyLinear(hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.input_dropout = nn.Dropout(dropout)
        self.graph_blocks = nn.ModuleList(
            [
                ResidualGraphBlock(
                    hidden_dim,
                    dropout=dropout,
                    num_heads=num_heads,
                    use_gatv2=use_gatv2,
                    drop_path=drop_path * float(i + 1) / max(1, num_layers),
                )
                for i in range(num_layers)
            ]
        )
        self.jk = nn.Sequential(
            nn.Linear(hidden_dim * (num_layers + 1), hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.raw_pool = MultiHeadGatedAttnMeanMaxPooling(hidden_dim=hidden_dim, dropout=dropout, num_heads=pool_heads)
        self.local_pool = MultiHeadGatedAttnMeanMaxPooling(hidden_dim=hidden_dim, dropout=dropout, num_heads=pool_heads)
        self.global_transformer = _make_transformer_encoder(hidden_dim, num_heads, dropout, transformer_layers)
        self.global_pool = MultiHeadGatedAttnMeanMaxPooling(hidden_dim=hidden_dim, dropout=dropout, num_heads=pool_heads)
        self.diffusion_gate = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.diffusion_norm = nn.LayerNorm(hidden_dim)
        self.branch_score = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, max(16, hidden_dim // 2)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(16, hidden_dim // 2), 1),
        )
        self.out = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def _build_node_input(
        self,
        x: torch.Tensor,
        coords: Optional[torch.Tensor] = None,
        meta: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        device = x.device
        n = x.size(0)
        xs = [_safe_standardize(x)]
        coords_aligned = _align_rows(coords, n, device, width=2) if coords is not None else None
        cf = _coord_features(coords_aligned, n, device)
        if cf is not None:
            xs.append(cf)
        mf = _align_rows(meta, n, device)
        if mf is not None and mf.numel() > 0:
            xs.append(_safe_standardize(mf))
        return torch.cat(xs, dim=1).float(), coords_aligned

    def forward(
        self,
        x: torch.Tensor,
        edge_index: Optional[torch.Tensor] = None,
        coords: Optional[torch.Tensor] = None,
        meta: Optional[torch.Tensor] = None,
        return_embeddings: bool = False,
    ):
        if x is None or x.numel() == 0:
            dev = edge_index.device if torch.is_tensor(edge_index) else torch.device("cpu")
            dummy = torch.zeros((1, self.hidden_dim), device=dev)
            z, attn = self.local_pool(dummy)
            idx = torch.zeros(1, dtype=torch.long, device=dev)
            if return_embeddings:
                return z, attn, idx, dummy
            return z, attn, idx

        x = x.float()
        node_in, coords_aligned = self._build_node_input(x, coords, meta)
        n0 = node_in.size(0)
        edge_index = _ensure_edge_index(edge_index, n0, device=node_in.device)

        node_in_sampled, idx = _importance_sample(node_in, self.max_nodes, self.training, self.keep_top_ratio)
        coords_sampled = coords_aligned.index_select(0, idx) if coords_aligned is not None and coords_aligned.size(0) == n0 else None
        if idx.numel() < n0:
            edge_index, _ = subgraph(idx, edge_index, relabel_nodes=True, num_nodes=n0)
        edge_attr = _edge_relative_features(edge_index, coords_sampled)

        h = self.input_linear(node_in_sampled)
        h = self.input_norm(h)
        h = F.gelu(h)
        h = self.input_dropout(h)

        z_raw, _ = self.raw_pool(h)
        states = [h]
        for block in self.graph_blocks:
            h = block(h, edge_index, edge_attr)
            states.append(h)
        h = self.jk(torch.cat(states, dim=-1))

        # Diffusion attention branch: smooth graph-neighbor evidence, but keep a
        # learnable gate so high-frequency discriminative morphology is retained.
        h_diff = _diffuse_features(h, edge_index, alpha=0.18, steps=2)
        d_gate = self.diffusion_gate(torch.cat([h, h_diff], dim=-1))
        h = self.diffusion_norm(h + d_gate * (h_diff - h))

        z_local, attn = self.local_pool(h)
        gt = _select_global_tokens(h, self.max_global_tokens, self.training, self.keep_top_ratio)
        gt = self.global_transformer(gt.unsqueeze(0)).squeeze(0)
        z_global, _ = self.global_pool(gt)

        branch_tokens = torch.stack([z_raw, z_local, z_global], dim=1)
        branch_w = F.softmax(self.branch_score(branch_tokens).squeeze(-1), dim=1)
        z_weighted = torch.sum(branch_w.unsqueeze(-1) * branch_tokens, dim=1)
        z = self.out(torch.cat([z_raw, z_local, z_global], dim=-1)) + z_weighted
        if return_embeddings:
            return z, attn, idx, h
        return z, attn, idx


class MixtureAttentionExpertsFusion(nn.Module):
    """Cross-scale fusion with four experts and a data-dependent gate.

    Experts:
    1) transformer CLS expert, 2) scalar-view gated expert,
    3) mean/max/std statistical expert, 4) pairwise interaction expert.
    """

    def __init__(self, hidden_dim: int = 192, dropout: float = 0.34, num_heads: int = 4, num_layers: int = 1):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.view_embed = nn.Parameter(torch.zeros(1, 4, hidden_dim))
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.view_embed, std=0.02)
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.transformer = _make_transformer_encoder(hidden_dim, num_heads, dropout, num_layers)
        self.view_score = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, max(16, hidden_dim // 2)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(16, hidden_dim // 2), 1),
        )
        self.stat_expert = nn.Sequential(
            nn.LayerNorm(hidden_dim * 3),
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pair_expert = nn.Sequential(
            # product terms + absolute differences among the three views.
            # This gives the fusion layer both "agreement" and "disagreement"
            # evidence across CONCH / GigaPath / cell branches.
            nn.LayerNorm(hidden_dim * 6),
            nn.Linear(hidden_dim * 6, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.expert_gate = nn.Sequential(
            nn.LayerNorm(hidden_dim * 4),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 4),
        )
        self.out = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, z_conch: torch.Tensor, z_gigapath: torch.Tensor, z_cell: torch.Tensor):
        views = torch.stack([z_conch, z_gigapath, z_cell], dim=1)
        bsz = views.size(0)
        cls = self.cls_token.expand(bsz, -1, -1)
        tokens = torch.cat([cls, views], dim=1)
        tokens = self.input_norm(tokens + self.view_embed[:, : tokens.size(1), :])
        tokens = self.transformer(tokens)
        cls_expert = tokens[:, 0]
        view_tokens = tokens[:, 1:]

        scalar_w = F.softmax(self.view_score(view_tokens).squeeze(-1), dim=1)
        gated_expert = torch.sum(scalar_w.unsqueeze(-1) * view_tokens, dim=1)

        mean_views = view_tokens.mean(dim=1)
        max_views = view_tokens.max(dim=1).values
        std_views = view_tokens.std(dim=1, unbiased=False)
        stat_expert = self.stat_expert(torch.cat([mean_views, max_views, std_views], dim=-1))

        pair = torch.cat(
            [
                view_tokens[:, 0] * view_tokens[:, 1],
                view_tokens[:, 0] * view_tokens[:, 2],
                view_tokens[:, 1] * view_tokens[:, 2],
                torch.abs(view_tokens[:, 0] - view_tokens[:, 1]),
                torch.abs(view_tokens[:, 0] - view_tokens[:, 2]),
                torch.abs(view_tokens[:, 1] - view_tokens[:, 2]),
            ],
            dim=-1,
        )
        pair_expert = self.pair_expert(pair)

        experts = torch.stack([cls_expert, gated_expert, stat_expert, pair_expert], dim=1)
        gate_context = torch.cat([cls_expert, gated_expert, stat_expert, pair_expert], dim=-1)
        expert_w = F.softmax(self.expert_gate(gate_context), dim=-1)
        fused = torch.sum(expert_w.unsqueeze(-1) * experts, dim=1)
        fused = self.out(torch.cat([fused, gated_expert], dim=-1)) + fused
        return fused, scalar_w, expert_w


# Backward-compatible aliases for older imports.
CrossScaleTransformerFusion = MixtureAttentionExpertsFusion
AdaptiveMultiScaleFusion = MixtureAttentionExpertsFusion
SpatialSAGEBranch = HybridGraphTransformerBranch


class ImprovedMultiScaleFusionModel(nn.Module):
    def __init__(
        self,
        dim_10x: int = 768,
        dim_20x: int = 1536,
        dim_cell: int = 11,
        hidden_dim: int = 192,
        num_classes: int = 2,
        dropout: float = 0.34,
        max_patch_tokens: int = 4096,
        max_cell_nodes: int = 6144,
        max_global_tokens: int = 256,
        num_heads: int = 4,
        patch_layers: int = 1,
        cell_layers: int = 1,
        keep_top_ratio: float = 0.85,
        transformer_layers: int = 1,
        fusion_layers: int = 1,
        pool_heads: int = 8,
        drop_path: float = 0.08,
        **kwargs,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.conch_branch = HybridGraphTransformerBranch(
            hidden_dim=hidden_dim,
            num_layers=patch_layers,
            dropout=dropout,
            max_nodes=max_patch_tokens,
            max_global_tokens=max_global_tokens,
            keep_top_ratio=keep_top_ratio,
            num_heads=num_heads,
            use_gatv2=False,
            transformer_layers=transformer_layers,
            pool_heads=pool_heads,
            drop_path=drop_path,
        )
        self.gigapath_branch = HybridGraphTransformerBranch(
            hidden_dim=hidden_dim,
            num_layers=patch_layers,
            dropout=dropout,
            max_nodes=max_patch_tokens,
            max_global_tokens=max_global_tokens,
            keep_top_ratio=keep_top_ratio,
            num_heads=num_heads,
            use_gatv2=False,
            transformer_layers=transformer_layers,
            pool_heads=pool_heads,
            drop_path=drop_path,
        )
        self.cell_branch = HybridGraphTransformerBranch(
            hidden_dim=hidden_dim,
            num_layers=cell_layers,
            dropout=dropout,
            max_nodes=max_cell_nodes,
            max_global_tokens=min(max_cell_nodes, max_global_tokens * 2),
            keep_top_ratio=keep_top_ratio,
            num_heads=num_heads,
            use_gatv2=True,
            transformer_layers=transformer_layers,
            pool_heads=pool_heads,
            drop_path=drop_path,
        )
        self.fusion = MixtureAttentionExpertsFusion(
            hidden_dim=hidden_dim,
            dropout=dropout,
            num_heads=num_heads,
            num_layers=fusion_layers,
        )

        def head():
            return nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, max(16, hidden_dim // 2)),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(max(16, hidden_dim // 2), num_classes),
            )

        self.classifier = head()
        self.aux_conch = head()
        self.aux_gigapath = head()
        self.aux_cell = head()

    def forward(
        self,
        feat_10x: torch.Tensor,
        feat_20x: torch.Tensor,
        feat_cell: torch.Tensor,
        edge_index_cell: Optional[torch.Tensor] = None,
        edge_index_conch: Optional[torch.Tensor] = None,
        edge_index_gigapath: Optional[torch.Tensor] = None,
        coords_conch: Optional[torch.Tensor] = None,
        coords_gigapath: Optional[torch.Tensor] = None,
        cell_coords_xy: Optional[torch.Tensor] = None,
        cell_meta: Optional[torch.Tensor] = None,
    ):
        z_conch, attn_conch, _ = self.conch_branch(feat_10x, edge_index_conch, coords_conch, None)
        z_gigapath, attn_gigapath, _ = self.gigapath_branch(feat_20x, edge_index_gigapath, coords_gigapath, None)
        z_cell, attn_cell, _ = self.cell_branch(feat_cell, edge_index_cell, cell_coords_xy, cell_meta)
        fused, view_weight, expert_weight = self.fusion(z_conch, z_gigapath, z_cell)

        logits_main = self.classifier(fused)
        logits_conch = self.aux_conch(z_conch)
        logits_gigapath = self.aux_gigapath(z_gigapath)
        logits_cell = self.aux_cell(z_cell)
        return (
            logits_main,
            logits_conch,
            logits_gigapath,
            logits_cell,
            attn_conch,
            attn_gigapath,
            attn_cell,
            view_weight,
            expert_weight,
        )


    @torch.no_grad()
    def forward_explain(
        self,
        feat_10x: torch.Tensor,
        feat_20x: torch.Tensor,
        feat_cell: torch.Tensor,
        edge_index_cell: Optional[torch.Tensor] = None,
        edge_index_conch: Optional[torch.Tensor] = None,
        edge_index_gigapath: Optional[torch.Tensor] = None,
        coords_conch: Optional[torch.Tensor] = None,
        coords_gigapath: Optional[torch.Tensor] = None,
        cell_coords_xy: Optional[torch.Tensor] = None,
        cell_meta: Optional[torch.Tensor] = None,
    ):
        """Forward pass for explainability.

        This method keeps the original `forward()` unchanged for training and
        checkpoint compatibility, but additionally returns sampled patch-level
        embeddings from the CONCH and GigaPath branches. These embeddings are
        aligned with the returned attention arrays and sampled patch indices.
        """
        z_conch, attn_conch, idx_conch, emb_conch = self.conch_branch(
            feat_10x, edge_index_conch, coords_conch, None, return_embeddings=True
        )
        z_gigapath, attn_gigapath, idx_gigapath, emb_gigapath = self.gigapath_branch(
            feat_20x, edge_index_gigapath, coords_gigapath, None, return_embeddings=True
        )
        z_cell, attn_cell, idx_cell, emb_cell = self.cell_branch(
            feat_cell, edge_index_cell, cell_coords_xy, cell_meta, return_embeddings=True
        )
        fused, view_weight, expert_weight = self.fusion(z_conch, z_gigapath, z_cell)

        logits_main = self.classifier(fused)
        logits_conch = self.aux_conch(z_conch)
        logits_gigapath = self.aux_gigapath(z_gigapath)
        logits_cell = self.aux_cell(z_cell)

        return {
            "logits_main": logits_main,
            "logits_conch": logits_conch,
            "logits_gigapath": logits_gigapath,
            "logits_cell": logits_cell,
            "attn_conch": attn_conch,
            "attn_gigapath": attn_gigapath,
            "attn_cell": attn_cell,
            "idx_conch": idx_conch,
            "idx_gigapath": idx_gigapath,
            "idx_cell": idx_cell,
            "embedding_conch": emb_conch,
            "embedding_gigapath": emb_gigapath,
            "embedding_cell": emb_cell,
            "z_conch": z_conch,
            "z_gigapath": z_gigapath,
            "z_cell": z_cell,
            "fused": fused,
            "view_weight": view_weight,
            "expert_weight": expert_weight,
        }


class MultiScaleFusionModel(ImprovedMultiScaleFusionModel):
    pass


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ImprovedMultiScaleFusionModel(
        hidden_dim=32,
        max_patch_tokens=32,
        max_cell_nodes=64,
        max_global_tokens=16,
        num_heads=4,
        patch_layers=1,
        cell_layers=1,
    ).to(dev)
    x_conch = torch.randn(10, 768, device=dev)
    x_giga = torch.randn(8, 1536, device=dev)
    x_cell = torch.randn(20, 15, device=dev)
    ec = torch.randint(0, 10, (2, 30), device=dev)
    eg = torch.randint(0, 8, (2, 20), device=dev)
    ecell = torch.randint(0, 20, (2, 50), device=dev)
    cc = torch.randn(10, 2, device=dev)
    cg = torch.randn(8, 2, device=dev)
    cxy = torch.randn(20, 2, device=dev)
    meta = torch.randn(20, 8, device=dev)
    out = model(x_conch, x_giga, x_cell, ecell, ec, eg, cc, cg, cxy, meta)
    print(out[0].shape, out[1].shape, out[2].shape, out[3].shape, out[7].shape, out[8].shape)
