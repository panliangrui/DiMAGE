# import os
# # from torch_scatter import scatter_add
# # from torch_geometric.utils import softmax
# from torch_geometric.nn import SAGEConv, LayerNorm
# import torch
#
# from torch_geometric.nn import GATConv, GCNConv, GENConv, GINConv, GMMConv,  GINEConv, GATv2Conv, APPNP, \
#     GatedGraphConv, ARMAConv, GPSConv
#
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# os.environ['CUDA_VISIBLE_DEVICES'] = '0'
# # import math, os
# # import torch
# # import numpy as np
# import torch.nn as nn
# import torch.nn.functional as F
# # from torch_sparse import SparseTensor, matmul
# # from torch_geometric.utils import degree
#
#
# def full_attention_conv(qs, ks, vs, kernel, output_attn=False):
#     '''
#     qs: query tensor [N, H, M]
#     ks: key tensor [L, H, M]
#     vs: value tensor [L, H, D]
#
#     return output [N, H, D]
#     '''
#     if kernel == 'simple':
#         # normalize input
#         qs = qs / torch.norm(qs, p=2)  # [N, H, M]
#         ks = ks / torch.norm(ks, p=2)  # [L, H, M]
#         N = qs.shape[0]
#
#         # numerator
#         kvs = torch.einsum("lhm,lhd->hmd", ks, vs)
#         attention_num = torch.einsum("nhm,hmd->nhd", qs, kvs)  # [N, H, D]
#         all_ones = torch.ones([vs.shape[0]]).to(vs.device)
#         vs_sum = torch.einsum("l,lhd->hd", all_ones, vs)  # [H, D]
#         attention_num += vs_sum.unsqueeze(0).repeat(vs.shape[0], 1, 1)  # [N, H, D]
#
#         # denominator
#         all_ones = torch.ones([ks.shape[0]]).to(ks.device)
#         ks_sum = torch.einsum("lhm,l->hm", ks, all_ones)
#         attention_normalizer = torch.einsum("nhm,hm->nh", qs, ks_sum)  # [N, H]
#
#         # attentive aggregated results
#         attention_normalizer = torch.unsqueeze(attention_normalizer, len(attention_normalizer.shape))  # [N, H, 1]
#         attention_normalizer += torch.ones_like(attention_normalizer) * N
#         attn_output = attention_num / attention_normalizer  # [N, H, D]
#
#         # compute attention for visualization if needed
#         if output_attn:
#             attention = torch.einsum("nhm,lhm->nlh", qs, ks) / attention_normalizer  # [N, L, H]
#
#     elif kernel == 'sigmoid':
#         # numerator
#         attention_num = torch.sigmoid(torch.einsum("nhm,lhm->nlh", qs, ks))  # [N, L, H]
#
#         # denominator
#         all_ones = torch.ones([ks.shape[0]]).to(ks.device)
#         attention_normalizer = torch.einsum("nlh,l->nh", attention_num, all_ones)
#         attention_normalizer = attention_normalizer.unsqueeze(1).repeat(1, ks.shape[0], 1)  # [N, L, H]
#
#         # compute attention and attentive aggregated results
#         attention = attention_num / attention_normalizer
#         attn_output = torch.einsum("nlh,lhd->nhd", attention, vs)  # [N, H, D]
#
#     if output_attn:
#         return attn_output, attention
#     else:
#         return attn_output
#
#
# # def gcn_conv(x, edge_index, edge_weight):
# #     N, H = x.shape[0], x.shape[1]
# #     row, col = edge_index
# #     d = degree(col, N).float()
# #     d_norm_in = (1. / d[col]).sqrt()
# #     d_norm_out = (1. / d[row]).sqrt()
# #     gcn_conv_output = []
# #     if edge_weight is None:
# #         value = torch.ones_like(row) * d_norm_in * d_norm_out
# #     else:
# #         value = edge_weight * d_norm_in * d_norm_out
# #     value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
# #     adj = SparseTensor(row=col, col=row, value=value, sparse_sizes=(N, N))
# #     for i in range(x.shape[1]):
# #         gcn_conv_output.append(matmul(adj, x[:, i]))  # [N, D]
# #     gcn_conv_output = torch.stack(gcn_conv_output, dim=1)  # [N, H, D]
# #     return gcn_conv_output
#
#
# # class DIFFormerConv(nn.Module):
# #     '''
# #     one DIFFormer layer
# #     '''
# #
# #     def __init__(self, in_channels,
# #                  out_channels,
# #                  num_heads,
# #                  kernel='simple',
# #                  use_graph=True,
# #                  use_weight=True):
# #         super(DIFFormerConv, self).__init__()
# #         self.Wk = nn.Linear(in_channels, out_channels * num_heads)
# #         self.Wq = nn.Linear(in_channels, out_channels * num_heads)
# #         if use_weight:
# #             self.Wv = nn.Linear(in_channels, out_channels * num_heads)
# #
# #         self.out_channels = out_channels
# #         self.num_heads = num_heads
# #         self.kernel = kernel
# #         self.use_graph = use_graph
# #         self.use_weight = use_weight
# #
# #     def reset_parameters(self):
# #         self.Wk.reset_parameters()
# #         self.Wq.reset_parameters()
# #         if self.use_weight:
# #             self.Wv.reset_parameters()
# #
# #     def forward(self, query_input, source_input, edge_index=None, edge_weight=None, output_attn=False):
# #         # feature transformation
# #         query = self.Wq(query_input).reshape(-1, self.num_heads, self.out_channels)
# #         key = self.Wk(source_input).reshape(-1, self.num_heads, self.out_channels)
# #         if self.use_weight:
# #             value = self.Wv(source_input).reshape(-1, self.num_heads, self.out_channels)
# #         else:
# #             value = source_input.reshape(-1, 1, self.out_channels)
# #
# #         # compute full attentive aggregation
# #         if output_attn:
# #             attention_output, attn = full_attention_conv(query, key, value, self.kernel, output_attn)  # [N, H, D]
# #         else:
# #             attention_output = full_attention_conv(query, key, value, self.kernel)  # [N, H, D]
# #
# #         # use input graph for gcn conv
# #         if self.use_graph:
# #             final_output = attention_output + gcn_conv(value, edge_index, edge_weight)
# #         else:
# #             final_output = attention_output
# #         final_output = final_output.mean(dim=1)
# #
# #         if output_attn:
# #             return final_output, attn
# #         else:
# #             return final_output
#
#
# # class DIFFormer(nn.Module):
# #     '''
# #     DIFFormer model class
# #     x: input node features [N, D]
# #     edge_index: 2-dim indices of edges [2, E]
# #     return y_hat predicted logits [N, C]
# #     '''
# #
# #     def __init__(self, in_channels, hidden_channels, out_channels, num_layers=1, num_heads=1, kernel='simple',
# #                  alpha=0.5, dropout=0.2, use_bn=True, use_residual=True, use_weight=True, use_graph=True):
# #         super(DIFFormer, self).__init__()
# #
# #         self.convs = nn.ModuleList()
# #         self.fcs = nn.ModuleList()
# #         self.fcs.append(nn.Linear(in_channels, hidden_channels))
# #         self.bns = nn.ModuleList()
# #         self.bns.append(nn.LayerNorm(hidden_channels))
# #         for i in range(num_layers):
# #             self.convs.append(
# #                 DIFFormerConv(hidden_channels, hidden_channels, num_heads=num_heads, kernel=kernel, use_graph=use_graph,
# #                               use_weight=use_weight))
# #             self.bns.append(nn.LayerNorm(hidden_channels))
# #
# #         self.fcs.append(nn.Linear(hidden_channels, out_channels))
# #
# #         self.dropout = dropout
# #         self.activation = F.relu
# #         self.use_bn = use_bn
# #         self.residual = use_residual
# #         self.alpha = alpha
# #
# #     def reset_parameters(self):
# #         for conv in self.convs:
# #             conv.reset_parameters()
# #         for bn in self.bns:
# #             bn.reset_parameters()
# #         for fc in self.fcs:
# #             fc.reset_parameters()
# #
# #     def forward(self, x, edge_index, edge_weight=None):
# #         layer_ = []
# #
# #         # input MLP layer
# #         x = self.fcs[0](x)
# #         if self.use_bn:
# #             x = self.bns[0](x)
# #         x = self.activation(x)
# #         x = F.dropout(x, p=self.dropout, training=self.training)
# #
# #         # store as residual link
# #         layer_.append(x)
# #
# #         for i, conv in enumerate(self.convs):
# #             # graph convolution with DIFFormer layer
# #             x = conv(x, x, edge_index, edge_weight)
# #             if self.residual:
# #                 x = self.alpha * x + (1 - self.alpha) * layer_[i]
# #             if self.use_bn:
# #                 x = self.bns[i + 1](x)
# #             x = F.dropout(x, p=self.dropout, training=self.training)
# #             layer_.append(x)
# #
# #         # output MLP layer
# #         x_out = self.fcs[-1](x)
# #         return x_out
# #
# #     def get_attentions(self, x):
# #         layer_, attentions = [], []
# #         x = self.fcs[0](x)
# #         if self.use_bn:
# #             x = self.bns[0](x)
# #         x = self.activation(x)
# #         layer_.append(x)
# #         for i, conv in enumerate(self.convs):
# #             x, attn = conv(x, x, output_attn=True)
# #             attentions.append(attn)
# #             if self.residual:
# #                 x = self.alpha * x + (1 - self.alpha) * layer_[i]
# #             if self.use_bn:
# #                 x = self.bns[i + 1](x)
# #             layer_.append(x)
# #         return torch.stack(attentions, dim=0)  # [layer num, N, N]
#
#
# # import torch.nn as nn
# # from torch_sparse import SparseTensor, matmul
# # from torch_geometric.utils import degree
#
#
# # class GraphConvLayer(nn.Module):
# #     def __init__(self, in_channels, out_channels, use_weight=True, use_init=False):
# #         super(GraphConvLayer, self).__init__()
# #
# #         self.use_init = use_init
# #         self.use_weight = use_weight
# #         if self.use_init:
# #             in_channels_ = 2 * in_channels
# #         else:
# #             in_channels_ = in_channels
# #         self.W = nn.Linear(in_channels_, out_channels)
# #
# #     def reset_parameters(self):
# #         self.W.reset_parameters()
# #
# #     def forward(self, x, edge_index, x0):
# #         N = x.shape[0]
# #         row, col = edge_index
# #         d = degree(col, N).float()
# #         d_norm_in = (1. / d[col]).sqrt()
# #         d_norm_out = (1. / d[row]).sqrt()
# #         value = torch.ones_like(row) * d_norm_in * d_norm_out
# #         value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
# #         adj = SparseTensor(row=col, col=row, value=value, sparse_sizes=(N, N))
# #         x = matmul(adj, x)  # [N, D]
# #
# #         if self.use_init:
# #             x = torch.cat([x, x0], 1)
# #             x = self.W(x)
# #         elif self.use_weight:
# #             x = self.W(x)
# #
# #         return x
#
#
# # class GraphConv(nn.Module):
# #     def __init__(self, in_channels, hidden_channels, num_layers=2, dropout=0.5, use_bn=True, use_residual=True,
# #                  use_weight=True, use_init=False, use_act=True):
# #         super(GraphConv, self).__init__()
# #
# #         self.convs = nn.ModuleList()
# #         self.fcs = nn.ModuleList()
# #         self.fcs.append(nn.Linear(in_channels, hidden_channels))
# #
# #         self.bns = nn.ModuleList()
# #         self.bns.append(nn.BatchNorm1d(hidden_channels, track_running_stats=False))
# #         for _ in range(num_layers):
# #             self.convs.append(
# #                 GraphConvLayer(hidden_channels, hidden_channels, use_weight, use_init))
# #             self.bns.append(nn.BatchNorm1d(hidden_channels, track_running_stats=False))
# #
# #         self.dropout = dropout
# #         self.activation = F.relu
# #         self.use_bn = use_bn
# #         self.use_residual = use_residual
# #         self.use_act = use_act
# #
# #     def reset_parameters(self):
# #         for conv in self.convs:
# #             conv.reset_parameters()
# #         for bn in self.bns:
# #             bn.reset_parameters()
# #         for fc in self.fcs:
# #             fc.reset_parameters()
# #
# #     def forward(self, x, edge_index):
# #         layer_ = []
# #
# #         x = self.fcs[0](x)
# #         if self.use_bn:
# #             x = self.bns[0](x)
# #         x = self.activation(x)
# #         x = F.dropout(x, p=self.dropout, training=self.training)
# #
# #         layer_.append(x)
# #
# #         for i, conv in enumerate(self.convs):
# #             x = conv(x, edge_index, layer_[0])
# #             if self.use_bn:
# #                 x = self.bns[i + 1](x)
# #             if self.use_act:
# #                 x = self.activation(x)
# #             x = F.dropout(x, p=self.dropout, training=self.training)
# #             if self.use_residual:
# #                 x = x + layer_[-1]
# #         return x
#
#
# class TransConvLayer(nn.Module):
#     '''
#     transformer with fast attention
#     '''
#
#     def __init__(self, in_channels,
#                  out_channels,
#                  num_heads,
#                  use_weight=True):
#         super().__init__()
#         self.Wk = nn.Linear(in_channels, out_channels * num_heads)
#         self.Wq = nn.Linear(in_channels, out_channels * num_heads)
#         if use_weight:
#             self.Wv = nn.Linear(in_channels, out_channels * num_heads)
#
#         self.out_channels = out_channels
#         self.num_heads = num_heads
#         self.use_weight = use_weight
#
#     def reset_parameters(self):
#         self.Wk.reset_parameters()
#         self.Wq.reset_parameters()
#         if self.use_weight:
#             self.Wv.reset_parameters()
#
#     def forward(self, query_input, source_input, output_attn=False):
#         # feature transformation
#         qs = self.Wq(query_input).reshape(-1, self.num_heads, self.out_channels)
#         ks = self.Wk(source_input).reshape(-1, self.num_heads, self.out_channels)
#         if self.use_weight:
#             vs = self.Wv(source_input).reshape(-1, self.num_heads, self.out_channels)
#         else:
#             vs = source_input.reshape(-1, 1, self.out_channels)
#
#         # normalize input
#         qs = qs / torch.norm(qs, p=2)  # [N, H, M]
#         ks = ks / torch.norm(ks, p=2)  # [L, H, M]
#         N = qs.shape[0]
#
#         # numerator
#         kvs = torch.einsum("lhm,lhd->hmd", ks, vs)
#         attention_num = torch.einsum("nhm,hmd->nhd", qs, kvs)  # [N, H, D]
#         attention_num += N * vs
#
#         # denominator
#         all_ones = torch.ones([ks.shape[0]]).to(ks.device)
#         ks_sum = torch.einsum("lhm,l->hm", ks, all_ones)
#         attention_normalizer = torch.einsum("nhm,hm->nh", qs, ks_sum)  # [N, H]
#
#         # attentive aggregated results
#         attention_normalizer = torch.unsqueeze(
#             attention_normalizer, len(attention_normalizer.shape))  # [N, H, 1]
#         attention_normalizer += torch.ones_like(attention_normalizer) * N
#         attn_output = attention_num / attention_normalizer  # [N, H, D]
#
#         # compute attention for visualization if needed
#         if output_attn:
#             attention = torch.einsum("nhm,lhm->nlh", qs, ks).mean(dim=-1)  # [N, N]
#             normalizer = attention_normalizer.squeeze(dim=-1).mean(dim=-1, keepdims=True)  # [N,1]
#             attention = attention / normalizer
#
#         final_output = attn_output.mean(dim=1)
#
#         if output_attn:
#             return final_output, attention
#         else:
#             return final_output
#
#
# # class TransConv(nn.Module):
# #     def __init__(self, in_channels, hidden_channels, num_layers=2, num_heads=1,
# #                  dropout=0.2, use_bn=True, use_residual=True, use_weight=True, use_act=True):
# #         super().__init__()
# #
# #         self.convs = nn.ModuleList()
# #         self.fcs = nn.ModuleList()
# #         self.fcs.append(nn.Linear(in_channels, hidden_channels))
# #         self.bns = nn.ModuleList()
# #         self.bns.append(nn.LayerNorm(hidden_channels))
# #         for i in range(num_layers):
# #             self.convs.append(
# #                 DIFFormerConv(hidden_channels, hidden_channels, num_heads=num_heads, kernel='simple', use_graph=False,
# #                               use_weight=use_weight))
# #             # TransConvLayer(hidden_channels, hidden_channels, num_heads=num_heads, use_weight=use_weight))
# #             self.bns.append(nn.LayerNorm(hidden_channels))
# #
# #         self.dropout = dropout
# #         self.activation = F.relu
# #         self.use_bn = use_bn
# #         self.use_residual = use_residual
# #         self.use_act = use_act
# #
# #     def reset_parameters(self):
# #         for conv in self.convs:
# #             conv.reset_parameters()
# #         for bn in self.bns:
# #             bn.reset_parameters()
# #         for fc in self.fcs:
# #             fc.reset_parameters()
# #
# #     def forward(self, x):
# #         layer_ = []
# #
# #         # input MLP layer
# #         x = self.fcs[0](x)
# #         if self.use_bn:
# #             x = self.bns[0](x)
# #         x = self.activation(x)
# #         x = F.dropout(x, p=self.dropout, training=self.training)
# #
# #         # store as residual link
# #         layer_.append(x)
# #
# #         for i, conv in enumerate(self.convs):
# #             # graph convolution with full attention aggregation
# #             x = conv(x, x)
# #             if self.use_residual:
# #                 x = (x + layer_[i]) / 2.
# #             if self.use_bn:
# #                 x = self.bns[i + 1](x)
# #             if self.use_act:
# #                 x = self.activation(x)
# #             x = F.dropout(x, p=self.dropout, training=self.training)
# #             layer_.append(x)
# #
# #         return x
# #
# #     def get_attentions(self, x):
# #         layer_, attentions = [], []
# #         x = self.fcs[0](x)
# #         if self.use_bn:
# #             x = self.bns[0](x)
# #         x = self.activation(x)
# #         layer_.append(x)
# #         for i, conv in enumerate(self.convs):
# #             x, attn = conv(x, x, output_attn=True)
# #             attentions.append(attn)
# #             if self.use_residual:
# #                 x = (x + layer_[i]) / 2.
# #             if self.use_bn:
# #                 x = self.bns[i + 1](x)
# #             if self.use_act:
# #                 x = self.activation(x)
# #             layer_.append(x)
# #         return torch.stack(attentions, dim=0)  # [layer num, N, N]
#
#
# # 定义一个使用 Transformer 自注意力机制的模块，添加输入投影层
# class TransformerAttention(nn.Module):
#     def __init__(self, input_dim, embed_dim, num_heads):
#         super(TransformerAttention, self).__init__()
#         self.input_proj = nn.Linear(input_dim, embed_dim)  # 输入投影层
#         self.attention = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads)
#         # 可选：添加前馈网络
#         self.feed_forward = nn.Sequential(
#             nn.Linear(embed_dim, 400),
#             nn.ReLU(),
#             nn.Linear(400, embed_dim)
#         )
#
#     def forward(self, x):
#         # x 的形状: (batch_size, seq_len, input_dim)
#         x = self.input_proj(x)  # 投影到固定的 embed_dim
#         x = x.permute(1, 0, 2)  # (seq_len, batch_size, embed_dim)
#
#         # 自注意力机制
#         attn_output, attn_weights = self.attention(x, x, x)
#
#         # 可选：通过前馈网络
#         # attn_output = self.feed_forward(attn_output)
#
#         # 降维：对 seq_len 维度进行平均
#         context = attn_output.mean(dim=0)  # (batch_size, embed_dim)
#
#         return context, attn_weights
#
# import torch
# import torch.nn.functional as F
# from torch_geometric.nn import GCNConv, global_mean_pool, global_max_pool
#
#
#
# class GCN_TME(torch.nn.Module):
#     def __init__(self, in_channels, hidden_channels, out_channels, graph_weight=0.8):
#         super(GCN_TME, self).__init__()
#         self.graph_weight = graph_weight
#         self.conv1 = GCNConv(in_channels, hidden_channels)
#         self.conv2 = GCNConv(hidden_channels, out_channels)
#         # self.fc = torch.nn.Linear(hidden_channels, out_channels)
#         # 全连接层用于分类
#         self.fc1 = torch.nn.Linear(hidden_channels * 2, 8)
#         self.fc2 = torch.nn.Linear(8, out_channels)  # 假设二分类
#         self.ffn_norm2_1 = LayerNorm(in_channels=1, eps=1e-5)
#
#     def forward(self, node_features, edges):
#         x, edge_index = node_features, edges  # data.node, data.edge_index
#         x_r = x
#
#         # 第一层卷积
#         x = self.conv1(x, edge_index)
#         x = F.relu(x)
#         x = F.dropout(x, p=0.2, training=self.training)
#
#         x_r = self.conv1(x_r, edge_index)
#         x_r = F.relu(x_r)
#         x_r = F.dropout(x_r, p=0.2, training=self.training)
#
#         # if self.aggregate == 'add':
#         x = self.graph_weight * x + (1 - self.graph_weight) * x_r
#
#         # 第二层卷积
#         x = self.conv2(x, edge_index)
#         x = F.relu(x)
#         x = self.ffn_norm2_1(x)
#
#         return x  # return F.log_softmax(x, dim=1)
#
#
#
#
# class FixedOutputModel(nn.Module):
#     def __init__(self, input_dim=1, hidden_dim=2048, output_dim=1024):
#         super(FixedOutputModel, self).__init__()
#         self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
#         self.pooling = nn.AdaptiveMaxPool1d(hidden_dim)
#         self.fc = nn.Linear(hidden_dim, output_dim)
#
#     def forward(self, x):
#         # x.shape: (batch_size, seq_len, input_dim)
#         # LSTM
#         # lstm_out, _ = self.lstm(x)
#         # lstm_out.shape: (batch_size, seq_len, hidden_dim)
#
#         # Pooling
#         # 需要调整维度以匹配池化层期望的输入 (batch_size, channels, seq_len)
#         # pooled = self.pooling(lstm_out.transpose(1, 2))
#         pooled = self.pooling(x)
#         # pooled.shape: (batch_size, hidden_dim, 1)
#
#         # Flatten the output for the linear layer
#         flattened = pooled.squeeze(-1)
#         # flattened.shape: (batch_size, hidden_dim)
#
#         # Fully connected layer to ensure the output dimension is fixed at 1024
#         # output = self.fc(flattened)
#         # output.shape: (batch_size, output_dim)
#
#         return flattened  # output
#
#
# class PositionalEncoding(nn.Module):
#     def __init__(self, d_model, max_len=1024):
#         super(PositionalEncoding, self).__init__()
#
#         pe = torch.zeros(max_len, d_model)  # (max_len, d_model)
#         position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # (max_len, 1)
#         div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
#
#         pe[:, 0::2] = torch.sin(position * div_term)  # 偶数维度
#         pe[:, 1::2] = torch.cos(position * div_term)  # 奇数维度
#         pe = pe.unsqueeze(1)  # (max_len, 1, d_model)
#
#         self.register_buffer('pe', pe)
#
#     def forward(self, x):
#         # x: (seq_len, batch_size * num_chunks, embed_dim)
#         x = x + self.pe[:x.size(0), :]
#         return x
#
#
#
# class LowRankLinear(nn.Module):
#     def __init__(self, in_features, out_features, rank):
#         super(LowRankLinear, self).__init__()
#         self.A = nn.Linear(in_features, rank, bias=False)
#         self.B = nn.Linear(rank, out_features, bias=True)
#
#     def forward(self, x):
#         return self.B(self.A(x))
#
#
# class LearnablePositionalEncoding(nn.Module):
#     def __init__(self, d_model, max_len):
#         super(LearnablePositionalEncoding, self).__init__()
#         self.pe = nn.Parameter(torch.randn(max_len, d_model))
#
#     def forward(self, x):
#         # x: (seq_len, batch_size, d_model)
#         seq_len = x.size(0)
#         x = x + self.pe[:seq_len].unsqueeze(1)
#         return x
#
#
# class TransformerFeatureExtractor(nn.Module):
#     def __init__(self, input_dim, embed_dim, num_heads, num_layers, chunk_size, low_rank=64):
#         super(TransformerFeatureExtractor, self).__init__()
#         self.input_dim = input_dim
#         self.embed_dim = embed_dim
#         self.chunk_size = chunk_size
#
#         # 使用低秩线性层进行输入投影
#         self.input_proj = LowRankLinear(input_dim, embed_dim, rank=low_rank)
#
#         # 使用可学习的位置编码
#         self.positional_encoding = LearnablePositionalEncoding(embed_dim, max_len=chunk_size)
#
#         # Transformer 编码器层
#         encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dropout=0.1)
#         self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
#
#         # 池化层
#         self.pooling = nn.AdaptiveAvgPool1d(1)
#
#     def forward(self, x):
#         x = x.unsqueeze(2)
#         # x: (batch_size, seq_len, input_dim)
#         batch_size, seq_len, _ = x.size()
#
#         # 填充使序列长度为 chunk_size 的倍数
#         if seq_len % self.chunk_size != 0:
#             pad_size = self.chunk_size - (seq_len % self.chunk_size)
#             x = F.pad(x.transpose(1, 2), (0, pad_size), "constant", 0).transpose(1, 2)
#             seq_len = x.size(1)
#
#         num_chunks = seq_len // self.chunk_size
#         x = x.view(batch_size * num_chunks, self.chunk_size, self.input_dim)
#         x = self.input_proj(x)  # (batch_size * num_chunks, chunk_size, embed_dim)
#         x = x.transpose(0, 1)  # (chunk_size, batch_size * num_chunks, embed_dim)
#         x = self.positional_encoding(x)
#         x = self.transformer_encoder(x)
#         x = x.transpose(0, 1)  # (batch_size * num_chunks, chunk_size, embed_dim)
#         x = x.transpose(1, 2)  # (batch_size * num_chunks, embed_dim, chunk_size)
#         x = self.pooling(x).squeeze(-1)  # (batch_size * num_chunks, embed_dim)
#         x = x.view(batch_size, num_chunks, self.embed_dim)
#         x = x.mean(dim=1)  # (batch_size, embed_dim)
#         return x
#
#
# class AdaptiveFeatureFusion(nn.Module):
#     def __init__(self, target_dim=1024):
#         super(AdaptiveFeatureFusion, self).__init__()
#         # 定义全连接层将每个特征映射到相同维度
#         self.fc1 = nn.Linear(1024, target_dim)
#         self.fc2 = nn.Linear(2048, target_dim)
#         self.fc3 = nn.Linear(1024, target_dim)
#         self.fc4 = nn.Linear(1024, target_dim)
#         # self.mamba_model1 = Mamba(d_model=1, d_state=256, d_conv=4, expand=2).to("cuda")
#         # self.mamba_model2 = Mamba(d_model=1, d_state=128, d_conv=4, expand=2).to("cuda")
#         # self.mamba_model3 = Mamba(d_model=1, d_state=64, d_conv=4, expand=2).to("cuda")
#         # self.mamba_model4 = Mamba(d_model=1, d_state=64, d_conv=4, expand=2).to("cuda")
#         self.atten = TransformerFeatureExtractor(input_dim=1, embed_dim=4608, num_heads=8, num_layers=1, chunk_size=32)
#         self.fc5 = nn.Linear(4608, target_dim)
#
#     def forward(self, x1, x2, x3, x4):
#         x1 = self.fc1(x1)
#         x2 = self.fc1(x2)
#         concatenated_tensor = torch.cat((x1, x2, x3, x4), dim=1)
#         # 将各特征映射到相同维度
#         # out1 = self.fc1(x1)
#         # out2 = self.fc2(x2)
#         # out3 = self.fc3(x3)
#         # out4 = self.fc4(x4)
#         x1_2 = concatenated_tensor  # .unsqueeze(2)
#         # x1_1 = x1.unsqueeze(1)
#         # out1 = self.mamba_model1(x1_2)
#         out1 = self.atten(x1_2)
#         fused_features = self.fc5(out1)
#         return fused_features
#
#
# class SEBlock(nn.Module):
#     def __init__(self, input_dim, reduction_ratio=16):
#         super(SEBlock, self).__init__()
#         self.fc1 = nn.Linear(input_dim, input_dim // reduction_ratio, bias=False)
#         self.fc2 = nn.Linear(input_dim // reduction_ratio, input_dim, bias=False)
#         self.sigmoid = nn.Sigmoid()
#
#     def forward(self, x):
#         # 全局平均池化
#         # out = torch.mean(x, dim=1, keepdim=True)
#         # 两层全连接层
#         out = self.fc1(x)
#         out = self.fc2(out)
#         # Sigmoid激活获取权重
#         weight = self.sigmoid(out)
#         # 权重与输入特征相乘
#         out = x * weight
#         return out
#
#
# class Classifier(nn.Module):
#     def __init__(self, input_dim, num_classes):
#         super(Classifier, self).__init__()
#         self.fc = nn.Linear(input_dim, num_classes)
#
#     def forward(self, x):
#         return self.fc(x)
#
#
# class CompleteModel(nn.Module):
#     def __init__(self, target_dim=1024, num_classes=10):
#         super(CompleteModel, self).__init__()
#         # 特征融合模块
#         self.fusion = AdaptiveFeatureFusion(target_dim)
#         # 自适应权重模块
#         self.se = SEBlock(target_dim)  # 融合后的维度为4倍的target_dim
#         # 分类器
#         self.classifier = Classifier(target_dim, num_classes)
#
#     def forward(self, x1, x2, x3, x4):
#         # 融合特征
#         fused_features = self.fusion(x1, x2, x3, x4)
#         # 通过自适应模块
#         weighted_features = self.se(fused_features)
#         # 进行分类
#         output = self.classifier(weighted_features)
#         return output
#
#
# from Models.difformer import full_attention_conv
#
#
# class attenN(nn.Module):
#     '''
#     atten N
#     '''
#
#     def __init__(self, in_channels,
#                  out_channels,
#                  num_heads,
#                  kernel='simple',
#                  use_weight=True):
#         super(attenN, self).__init__()
#         self.Wk = nn.Linear(in_channels, out_channels * num_heads)
#         self.Wq = nn.Linear(in_channels, out_channels * num_heads)
#         if use_weight:
#             self.Wv = nn.Linear(in_channels, out_channels * num_heads)
#
#         self.out_channels = out_channels
#         self.num_heads = num_heads
#         self.kernel = kernel
#         # self.use_graph = use_graph
#         self.use_weight = use_weight
#
#     def reset_parameters(self):
#         self.Wk.reset_parameters()
#         self.Wq.reset_parameters()
#         if self.use_weight:
#             self.Wv.reset_parameters()
#
#     def forward(self, query_input, source_input, output_attn=False):
#         # feature transformation
#         query = self.Wq(query_input).reshape(-1, self.num_heads, self.out_channels)
#         key = self.Wk(source_input).reshape(-1, self.num_heads, self.out_channels)
#         if self.use_weight:
#             value = self.Wv(source_input).reshape(-1, self.num_heads, self.out_channels)
#         else:
#             value = source_input.reshape(-1, 1, self.out_channels)
#
#         # compute full attentive aggregation
#         if output_attn:
#             attention_output, attn = full_attention_conv(query, key, value, self.kernel, output_attn)  # [N, H, D]
#         else:
#             attention_output = full_attention_conv(query, key, value, self.kernel)  # [N, H, D]
#
#         # use input graph for gcn conv
#         # if self.use_graph:
#         #     final_output = attention_output + gcn_conv(value, edge_index, edge_weight)
#         # else:
#         final_output = attention_output
#         final_output = final_output.mean(dim=1)
#
#         if output_attn:
#             return final_output, attn
#         else:
#             return final_output
#
#
# def GNN_relu_Block(dim2, dropout=0.1):
#     r"""
#     Multilayer Reception Block w/ Self-Normalization (Linear + ELU + Alpha Dropout)
#     args:
#         dim1 (int): Dimension of input features
#         dim2 (int): Dimension of output features
#         dropout (float): Dropout rate
#     """
#     return nn.Sequential(
#         nn.LeakyReLU(),
#         LayerNorm(dim2),
#         nn.Dropout(p=dropout))
#
# class RMSNorm(nn.Module):
#     def __init__(self, dim: int, eps: float = 1e-6):
#         super().__init__()
#         self.eps = eps
#         self.gamma = nn.Parameter(torch.ones(dim))  # 可学习参数γ
#
#     def _norm(self, x: torch.Tensor):
#         # 计算平方均值的根 (RMS)
#         return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
#
#     def forward(self, x: torch.Tensor):
#         return self.gamma * self._norm(x.float()).type_as(x)
#
#
# # from Models.Gradformer import Gradformer
# from torch_geometric.nn import TransformerConv,GATv2Conv,GCNConv,GATConv,GraphConv,GINEConv,GINConv
# # from Models.deepseek import MLA, MoE, ModelArgs
# from torch.nn import Linear, ReLU, Sequential,ModuleList
# # from Models.grad_conv import GPSConv
# class HybridFeatureExtractor(nn.Module):
#     def __init__(self, seq_len=5120, conv_channels=64, kernel_size=5, pool_size=4,
#                  transformer_dim=128, nhead=8, num_transformer_layers=2, output_dim=128):
#         """
#         Args:
#             seq_len (int): 输入序列长度，这里为5120。
#             conv_channels (int): 卷积层输出通道数。
#             kernel_size (int): 卷积核大小。
#             pool_size (int): 池化窗口大小。
#             transformer_dim (int): Transformer模块的特征维度。
#             nhead (int): Transformer中多头注意力的头数。
#             num_transformer_layers (int): Transformer编码器层数。
#             output_dim (int): 输出特征维度或分类时的类别数。
#         """
#         super(HybridFeatureExtractor, self).__init__()
#         # 将输入视为单通道一维序列，输入形状：(batch_size, 1, seq_len)
#         self.conv = nn.Conv1d(in_channels=1, out_channels=conv_channels, kernel_size=kernel_size,
#                               padding=kernel_size // 2)
#         self.bn = nn.BatchNorm1d(conv_channels, track_running_stats=False)
#         self.pool = nn.MaxPool1d(pool_size)
#         reduced_seq_len = seq_len // pool_size
#
#         # 将卷积输出映射到 Transformer 所需的维度
#         self.proj = nn.Linear(conv_channels, transformer_dim)
#
#         # Transformer编码器：要求输入形状为 (seq_len, batch_size, d_model)
#         encoder_layer = nn.TransformerEncoderLayer(d_model=transformer_dim, nhead=nhead)
#         self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_transformer_layers)
#
#         # 最后全连接层实现降维或分类
#         self.fc = nn.Linear(transformer_dim, output_dim)
#
#     def forward(self, x):
#         """
#         Args:
#             x (torch.Tensor): 输入张量，形状 (batch_size, seq_len)，例如 (batch_size, 5120)
#
#         Returns:
#             torch.Tensor: 输出张量，形状 (batch_size, output_dim)
#         """
#         # 1. 将输入转换为 (batch_size, 1, seq_len)
#         x = x.unsqueeze(1)
#         # 2. 通过1D卷积、BN、ReLU和池化提取局部特征
#         x = self.conv(x)  # (batch_size, conv_channels, seq_len)
#         x = self.bn(x)
#         x = F.relu(x)
#         x = self.pool(x)  # (batch_size, conv_channels, seq_len/pool_size)
#
#         # 3. 转换维度为 (batch_size, reduced_seq_len, conv_channels)
#         x = x.transpose(1, 2)
#         # 4. 使用全连接层将每个时刻的特征映射到 Transformer 维度
#         x = self.proj(x)  # (batch_size, reduced_seq_len, transformer_dim)
#         # 5. Transformer编码器要求输入形状 (seq_len, batch_size, d_model)
#         x = x.transpose(0, 1)  # (reduced_seq_len, batch_size, transformer_dim)
#         x = self.transformer_encoder(x)  # (reduced_seq_len, batch_size, transformer_dim)
#
#         # 6. 全局平均池化：对时间步求平均
#         x = x.mean(dim=0)  # (batch_size, transformer_dim)
#         # 7. 全连接层降维或分类
#         out = self.fc(x)  # (batch_size, output_dim)
#         return out
#
#
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
#
#
# class HybridCNNLSTMExtractor(nn.Module):
#     def __init__(self, seq_len=5120, cnn_channels=64, kernel_size=3, pool_size=2,
#                  lstm_hidden_dim=128, lstm_layers=1, output_dim=128):
#         """
#         Args:
#             seq_len (int): 输入序列长度（例如5120）。
#             cnn_channels (int): CNN 卷积层的输出通道数。
#             kernel_size (int): 卷积核大小。
#             pool_size (int): 池化窗口大小。
#             lstm_hidden_dim (int): LSTM 隐藏层维度。
#             lstm_layers (int): LSTM 层数。
#             output_dim (int): 输出特征维度（或者分类时的类别数）。
#         """
#         super(HybridCNNLSTMExtractor, self).__init__()
#         # 将输入看作单通道一维序列，输入形状：(batch_size, 1, seq_len)
#         self.conv1 = nn.Conv1d(in_channels=1, out_channels=cnn_channels,
#                                kernel_size=kernel_size, padding=kernel_size // 2)
#         self.bn1 = nn.BatchNorm1d(cnn_channels, track_running_stats=False)
#         self.pool = nn.MaxPool1d(pool_size)
#         # 经过池化后序列长度
#         self.reduced_seq_len = seq_len // pool_size
#         self.LeakyReLU = nn.LeakyReLU(negative_slope=5e-2)
#         # 双向 LSTM：输入特征数为 CNN 输出通道数
#         self.lstm = nn.LSTM(input_size=cnn_channels, hidden_size=lstm_hidden_dim,
#                             num_layers=lstm_layers, batch_first=True, bidirectional=True)
#         # 全连接层将 LSTM 的输出映射到目标维度
#         self.fc = nn.Linear(2 * lstm_hidden_dim, output_dim)
#
#     def forward(self, x):
#         """
#         Args:
#             x (torch.Tensor): 输入张量，形状 (batch_size, seq_len)，例如 (1,5120) 或 (batch_size,5120)
#
#         Returns:
#             torch.Tensor: 输出张量，形状 (batch_size, output_dim)
#         """
#         # 1. 将输入转换为 (batch_size, 1, seq_len)
#         x = x.unsqueeze(1)
#         # 2. 卷积层提取局部特征
#         x = self.conv1(x)  # (batch_size, cnn_channels, seq_len)
#         x = self.bn1(x)
#         x = self.LeakyReLU(x)
#         x = self.pool(x)  # (batch_size, cnn_channels, seq_len/pool_size)
#         # 3. 转换形状为 (batch_size, reduced_seq_len, cnn_channels)
#         x = x.transpose(1, 2)
#         # 4. 双向 LSTM 提取全局依赖，输出形状 (batch_size, reduced_seq_len, 2*lstm_hidden_dim)
#         lstm_out, _ = self.lstm(x)
#         # 5. 全局池化：沿时间步取平均
#         pooled = lstm_out.mean(dim=1)  # (batch_size, 2*lstm_hidden_dim)
#         # 6. 全连接层降维到目标维度
#         out = self.fc(pooled)  # (batch_size, output_dim)
#         return out
#
# class ExpertFusionClassifier(nn.Module):
#     def __init__(self, input_dim=128, num_experts=2, hidden_dim=64, num_classes=2):
#         super(ExpertFusionClassifier, self).__init__()
#         # Fusion dimension = input_dim * num_experts when using concatenation
#         self.fusion_dim = input_dim * num_experts
#         self.fc1 = nn.Linear(self.fusion_dim, hidden_dim)
#         self.dropout = nn.Dropout(0.2)
#         self.norm2 = nn.LayerNorm(256)
#         self.fc_out = nn.Linear(hidden_dim, num_classes)
#         self.LeakyReLU = nn.LeakyReLU(negative_slope=5e-2)
#
#     def forward(self, feat1, feat2):
#         # feat1 and feat2 are assumed to be of shape (batch_size, 128)
#         # Fuse by concatenation along the feature dimension
#         fused = torch.cat([feat1, feat2], dim=1)  # (batch_size, 256)
#         fused = self.norm2(fused)
#         x = self.fc1(fused)#self.LeakyReLU(self.fc1(fused))
#         x = self.dropout(x)
#         logits = self.fc_out(x)
#         return logits
#
# from torch_geometric.nn import GCNConv, global_mean_pool
#
# class GNNNet(torch.nn.Module):
#     def __init__(self):
#         super(GNNNet, self).__init__()
#         self.conv1 = SAGEConv(768, 64)  #输入=节点特征维度，16是中间隐藏神经元个数
#         self.RELU1 = GNN_relu_Block(dim2=64, dropout=0.2)
#         self.conv2 = SAGEConv(64, 1) #[25000,1]
#         self.RELU2 = GNN_relu_Block(dim2=1, dropout=0.2)
#     def forward(self, x, edge_index):
#         batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
#         x = self.conv1(x, edge_index)
#         x = self.RELU1(x)
#         x = self.conv2(x, edge_index)
#         x = self.RELU2(x)
#         # x = global_mean_pool(x, batch)
#         return x
#
#
# class MultiScaleNet(nn.Module):
#     def __init__(self):
#         super().__init__()
#         # 三级金字塔结构
#         self.conv3 = nn.Conv1d(1, 2048, kernel_size=3, stride=3)  # 下采样至~3333
#         self.conv5 = nn.Conv1d(1, 512, kernel_size=5, stride=5)  # 下采样至~2000
#         self.conv7 = nn.Conv1d(1, 2048, kernel_size=7, stride=7)  # 下采样至~1428
#         # self.dropout = nn.Dropout(0)
#         self.fusion = nn.Sequential(
#             nn.Linear(4608, 128),
#             nn.ReLU(),
#             nn.Linear(128, 2)
#         )
#
#     def forward(self, x1, x2, x3):
#         x1 = x1.unsqueeze(1)
#         x2 = x2.unsqueeze(1)
#         x3 = x3.unsqueeze(1)
#         x1 = self.conv3(x1).mean(dim=-1)  # [batch,32]
#         x2 = self.conv5(x2).mean(dim=-1)
#         x3 = self.conv7(x3).mean(dim=-1)
#         x4 = torch.cat([x1, x2, x3], dim=1)
#         # x4 = self.dropout(x4)
#         x5 = self.fusion(x4)
#
#         return x4, x5#.unsqueeze(-1)
#
#
#
# class MultiScaletrans(torch.nn.Module):
#     def __init__(self):
#         super(MultiScaletrans, self).__init__()
#         self.atten_1 = TransformerFeatureExtractor(input_dim=1, embed_dim=2048, num_heads=8, num_layers=1, chunk_size=256)  # 1024
#         self.atten_2 = TransformerFeatureExtractor(input_dim=1, embed_dim=512, num_heads=8, num_layers=1, chunk_size=256)
#         # self.atten_3 = nn.AdaptiveMaxPool1d(2048)
#         self.conv7 = nn.Conv1d(1, 2048, kernel_size=7, stride=7)  # 下采样至~1428
#         # self.conv7 = nn.Sequential(
#         #     nn.Conv1d(1, 2048, kernel_size=7, stride=7, padding=0),
#         #     nn.BatchNorm1d(2048),
#         #     nn.ReLU()
#         # )  # 下采样至约1428
#         self.batch1 = LayerNorm(2048)
#         self.batch2 = LayerNorm(512)
#         self.batch3 = LayerNorm(2048)
#         # self.dropout = nn.Dropout(0)
#         self.fusion = nn.Sequential(
#             nn.Linear(4608, 128),
#             # nn.Dropout(0),
#             nn.ReLU(),
#             nn.Linear(128, 2)
#         )
#     def forward(self, x1, x2, x3):
#         # x1 = x1.unsqueeze(1)
#         # x2 = x2.unsqueeze(1)
#         x3 = x3.unsqueeze(1)
#         x1 = self.atten_1(x1)
#         x2 = self.atten_2(x2)
#         x3 = self.conv7(x3).mean(dim=-1)
#         x1 = self.batch1(x1)
#         x2 = self.batch2(x2)
#         x3 = self.batch3(x3)
#         x4 = torch.cat([x1, x2, x3], dim=1)
#         # x4 = self.dropout(x4)
#         x5 = self.fusion(x4)
#         return x4, x5 #.unsqueeze(-1)
#
#
# class SimpleMLP(nn.Module):
#     def __init__(self, input_dim=4608, hidden_dims=[512, 256], num_classes=2):
#         super(SimpleMLP, self).__init__()
#         # 第一层全连接，将4608维投影到hidden_dims[0]维
#         self.fc1 = nn.Linear(input_dim, hidden_dims[0])
#         # 第二层全连接
#         self.fc2 = nn.Linear(hidden_dims[0], hidden_dims[1])
#         # 输出层，全连接映射到类别数
#         self.fc3 = nn.Linear(hidden_dims[1], num_classes)
#
#     def forward(self, x):
#         # x的形状为(batch_size, 4608)
#         x = F.relu(self.fc1(x))  # 第一层+ReLU
#         x = F.relu(self.fc2(x))  # 第二层+ReLU
#         x = self.fc3(x)  # 输出层（不加激活，交由损失函数处理）
#         return x
#
#
# class TransformerFeatureExtractor(nn.Module):
#     def __init__(self, seq_len=4608, input_dim=1, embed_dim=128, num_heads=8, num_layers=6, output_dim=4608):
#         super(TransformerFeatureExtractor, self).__init__()
#         # 将每个标记(原本是标量)先映射到 embed_dim 维空间
#         self.embedding = nn.Linear(input_dim, embed_dim)
#         # 定义 Transformer Encoder 层
#         encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads)
#         self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
#         # 使用全局平均池化将序列信息聚合为一个向量
#         self.pool = nn.AdaptiveAvgPool1d(1)
#         # 最后一个全连接层将聚合后的 embed_dim 转换为目标维度（4608）
#         self.fc = nn.Linear(embed_dim, output_dim)
#
#     def forward(self, x):
#         # 假设输入 x 的形状为 (batch, seq_len)，例如 (1,4608)
#         # 将每个标记扩展一个维度，变为 (batch, seq_len, 1)
#         x = x.unsqueeze(-1)
#         # Transformer 需要的输入形状为 (seq_len, batch, feature_dim)
#         x = x.transpose(0, 1)  # 现在形状为 (seq_len, batch, 1)
#         # 通过 embedding 层，每个标记映射到 embed_dim 维度
#         x = self.embedding(x)  # (seq_len, batch, embed_dim)
#         # 送入 Transformer Encoder
#         x = self.transformer(x)  # (seq_len, batch, embed_dim)
#         # 将 Transformer 输出转换回 (batch, embed_dim, seq_len) 便于池化
#         x = x.transpose(0, 1).transpose(1, 2)  # (batch, embed_dim, seq_len)
#         # 对序列维度做全局平均池化，得到 (batch, embed_dim, 1)
#         x = self.pool(x)
#         # squeeze 掉最后一维，变为 (batch, embed_dim)
#         x = x.squeeze(-1)
#         # 通过全连接层映射到目标特征维度 output_dim (这里为4608)
#         # out = self.fc(x)  # (batch, output_dim)
#         return x #out
#
# class fusion_model_graph(nn.Module):
#     def __init__(self, args, in_channels, hidden_channels, out_channels,
#                  trans_num_layers=1, trans_num_heads=8, trans_dropout=0.2, trans_use_bn=True, trans_use_residual=True,
#                  trans_use_weight=True, trans_use_act=True,
#                  gnn_num_layers=1, gnn_dropout=0.2, gnn_use_weight=True, gnn_use_init=False, gnn_use_bn=True,
#                  gnn_use_residual=True, gnn_use_act=True,
#                  use_graph=True, graph_weight=0.8, aggregate='add'):
#         # global nn
#         super().__init__()
#         self.img_gnn = SAGEConv(in_channels=11, out_channels=1)
#         self.gnn_relu = GNN_relu_Block(dim2=1, dropout=0.2)
#
#         self.img_gnn_256 = GNNNet()
#         self.img_gnn_512 = GNNNet()
#
#         ##特征融合模块
#         self.attention_512 = nn.AdaptiveMaxPool1d(512) #1024,2048 # FixedOutputModel(input_dim=1, hidden_dim=2048, output_dim=256)#TransformerFeatureExtractor(input_dim=1, embed_dim=512, num_heads=8, num_layers=1, chunk_size=256)#TransformerAttention(input_dim=1, embed_dim=800, num_heads=8)
#         self.attention_256 = nn.AdaptiveMaxPool1d(2048)  # FixedOutputModel(input_dim=1, hidden_dim=2048, output_dim=512)#TransformerFeatureExtractor(input_dim=1, embed_dim=1024, num_heads=8, num_layers=1, chunk_size=256)#TransformerAttention(input_dim=1, embed_dim=1200, num_heads=8)
#         self.attention_TME = nn.AdaptiveMaxPool1d(2048)  # FixedOutputModel(input_dim=1, hidden_dim=2048, output_dim=1024)
#         # self.concat1 = MultiScaletrans()
#         # self.concat2 = MultiScaleNet()
#
#         #TransformerFeatureExtractor(input_dim=1, embed_dim=1024, num_heads=8, num_layers=1,chunk_size=128)
#
#         # self.expert1 = HybridFeatureExtractor(seq_len=4608, output_dim=128)
#         self.expert2 = HybridCNNLSTMExtractor(seq_len=4608, output_dim=128)
#         self.atten1 = DIFFormerConv(in_channels=4608, out_channels=128, num_heads=8, kernel='simple', use_graph=False,
#                                     use_weight=True)  # 5120 3072
#         self.atten2 = DIFFormerConv(in_channels=4608, out_channels=128, num_heads=6, kernel='simple', use_graph=False,
#                                     use_weight=True)  # 3072   2048
#         # self.atten2 = TransformerFeatureExtractor(seq_len=4608, input_dim=1, embed_dim=128, num_heads=8, num_layers=6)
#         # self.adapt_module = CompleteModel(target_dim=1024, num_classes=out_channels)
#         self.classifier = ExpertFusionClassifier(input_dim=128, num_experts=2, hidden_dim=128, num_classes=2)
#         self.fc_out1 = nn.Linear(128, 32)
#         self.dropout1 = nn.Dropout(0.2)
#         self.fc_out2 = nn.Linear(32, 2)
#         # self.dropout2 = nn.Dropout(0.2)
#         self.metric = 0
#
#     def forward(self, node_image_path_256_fea, node_image_path_512_fea, edge_index_image_256,
#                 edge_index_image_512, node_features,edges):
#         x_256_d = self.img_gnn_256(node_image_path_256_fea, edge_index_image_256)
#
#         ##get features from 10X
#
#         x_512_d = self.img_gnn_512(node_image_path_512_fea, edge_index_image_512)
#
#         ###graph_transformer处理TME
#         # TME_fea = self.graph_transformer(TME)
#         # TME_fea = self.gcn_tme(node_features, edges)
#         TME_fea = self.img_gnn(node_features, edges)
#         TME_fea = self.gnn_relu(TME_fea)
#
#         x_256_new, x_512_new, TME_fea_new = x_256_d.transpose(0, 1), x_512_d.transpose(0,1), TME_fea.transpose(0, 1)
#         ##EXPERT1
#         x_256_new1 = self.attention_256(x_256_new)
#         x_512_new1 = self.attention_512(x_512_new)
#         TME_fea_new1 = self.attention_TME(TME_fea_new)
#
#         concatenated_features1 = torch.cat([x_256_new1, x_512_new1, TME_fea_new1], dim=1)
#         # concatenated_features1, output1 = self.concat1(x_256_new, x_512_new, TME_fea_new) #torch.cat([x_256_new1, x_512_new1, TME_fea_new1], dim=1)
#         features1 = self.atten1(concatenated_features1, concatenated_features1)#expert1(concatenated_features1)
#         #expert2
#         # concatenated_features2,output2 = self.concat2(x_256_new, x_512_new, TME_fea_new)
#         features2 = self.atten2(concatenated_features1, concatenated_features1)#self.atten2(concatenated_features1, concatenated_features1) #self.expert2(concatenated_features1)#
#         # features1 =0
#         # features2 = 0
#         ##分类器
#         # if 有WSI特征：
#         #     执行下面处理病理模态的专家模型
#         # elif 有影像特征:
#         #     执行影像特征处理的专家模型：
#         # else:
#         #     未发现相关模态
#         # #多模态融合
#         # if
#
#         out = self.classifier(features1, features2)
#         # out = self.dropout1(self.fc_out1(features2))
#         # out = self.fc_out2(out)
#
#         # results_dict = {'logits': out, 'logits1': output1, 'logits2': output2, 'expert1':features1, 'expert2':features2}
#         results_dict = {'logits': out, 'expert1':features1, 'expert2':features2}
#         # results_dict_512 = {'logits': out_512, 'Y_prob': out_512_prob, 'Y_hat': out_512_hat}
#         # results_dict_adapt = {'logits': adapt, 'Y_prob': out_adapt_hat, 'Y_hat': out_adapt_prob}
#
#         return results_dict#, results_dict_512, results_dict_adapt#x_256_d, x_512_d, x_1024_d#
#         # return results_dict_adapt
#
#     def get_attentions(self, x):
#         attns = self.trans_conv.get_attentions(x)  # [layer num, N, N]
#
#         return attns
#
#     def reset_parameters(self):
#         self.trans_conv.reset_parameters()
#         if self.use_graph:
#             self.graph_conv.reset_parameters()
#



import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, LayerNorm




class FeatureAligner(nn.Module):
    """通过MLP将异构特征映射到统一的隐空间"""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim)
        )

    def forward(self, x):
        return self.proj(x)


def GNN_relu_Block(dim2, dropout=0.1):
    r"""
    Multilayer Reception Block w/ Self-Normalization (Linear + ELU + Alpha Dropout)
    args:
        dim1 (int): Dimension of input features
        dim2 (int): Dimension of output features
        dropout (float): Dropout rate
    """
    return nn.Sequential(
        nn.LeakyReLU(),
        LayerNorm(dim2),
        nn.Dropout(p=dropout))

class ABMILPooling(nn.Module):
    """基于注意力的多实例学习池化层 (Attention-based MIL)"""

    def __init__(self, dim):
        super().__init__()
        self.attention_v = nn.Sequential(nn.Linear(dim, 128), nn.Tanh())
        self.attention_u = nn.Sequential(nn.Linear(dim, 128), nn.Sigmoid())
        self.attention_weights = nn.Linear(128, 1)

    def forward(self, x):
        # x shape: [Batch, Seq_len, Dim]
        a_v = self.attention_v(x)
        a_u = self.attention_u(x)
        a = self.attention_weights(a_v * a_u)  # [B, N, 1]
        a = torch.transpose(a, 1, 2)  # [B, 1, N]
        a = F.softmax(a, dim=-1)
        m = torch.bmm(a, x)  # [B, 1, Dim]
        return m.squeeze(1), a  # 返回幻灯片级别特征和注意力权重

class MambaFeatureExtractor(nn.Module):
    def __init__(self, in_dim, embed_dim):
        super().__init__()
        # 使用线性层模拟状态空间投影，实际可替换为专业的 mamba-ssm 库
        self.proj = nn.Linear(in_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)
        self.conv = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim)
        self.act = nn.SiLU()

    def forward(self, x):
        # x: [B, n, 1536]
        x = self.proj(x)
        x_res = x
        x = x.transpose(1, 2)
        x = self.act(self.conv(x))
        x = x.transpose(1, 2)
        return self.norm(x + x_res)

# --- 2. 10x 分支创新：门控注意力过滤 (Gated Context Filtering) ---
class GatedContextExtractor(nn.Module):
    def __init__(self, in_dim, embed_dim):
        super().__init__()
        self.proj = nn.Linear(in_dim, embed_dim)
        self.gate = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.Sigmoid()
        )
        self.value = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        # x: [B, m, 768]
        x = self.proj(x)
        g = self.gate(x)  # 学习哪些宏观区域值得关注
        v = self.value(x)
        return g * v      # 动态加权宏观特征

class MultiScaleFusionModel(nn.Module):
    def __init__(self, dim_10x=768, dim_20x=1536, dim_cell=13, hidden_dim=512, num_classes=2):
        super().__init__()

        # 1. 维度对齐层
        self.align_10x = GatedContextExtractor(768, 1)
        self.align_20x = GatedContextExtractor(1536, 1)
        # self.align_cell = FeatureAligner(dim_cell, hidden_dim)
        self.img_gnn = SAGEConv(in_channels=11, out_channels=1)
        self.gnn_relu = GNN_relu_Block(dim2=1, dropout=0.3)
        self.attention_TME = nn.AdaptiveMaxPool1d(256)
        # 2. 跨尺度注意力层 (Cross-Attention)
        self.concat = nn.AdaptiveMaxPool1d(512)
        self.cross_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=8, batch_first=True)

        self.norm = nn.LayerNorm(hidden_dim)

        # # 3. MIL池化与分类器 (用于预测治疗响应等任务)
        # self.pool = ABMILPooling(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, feat_10x, feat_20x, feat_cell, edge):
        # 输入维度:
        # feat_10x: [B, m, 768]
        # feat_20x: [B, n, 1536]
        # feat_cell: [B, i, 13]

        # 将所有特征对齐到 hidden_dim (512)
        h_10x = self.align_10x(feat_10x.unsqueeze(0))
        h_20x = self.align_20x(feat_20x.unsqueeze(0))
        # h_cell = self.align_cell(feat_cell)
        h_cell = self.img_gnn(feat_cell, edge)
        h_cell = self.gnn_relu(h_cell)
        h_cell = self.attention_TME(h_cell.transpose(0, 1))

        h_20x = h_20x.squeeze(2)
        h_10x = h_10x.squeeze(2)
        # 在序列维度上拼接10倍率和细胞特征，作为上下文支撑 [B, m+i, 512]
        context = torch.cat([h_20x, h_10x, h_cell], dim=1)

        context = self.concat(context)
        # 20x 作为 Query，宏观和微观的拼接特征作为 Key/Value 进行注意力计算
        attn_output, _ = self.cross_attn(query=context, key=context, value=context)

        # 残差连接与归一化
        fused_20x = self.norm(attn_output)

        # # 聚合得到切片级别的表征 (Slide-level representation)
        # slide_rep, attention_scores = self.pool(fused_20x)

        # 输出预测 Logits
        logits = self.classifier(fused_20x)

        return logits, h_20x, h_10x



import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


class ImprovedMultiScaleFusionModel(nn.Module):
    def __init__(self, dim_10x=768, dim_20x=1536, dim_cell=11, hidden_dim=512, num_classes=2):
        super().__init__()

        # 1. 特征对齐与位置编码
        self.align_10x = nn.Sequential(nn.Linear(dim_10x, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.align_20x = nn.Sequential(nn.Linear(dim_20x, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())

        # 可学习的位置编码（假设最大 Patch 数量为 4000，可根据实际调整）
        self.pos_enc_10x = nn.Parameter(torch.randn(1, 20000, hidden_dim) * 0.02)
        self.pos_enc_20x = nn.Parameter(torch.randn(1, 20000, hidden_dim) * 0.02)

        # 2. 强化 GNN 分支
        self.gnn1 = SAGEConv(dim_cell, hidden_dim // 2)
        self.gnn2 = SAGEConv(hidden_dim // 2, hidden_dim)
        self.cell_pool = nn.AdaptiveAvgPool1d(1)  # 替代简单的 mean

        # 3. 双向跨尺度注意力 (Co-Attention)
        self.cross_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=8, dropout=0.2, batch_first=True)
        self.norm_attn = nn.LayerNorm(hidden_dim)

        # 4. 门控融合模块 (用于注入 Cell 信息)
        self.cell_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid()
        )
        self.fusion_layer = nn.Linear(hidden_dim, hidden_dim)

        # 5. MIL 池化
        self.pool_10x = ABMILPooling(hidden_dim)
        self.pool_20x = ABMILPooling(hidden_dim)

        # 6. 分类头与辅助分类器
        self.aux_10x = nn.Linear(hidden_dim, num_classes)
        self.aux_20x = nn.Linear(hidden_dim, num_classes)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, feat_10x, feat_20x, feat_cell, edge_index):
        # B=1 假设
        # --- 步骤 1: 对齐与位置注入 ---
        h_10x = self.align_10x(feat_10x).unsqueeze(0)  # [1, m, 512]
        h_20x = self.align_20x(feat_20x).unsqueeze(0)  # [1, n, 512]

        # 注入位置编码 (截取实际长度)
        h_10x = h_10x + self.pos_enc_10x[:, :h_10x.size(1), :]
        h_20x = h_20x + self.pos_enc_20x[:, :h_20x.size(1), :]

        # --- 步骤 2: 细胞特征 (GNN) ---
        c = F.elu(self.gnn1(feat_cell, edge_index))
        c = self.gnn2(c, edge_index)  # [num_nodes, 512]
        c_global = self.cell_pool(c.T.unsqueeze(0)).transpose(1, 2)  # [1, 1, 512]

        # --- 步骤 3: 跨尺度交互 (Residual Co-Attention) ---
        # 20x 引导 10x
        ctx_10x, _ = self.cross_attn(query=h_10x, key=h_20x, value=h_20x)
        h_10x_res = self.norm_attn(h_10x + ctx_10x)

        # 10x 引导 20x
        ctx_20x, _ = self.cross_attn(query=h_20x, key=h_10x, value=h_10x)
        h_20x_res = self.norm_attn(h_20x + ctx_20x)

        # --- 步骤 4: 门控 Cell 信息注入 ---
        # 以 20x 为例，计算 Cell 信息对每个 Patch 的权重
        gate_20x = self.cell_gate(torch.cat([h_20x_res, c_global.expand(-1, h_20x_res.size(1), -1)], dim=-1))
        fused_20x = h_20x_res + gate_20x * c_global

        gate_10x = self.cell_gate(torch.cat([h_10x_res, c_global.expand(-1, h_10x_res.size(1), -1)], dim=-1))
        fused_10x = h_10x_res + gate_10x * c_global

        # --- 步骤 5: MIL 聚合 ---
        slide_10x, attn_10 = self.pool_10x(fused_10x)
        slide_20x, attn_20 = self.pool_20x(fused_20x)

        # --- 步骤 6: 输出与辅助预测 ---
        logits_main = self.classifier(torch.cat([slide_10x, slide_20x], dim=-1))
        logits_10x = self.aux_10x(slide_10x)
        logits_20x = self.aux_20x(slide_20x)

        # 训练阶段建议返回辅助 logits 以计算 Loss:
        # Total_Loss = L_main + 0.3 * L_10x + 0.3 * L_20x
        return logits_main, logits_10x, logits_20x, attn_10, attn_20


# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import math
# from torch_geometric.nn import GATv2Conv, GlobalAttention
#
#
# # 1. 隐式二维位置编码发生器 (CPE)
# # 针对病理 WSI 的 Patch 序列，通过深度可分离卷积在隐空间捕捉局部二维位置关系
# class PositionalEncodingGenerator(nn.Module):
#     def __init__(self, dim=512):
#         super().__init__()
#         self.proj = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)
#
#     def forward(self, x):
#         # x shape: [B, L, C]
#         B, L, C = x.shape
#         # 将一维序列自适应映射到二维网格
#         H = int(math.ceil(math.sqrt(L)))
#         W = H
#         pad_size = H * W - L
#         if pad_size > 0:
#             x = F.pad(x, (0, 0, 0, pad_size))
#
#         x_2d = x.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()
#         x_2d = self.proj(x_2d)  # 核心：通过 3x3 卷积注入局部空间信息
#         x_out = x_2d.permute(0, 2, 3, 1).contiguous().view(B, H * W, C)
#
#         return x_out[:, :L, :]  # 截断回真实长度
#
#
# # 2. 注意力池化模块 (ABMIL)
# class ABMILPooling(nn.Module):
#     def __init__(self, hidden_dim):
#         super().__init__()
#         self.attention = nn.Sequential(
#             nn.Linear(hidden_dim, hidden_dim // 2),
#             nn.Tanh(),
#             nn.Linear(hidden_dim // 2, 1)
#         )
#
#     def forward(self, x):
#         # x shape: [B, L, C]
#         A = self.attention(x)  # [B, L, 1]
#         A = F.softmax(A, dim=1)
#         M = torch.sum(A * x, dim=1)  # [B, C]
#         return M, A
#
#
# # 3. 完整的多尺度融合模型
# class ImprovedMultiScaleFusionModel(nn.Module):
#     def __init__(self, dim_10x=768, dim_20x=1536, dim_cell=11, hidden_dim=512, num_classes=2):
#         super().__init__()
#
#         # --- 第一部分：特征对齐与空间建模 ---
#         self.align_10x = nn.Sequential(nn.Linear(dim_10x, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
#         self.align_20x = nn.Sequential(nn.Linear(dim_20x, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
#
#         self.pos_enc_10x = PositionalEncodingGenerator(hidden_dim)
#         self.pos_enc_20x = PositionalEncodingGenerator(hidden_dim)
#
#         # --- 第二部分：细胞图分支 (升级为 GATv2 + 全局注意力池化) ---
#
#         self.gnn1 = GATv2Conv(dim_cell, hidden_dim // 4, heads=4, concat=True)
#         self.gnn2 = GATv2Conv(hidden_dim, hidden_dim, heads=1, concat=False)
#
#         # 使用学习到的注意力权重来聚合全图细胞特征，而非简单的均值
#         gate_nn = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.Tanh(), nn.Linear(hidden_dim // 2, 1))
#         self.cell_pool = GlobalAttention(gate_nn=gate_nn)
#
#         # --- 第三部分：跨尺度协同注意力 (Co-Attention) ---
#         self.cross_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=8, dropout=0.2, batch_first=True)
#         self.norm_10x = nn.LayerNorm(hidden_dim)
#         self.norm_20x = nn.LayerNorm(hidden_dim)
#
#         # --- 第四部分：信息注入与聚合 ---
#         self.cell_gate = nn.Sequential(
#             nn.Linear(hidden_dim * 2, hidden_dim),
#             nn.Sigmoid()
#         )
#
#         self.pool_10x = ABMILPooling(hidden_dim)
#         self.pool_20x = ABMILPooling(hidden_dim)
#
#         # --- 第五部分：分类头 ---
#         self.aux_10x = nn.Linear(hidden_dim, num_classes)
#         self.aux_20x = nn.Linear(hidden_dim, num_classes)
#         self.classifier = nn.Sequential(
#             nn.Linear(hidden_dim * 2, hidden_dim),
#             nn.LayerNorm(hidden_dim),  # 替换为 LayerNorm
#             nn.ReLU(),
#             nn.Dropout(0.4),
#             nn.Linear(hidden_dim, num_classes)
#         )
#
#     def forward(self, feat_10x, feat_20x, feat_cell, edge_index):
#         # 1. 对齐与位置注入
#         h_10x = self.align_10x(feat_10x).unsqueeze(0)
#         h_20x = self.align_20x(feat_20x).unsqueeze(0)
#         h_10x = h_10x + self.pos_enc_10x(h_10x)
#         h_20x = h_20x + self.pos_enc_20x(h_20x)
#
#         # 2. 细胞图特征提取
#         c = F.elu(self.gnn1(feat_cell, edge_index))
#         c = F.elu(self.gnn2(c, edge_index))
#         batch_idx = torch.zeros(c.size(0), dtype=torch.long, device=c.device)
#         c_global = self.cell_pool(c, batch_idx).unsqueeze(1)  # [1, 1, 512]
#
#         # 3. 跨尺度交互
#         # 20x 指导 10x 寻找关注点
#         ctx_10x, _ = self.cross_attn(query=h_10x, key=h_20x, value=h_20x)
#         h_10x = self.norm_10x(h_10x + ctx_10x)
#
#         # 10x 指导 20x 细化特征
#         ctx_20x, _ = self.cross_attn(query=h_20x, key=h_10x, value=h_10x)
#         h_20x = self.norm_20x(h_20x + ctx_20x)
#
#         # 4. 门控细胞注入 (TME 注入)
#         gate_10x = self.cell_gate(torch.cat([h_10x, c_global.expand(-1, h_10x.size(1), -1)], dim=-1))
#         fused_10x = h_10x + gate_10x * c_global
#
#         gate_20x = self.cell_gate(torch.cat([h_20x, c_global.expand(-1, h_20x.size(1), -1)], dim=-1))
#         fused_20x = h_20x + gate_20x * c_global
#
#         # 5. MIL 聚合
#         slide_10x, attn_10 = self.pool_10x(fused_10x)
#         slide_20x, attn_20 = self.pool_20x(fused_20x)
#
#         # 6. 多任务输出
#         logits_main = self.classifier(torch.cat([slide_10x, slide_20x], dim=-1))
#         logits_10x = self.aux_10x(slide_10x)
#         logits_20x = self.aux_20x(slide_20x)
#
#         return logits_main, logits_10x, logits_20x, attn_10, attn_20



