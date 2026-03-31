#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @File  : model.py
# @Author: yanms
# @Date  : 2021/11/1 16:16
# @Desc  : CRGCN
import os.path

import torch
import torch.nn as nn
import torch.nn.functional as F

from data_set import DataSet
from gcn_conv import GCNConv
from utils import BPRLoss, EmbLoss


class GraphEncoder(nn.Module):
    def __init__(self, layers, hidden_dim, dropout):
        super(GraphEncoder, self).__init__()
        self.gnn_layers = nn.ModuleList(
            [GCNConv(hidden_dim, hidden_dim, add_self_loops=False, cached=False) for i in range(layers)])
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, edge_index):

        for i in range(len(self.gnn_layers)):
            x = self.gnn_layers[i](x=x, edge_index=edge_index)
            #x = self.dropout(x)
        return x


class CRGCN(nn.Module):
    def __init__(self, args, dataset: DataSet):
        super(CRGCN, self).__init__()

        self.device = args.device
        self.layers = args.layers
        self.node_dropout = args.node_dropout
        self.message_dropout = nn.Dropout(p=args.message_dropout)
        self.n_users = dataset.user_count
        self.n_items = dataset.item_count
        self.edge_index = dataset.edge_index
        self.behaviors = args.behaviors
        self.embedding_size = args.embedding_size
        self.user_embedding = nn.Embedding(self.n_users + 1, self.embedding_size, padding_idx=0)
        self.item_embedding = nn.Embedding(self.n_items + 1, self.embedding_size, padding_idx=0)
        self.Graph_encoder = nn.ModuleDict({
            behavior: GraphEncoder(self.layers[index], self.embedding_size, self.node_dropout) for index, behavior in enumerate(self.behaviors)
        })

        # ===== Matrix Transform（新增）=====
        self.use_transform = args.use_transform  # 新开关
        if self.use_transform:
            self.transform = nn.ModuleDict({
            b: nn.Linear(self.embedding_size, self.embedding_size, bias=False)
                for b in self.behaviors
            })
        #===============================================#
        # ===== Parallel GCN =====
        self.use_parallel = args.use_parallel_gcn

        if self.use_parallel:
            self.parallel_encoder = nn.ModuleDict({
                behavior: GraphEncoder(self.layers[index], self.embedding_size, self.node_dropout)
                for index, behavior in enumerate(self.behaviors)
            })
        # ===== Parallel Projection =====
        self.use_parallel_projection = args.use_parallel_projection
        if self.use_parallel and self.use_parallel_projection:
            self.parallel_transform = nn.ModuleDict({
                b: nn.Linear(self.embedding_size, self.embedding_size, bias=False)
                for b in self.behaviors
            })

        #loss函数参数
        self.alpha = args.alpha#并联权重
        self.beta = args.beta#门控权重参数
        self.omega = args.omega   # transform权重
        self.pa_pro_w =args.pa_pro_w #并行投影强度控制

        self.reg_weight = args.reg_weight
        self.bpr_loss = BPRLoss()
        self.emb_loss = EmbLoss()

        self.model_path = args.model_path
        self.check_point = args.check_point
        self.if_load_model = args.if_load_model

        self.storage_all_embeddings = None

        self.apply(self._init_weights)
        if self.use_transform:#矩阵变化
            self._init_transform()
        if self.use_parallel and self.use_parallel_projection:#并行投影初始化
            self._init_parallel_transform()

        self._load_model()

    def _init_weights(self, module):

        if isinstance(module, nn.Embedding):
            nn.init.xavier_uniform_(module.weight.data)
    def _init_transform(self):
        for m in self.transform.values():
            nn.init.xavier_uniform_(m.weight)
            m.weight.data *= 0.1   # ✅ 关键：缩小初始扰动
    def _init_parallel_transform(self):
        for m in self.parallel_transform.values():
            nn.init.xavier_uniform_(m.weight)
            m.weight.data *= 0.1   # 很关键（稳定）

    def _load_model(self):
        if self.if_load_model:
            parameters = torch.load(os.path.join(self.model_path, self.check_point))
            self.load_state_dict(parameters, strict=False)


    def gcn_propagate(self):
        all_embeddings = {}

        total_embeddings = torch.cat(
            [self.user_embedding.weight, self.item_embedding.weight], dim=0
        )

        for behavior in self.behaviors:
            indices = self.edge_index[behavior].to(self.device)

            x0 = total_embeddings

            # ===== 主干 GCN（并联关：整条 forward，与 GraphEncoder 基底完全一致）=====
            if self.use_parallel:
                cascade_enc = self.Graph_encoder[behavior]
                parallel_enc = self.parallel_encoder[behavior]
                x_c, x_p = x0, x0
                for i in range(len(cascade_enc.gnn_layers)):
                    x_c = cascade_enc.gnn_layers[i](x=x_c, edge_index=indices)
                    x_p = parallel_enc.gnn_layers[i](x=x_p, edge_index=indices)
                    x_p = F.normalize(x_p, dim=-1)
                    if self.use_parallel_projection:
                        projected = self.parallel_transform[behavior](x_p)
                        x_p = x_p + self.pa_pro_w * projected
                        x_p = F.normalize(x_p, dim=-1)
                    x_c = x_c + self.alpha * x_p
                cascade_out = F.normalize(x_c, dim=-1)
            else:
                cascade_out = self.Graph_encoder[behavior](x0, indices)
                cascade_out = F.normalize(cascade_out, dim=-1)

            # ===== transform（与基底一致：仅当 use_transform 开启）=====
            if self.use_transform:
                transformed = self.transform[behavior](cascade_out)
                cascade_out = cascade_out + self.omega * transformed

            layer_embeddings = F.normalize(cascade_out, dim=-1)

            # ===== 残差 =====
            total_embeddings = total_embeddings + layer_embeddings

            all_embeddings[behavior] = total_embeddings

        return all_embeddings

    def forward(self, batch_data):
        self.storage_all_embeddings = None

        all_embeddings = self.gcn_propagate()
        total_loss = 0
        for index, behavior in enumerate(self.behaviors):
            data = batch_data[:, index]
            users = data[:, 0].long()
            items = data[:, 1:].long()
            user_all_embedding, item_all_embedding = torch.split(all_embeddings[behavior], [self.n_users + 1, self.n_items + 1])

            user_feature = user_all_embedding[users.view(-1, 1)].expand(-1, items.shape[1], -1)
            item_feature = item_all_embedding[items]
            # user_feature, item_feature = self.message_dropout(user_feature), self.message_dropout(item_feature)

            scores = torch.sum(user_feature * item_feature, dim=2)
            total_loss += self.bpr_loss(scores[:, 0], scores[:, 1])
        total_loss = total_loss + self.reg_weight * self.emb_loss(self.user_embedding.weight, self.item_embedding.weight)

        return total_loss

    def full_predict(self, users):
        if self.storage_all_embeddings is None:
            self.storage_all_embeddings = self.gcn_propagate()

        user_embedding, item_embedding = torch.split(self.storage_all_embeddings[self.behaviors[-1]], [self.n_users + 1, self.n_items + 1])
        user_emb = user_embedding[users.long()]
        scores = torch.matmul(user_emb, item_embedding.transpose(0, 1))
        return scores
