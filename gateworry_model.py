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
        self.parallel_layers = getattr(args, 'parallel_layers', args.layers)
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
                behavior: GraphEncoder(self.parallel_layers[index], self.embedding_size, self.node_dropout)
                for index, behavior in enumerate(self.behaviors)
            })
        # ===== Parallel Projection（并联分支 x_p 上的线性残差，非 all_S 的 P→Z）=====
        self.use_parallel_projection = args.use_parallel_projection
        if self.use_parallel and self.use_parallel_projection:
            self.parallel_transform = nn.ModuleDict({
                b: nn.Linear(self.embedding_size, self.embedding_size, bias=False)
                for b in self.behaviors
            })

        # GCN 主干与并联分支混合（主干 + alpha * 并联），对应 main: --alpha
        self.alpha = args.alpha
        self.omega = args.omega#投影强度
        self.pa_pro_w = args.pa_pro_w#并联投影强度

        # PDF: L = L_main + loss_alpha·L_par + beta·L_uni + reg_weight·‖Θ‖²（与 main 参数名一致）
        self.loss_alpha = args.loss_alpha
        self.loss_beta = args.beta
        self.use_unique_aux = args.use_unique_aux

        self.reg_weight = args.reg_weight
        self.bpr_loss = BPRLoss()
        self.emb_loss = EmbLoss()

        self.model_path = args.model_path
        self.check_point = args.check_point
        self.if_load_model = args.if_load_model

        self.storage_all_embeddings = None

        # 门控（main: --use_gate）
        self.use_gate = args.use_gate
        self.tau = args.gate_tau
        # main: --use_gate_s_proj；True=PDF 的 Project(P→Z)；False=门控侧 S 直接用并联 P^k
        self.use_gate_s_proj = args.use_gate_s_proj
        if self.use_gate:
            self.gate_W1 = nn.ModuleDict()
            self.gate_W2 = nn.ModuleDict()
            self.gate_W3 = nn.ModuleDict()
            for b in self.behaviors:
                self.gate_W1[b] = nn.Linear(self.embedding_size, self.embedding_size)
                self.gate_W2[b] = nn.Linear(self.embedding_size, 2)
                self.gate_W3[b] = nn.Linear(self.embedding_size, self.embedding_size)
        else:
            self.gate_W1 = self.gate_W2 = self.gate_W3 = None

        self._last_all_Z = None
        self._last_all_S = None
        self._last_all_P = None
        self._gated_user_embedding = None
        self._gated_item_embedding = None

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

    def fuse_with_gate(self, all_Z, all_S):
        """
        PDF Final Aggregation:
          h^k = σ(W1 Z^k + b1), m^k = softmax(W2 h^k / τ), g^k = m^k[1]
          ē^k = σ(W3 S^k + b3)
          e = Σ_k ( h^k + g^k ⊙ ē^k )
        S^k 来源由 use_gate_s_proj 控制：True 为 PDF 的 Project(P→Z)；False 为并联 P^k（见 gcn_propagate）。
        并联关闭时 S^k=0，增强项应关闭（与并联分支不参与训练一致）。
        """
        final_user = 0
        final_item = 0
        for behavior in self.behaviors:
            Zk = all_Z[behavior]
            Sk = all_S[behavior]
            user_Z, item_Z = torch.split(Zk, [self.n_users + 1, self.n_items + 1])
            user_S, item_S = torch.split(Sk, [self.n_users + 1, self.n_items + 1])

            hk_user = torch.sigmoid(self.gate_W1[behavior](user_Z))
            hk_item = torch.sigmoid(self.gate_W1[behavior](item_Z))
            user_out = hk_user
            item_out = hk_item

            if self.use_parallel and self.use_gate:
                mk_user = F.softmax(self.gate_W2[behavior](hk_user) / self.tau, dim=1)
                g_user = mk_user[:, 1:2]
                mk_item = F.softmax(self.gate_W2[behavior](hk_item) / self.tau, dim=1)
                g_item = mk_item[:, 1:2]
                ebar_user = torch.sigmoid(self.gate_W3[behavior](user_S))
                ebar_item = torch.sigmoid(self.gate_W3[behavior](item_S))
                user_out = hk_user + g_user * ebar_user
                item_out = hk_item + g_item * ebar_item

            final_user = final_user + user_out
            final_item = final_item + item_out
        return final_user, final_item

    def _zero_aux(self):
        return torch.zeros((), device=self.user_embedding.weight.device)

    def _main_loss(self, batch_data, all_embeddings):
        """
        PDF: L_main = -mean ln σ(ŷ_ui - ŷ_uj),  ŷ_ui = e_u^T e_v。
        use_gate=True 时用 Final Aggregation 后的 e（对目标行为 batch 监督一次，与 maybe_CRGCN 一致）。
        use_gate=False 时对各行为累积表示分别 BPR（与 old_CRGCN 一致）。
        """
        if self.use_gate:
            user_e = self._gated_user_embedding
            item_e = self._gated_item_embedding
            data = batch_data[:, -1]
            users = data[:, 0].long()
            items = data[:, 1:].long()
            user_feature = user_e[users.view(-1, 1)].expand(-1, items.shape[1], -1)
            item_feature = item_e[items]
            scores = torch.sum(user_feature * item_feature, dim=2)
            return self.bpr_loss(scores[:, 0], scores[:, 1])
        total_loss = 0
        for index, behavior in enumerate(self.behaviors):
            data = batch_data[:, index]
            users = data[:, 0].long()
            items = data[:, 1:].long()
            user_all_embedding, item_all_embedding = torch.split(
                all_embeddings[behavior], [self.n_users + 1, self.n_items + 1])
            user_feature = user_all_embedding[users.view(-1, 1)].expand(-1, items.shape[1], -1)
            item_feature = item_all_embedding[items]
            scores = torch.sum(user_feature * item_feature, dim=2)
            total_loss = total_loss + self.bpr_loss(scores[:, 0], scores[:, 1])
        return total_loss

    def _parallel_aux_loss(self, batch_data):
        """PDF L_par：并联分支 P^k 上的 BPR；并联关闭时系数项为 0。"""
        if not self.use_parallel:
            return self._zero_aux()
        K = len(self.behaviors)
        L_par = self._zero_aux()
        for i, behavior in enumerate(self.behaviors):
            emb = self._last_all_P[behavior]
            if emb is None:
                continue
            user_emb, item_emb = torch.split(
                emb, [self.n_users + 1, self.n_items + 1])
            data = batch_data[:, i]
            users = data[:, 0].long()
            items = data[:, 1:].long()
            user_feature = user_emb[users.view(-1, 1)].expand(-1, items.shape[1], -1)
            item_feature = item_emb[items]
            scores = torch.sum(user_feature * item_feature, dim=2)
            L_par = L_par + (1.0 / K) * self.bpr_loss(scores[:, 0], scores[:, 1])
        return L_par

    def _unique_aux_loss(self, batch_data):
        """PDF L_uni：辅助行为与目标行为表示差分上的 BPR；关闭 use_unique_aux 时不参与。"""
        if not self.use_unique_aux or len(self.behaviors) <= 1:
            return self._zero_aux()
        target_behavior = self.behaviors[-1]
        target_Z = self._last_all_Z[target_behavior]
        user_tar, item_tar = torch.split(
            target_Z, [self.n_users + 1, self.n_items + 1])
        scale = 1.0 / (len(self.behaviors) - 1)
        L_uni = self._zero_aux()
        for i, behavior in enumerate(self.behaviors[:-1]):
            aux_Z = self._last_all_Z[behavior]
            user_aux, item_aux = torch.split(
                aux_Z, [self.n_users + 1, self.n_items + 1])
            user_diff = user_aux - user_tar
            item_diff = item_aux - item_tar
            data = batch_data[:, i]
            users = data[:, 0].long()
            items = data[:, 1:].long()
            user_feature = user_diff[users.view(-1, 1)].expand(-1, items.shape[1], -1)
            item_feature = item_diff[items]
            scores = torch.sum(user_feature * item_feature, dim=2)
            L_uni = L_uni + scale * self.bpr_loss(scores[:, 0], scores[:, 1])
        return L_uni

    def get_gated_embeddings(self):
        """门控聚合后的全图用户/物品向量（需 use_gate=True 且已 gcn_propagate）。"""
        if not self.use_gate:
            raise RuntimeError('Gate is disabled (use_gate=False).')
        if self._gated_user_embedding is None:
            raise RuntimeError('Call gcn_propagate() first.')
        return self._gated_user_embedding, self._gated_item_embedding

    def gcn_propagate(self):
        all_embeddings = {}
        all_Z = {}
        all_S = {}
        all_P = {}

        total_embeddings = torch.cat(
            [self.user_embedding.weight, self.item_embedding.weight], dim=0
        )

        for behavior in self.behaviors:
            indices = self.edge_index[behavior].to(self.device)

            x0 = total_embeddings

            # ===== 主干 GCN（并联关：整条 forward，与 GraphEncoder 基底完全一致）=====
            final_x_p = None
            if self.use_parallel:
                cascade_enc = self.Graph_encoder[behavior]
                parallel_enc = self.parallel_encoder[behavior]
                x_c, x_p = x0, x0
                for i in range(len(cascade_enc.gnn_layers)):
                    x_c = cascade_enc.gnn_layers[i](x=x_c, edge_index=indices)
                    x_p = parallel_enc.gnn_layers[i](x=x_p, edge_index=indices)
                    x_p = F.normalize(x_p, dim=-1)
                    # 【已实现的并联侧线性投影】与 PDF 中 S=Project(P→Z) 不同：此处对每层并联特征 x_p 做可选 Linear 残差（use_parallel_projection）
                    if self.use_parallel_projection:
                        projected = self.parallel_transform[behavior](x_p)
                        x_p = x_p + self.pa_pro_w * projected
                        x_p = F.normalize(x_p, dim=-1)
                    x_c = x_c + self.alpha * x_p
                cascade_out = F.normalize(x_c, dim=-1)
                final_x_p = F.normalize(x_p, dim=-1)
            else:
                cascade_out = self.Graph_encoder[behavior](x0, indices)
                cascade_out = F.normalize(cascade_out, dim=-1)

            # ===== transform（与基底一致：仅当 use_transform 开启）=====
            if self.use_transform:
                transformed = self.transform[behavior](cascade_out)
                cascade_out = cascade_out + self.omega * transformed

            layer_embeddings = F.normalize(cascade_out, dim=-1)

            # Z^k,*：级联侧表示，供门控 / L_uni
            all_Z[behavior] = layer_embeddings
            if self.use_parallel and final_x_p is not None:
                all_P[behavior] = final_x_p
            else:
                all_P[behavior] = None

            if self.use_gate:
                if self.use_parallel and final_x_p is not None:
                    if self.use_gate_s_proj:
                        # PDF: S_{k,*} = Project(P_{k,*} → Z_{k,*}) = ((P·Z)/||Z||²) Z
                        dot = torch.sum(final_x_p * layer_embeddings, dim=1, keepdim=True)
                        norm_sq = torch.sum(layer_embeddings * layer_embeddings, dim=1, keepdim=True) + 1e-8
                        all_S[behavior] = (dot / norm_sq) * layer_embeddings
                    else:
                        # 不做 P→Z 投影，门控增强项中的 S 直接使用并联分支输出 P^k（final_x_p，可能已含 parallel_transform）
                        all_S[behavior] = final_x_p
                else:
                    all_S[behavior] = torch.zeros_like(layer_embeddings)

            # ===== 残差（与 old_CRGCN 一致：行为级累积）=====
            total_embeddings = total_embeddings + layer_embeddings

            all_embeddings[behavior] = total_embeddings

        self._last_all_Z = all_Z
        self._last_all_S = all_S if self.use_gate else None
        self._last_all_P = all_P

        if self.use_gate:
            self._gated_user_embedding, self._gated_item_embedding = self.fuse_with_gate(all_Z, all_S)
        else:
            self._gated_user_embedding = None
            self._gated_item_embedding = None

        return all_embeddings
    # 原版的CRGCN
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
""" 改版的CRGCN
    def forward(self, batch_data):
        self.storage_all_embeddings = None

        all_embeddings = self.gcn_propagate()

        # PDF: L = L_main + α L_par + β L_uni + γ‖Θ‖²
        main_loss = self._main_loss(batch_data, all_embeddings)
        L_par = self._parallel_aux_loss(batch_data)
        L_uni = self._unique_aux_loss(batch_data)
        reg = self.reg_weight * self.emb_loss(
            self.user_embedding.weight, self.item_embedding.weight)

        return main_loss + self.loss_alpha * L_par + self.loss_beta * L_uni + reg

    def full_predict(self, users):
        # PDF: ŷ_ui = e_u^T e_v；use_gate 时 e 为 Final Aggregation，否则为最后一级行为的累积表示（与 old_CRGCN 一致）
        if self.storage_all_embeddings is None:
            self.storage_all_embeddings = self.gcn_propagate()

        if self.use_gate:
            user_e = self._gated_user_embedding
            item_e = self._gated_item_embedding
            user_emb = user_e[users.long()]
            scores = torch.matmul(user_emb, item_e.transpose(0, 1))
            return scores

        user_embedding, item_embedding = torch.split(
            self.storage_all_embeddings[self.behaviors[-1]],
            [self.n_users + 1, self.n_items + 1])
        user_emb = user_embedding[users.long()]
        scores = torch.matmul(user_emb, item_embedding.transpose(0, 1))
        return scores
"""