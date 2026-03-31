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


class GraphEncoderLightGCN(nn.Module):
    """
    PDF LightGCN: z^{l+1} = Â z^l + z^l（无特征变换矩阵、无 bias，与常见 LightGCN 一致）。
    Z^{k,*} = Σ_l z_{k,l} 由 forward 返回的层和给出。
    并联 PDF: e^{cas}=Â z^l, e^{par}=Â p^l, p^{col}=((e^{par}·e^{cas})/||e^{cas}||²)e^{cas},
    z^{l+1}=e^{cas}+z^l+p^{col}, p^{l+1}=e^{par}+p^l, P^{k,*}=Σ_l p_{k,l}。
    """

    def __init__(self, layers, hidden_dim):
        super().__init__()
        self.gnn_layers = nn.ModuleList([
            GCNConv(
                hidden_dim, hidden_dim,
                add_self_loops=False, cached=False, bias=False,
            )
            for _ in range(layers)
        ])

    def forward_cascade_only(self, x, edge_index):
        z_l = x
        layer_embs = [z_l]
        for conv in self.gnn_layers:
            z_l = conv(z_l, edge_index) + z_l
            layer_embs.append(z_l)
        z_star = torch.stack(layer_embs, dim=0).sum(dim=0)
        return z_star, z_l

    def forward_pdf_parallel(self, x0, edge_index):
        z_l = x0
        p_l = x0
        zs = [z_l]
        ps = [p_l]
        for conv in self.gnn_layers:
            ek_cas = conv(z_l, edge_index)
            ek_par = conv(p_l, edge_index)
            dot = (ek_par * ek_cas).sum(dim=-1, keepdim=True)
            norm_sq = (ek_cas * ek_cas).sum(dim=-1, keepdim=True) + 1e-8
            p_col = (dot / norm_sq) * ek_cas
            z_l = ek_cas + z_l + p_col
            p_l = ek_par + p_l
            zs.append(z_l)
            ps.append(p_l)
        z_star = torch.stack(zs, dim=0).sum(dim=0)
        p_star = torch.stack(ps, dim=0).sum(dim=0)
        return z_star, p_star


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

        self.strict_pdf = getattr(args, 'strict_pdf', False)
        if self.strict_pdf:
            self.Graph_encoder = nn.ModuleDict({
                behavior: GraphEncoderLightGCN(self.layers[index], self.embedding_size)
                for index, behavior in enumerate(self.behaviors)
            })
            self.parallel_encoder = None
            self.use_transform = False
            self.transform = None
            self.use_parallel_projection = False
            self.parallel_transform = None
        else:
            self.Graph_encoder = nn.ModuleDict({
                behavior: GraphEncoder(self.layers[index], self.embedding_size, self.node_dropout)
                for index, behavior in enumerate(self.behaviors)
            })
            self.use_transform = args.use_transform
            if self.use_transform:
                self.transform = nn.ModuleDict({
                    b: nn.Linear(self.embedding_size, self.embedding_size, bias=False)
                    for b in self.behaviors
                })
            else:
                self.transform = None
            self.use_parallel_projection = args.use_parallel_projection
            self.parallel_transform = None

        # ===== Parallel GCN（非 strict_pdf：独立并联编码器；strict_pdf：与 PDF 共用 LightGCN 卷积）=====
        self.use_parallel = args.use_parallel_gcn
        if not self.strict_pdf and self.use_parallel:
            self.parallel_encoder = nn.ModuleDict({
                behavior: GraphEncoder(self.parallel_layers[index], self.embedding_size, self.node_dropout)
                for index, behavior in enumerate(self.behaviors)
            })
        elif not self.strict_pdf:
            self.parallel_encoder = None

        if not self.strict_pdf and self.use_parallel and self.use_parallel_projection:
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
            self.gate_fuse = nn.ModuleDict()
            self.gate_s_proj = nn.ModuleDict()
            self.gate_s_mix_logit = nn.ParameterDict()
            for b in self.behaviors:
                self.gate_W1[b] = nn.Linear(self.embedding_size, self.embedding_size)
                self.gate_W2[b] = nn.Linear(self.embedding_size, 2)
                self.gate_W3[b] = nn.Linear(self.embedding_size, self.embedding_size)
                # 简化门控：直接在 Z(级联) 与 S(并行/投影) 之间学习 gate
                # g = sigmoid(W_g [Z; S]) ∈ (0,1)，fused = Z + g*(S - Z)
                self.gate_fuse[b] = nn.Linear(self.embedding_size * 2, 1)
                # 当 use_gate_s_proj=True 时：用可学习的 P→Z 映射替代“几何投影导致共线”
                self.gate_s_proj[b] = nn.Linear(self.embedding_size, self.embedding_size, bias=False)
                # 投影混合系数（标量）：m = sigmoid(logit)，初始非常小 => S≈P（不容易比不开投影更差）
                self.gate_s_mix_logit[b] = nn.Parameter(torch.tensor(-4.0))
        else:
            self.gate_W1 = self.gate_W2 = self.gate_W3 = self.gate_fuse = self.gate_s_proj = self.gate_s_mix_logit = None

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
        if self.use_gate:
            self._init_gate_s_proj()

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

    def _init_gate_s_proj(self):
        if self.gate_s_proj is None:
            return
        for m in self.gate_s_proj.values():
            nn.init.xavier_uniform_(m.weight)
            m.weight.data *= 0.1  # 与 transform 同步：小扰动更稳

    def _load_model(self):
        if self.if_load_model:
            parameters = torch.load(os.path.join(self.model_path, self.check_point))
            self.load_state_dict(parameters, strict=False)

    def fuse_with_gate(self, all_Z, all_S):
        """
        简化门控融合（不强制复现 PDF）：
          对每个行为 k，给定级联表示 Z^k 与并行侧表示 S^k（并行分支或其投影到 Z 的空间），
          学习一个 gate：
            g^k = sigmoid( W_g [Z^k ; S^k] ) ∈ (0,1)
          然后融合：
            E^k = Z^k + g^k ⊙ (S^k - Z^k)
          最终聚合：
            e = Σ_k E^k
        如果并联关闭或 S^k=0，则 E^k 退化为 Z^k（基本不影响主干）。
        """
        final_user = 0
        final_item = 0
        for behavior in self.behaviors:
            Zk = all_Z[behavior]
            Sk = all_S[behavior]
            user_Z, item_Z = torch.split(Zk, [self.n_users + 1, self.n_items + 1])
            user_S, item_S = torch.split(Sk, [self.n_users + 1, self.n_items + 1])
            if self.use_parallel and self.use_gate:
                g_user = torch.sigmoid(self.gate_fuse[behavior](torch.cat([user_Z, user_S], dim=1)))
                g_item = torch.sigmoid(self.gate_fuse[behavior](torch.cat([item_Z, item_S], dim=1)))
                user_out = user_Z + g_user * (user_S - user_Z)
                item_out = item_Z + g_item * (item_S - item_Z)
            else:
                user_out = user_Z
                item_out = item_Z

            final_user = final_user + user_out
            final_item = final_item + item_out

        # 与非 gate 路径保持一致的尺度（打分是点积，单位化通常更稳）
        final_user = F.normalize(final_user, dim=-1)
        final_item = F.normalize(final_item, dim=-1)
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

    def _gcn_propagate_strict_pdf(self):
        """
        与毕设 PDF 一致：
        - 级联：LightGCN 残差 + Z^{k,*} = Σ_l z_{k,l}；
        - 并联：p^{l+1}=Â p^l+p^l，z^{l+1}=Â z^l+z^l+p^{col}，P^{k,*}=Σ_l p_{k,l}（与级联共用同一组 Â，无 α 混合、无逐层 L2）；
        - 行为间：total_embeddings += Z^{k,*}（与原文档级联残差一致）。
        """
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
            enc = self.Graph_encoder[behavior]

            final_x_p = None
            if self.use_parallel:
                layer_embeddings, final_x_p = enc.forward_pdf_parallel(x0, indices)
            else:
                layer_embeddings, _ = enc.forward_cascade_only(x0, indices)

            all_Z[behavior] = layer_embeddings
            all_P[behavior] = final_x_p if self.use_parallel else None

            if self.use_gate:
                if self.use_parallel and final_x_p is not None:
                    if self.use_gate_s_proj:
                        # 可学习的投影：S = W(P)，避免几何投影造成 S 与 Z 共线、信息坍缩
                        Sp = self.gate_s_proj[behavior](final_x_p)
                        # 叠加一个很弱的几何投影残差（保持“投影到 Z 空间”的约束感）
                        dot = torch.sum(final_x_p * layer_embeddings, dim=1, keepdim=True)
                        norm_sq = torch.sum(layer_embeddings * layer_embeddings, dim=1, keepdim=True) + 1e-8
                        geom = (dot / norm_sq) * layer_embeddings
                        Sp = Sp + 0.1 * geom
                        # 关键：用可学习混合，初始几乎等于 P，训练后再逐步使用投影
                        mix = torch.sigmoid(self.gate_s_mix_logit[behavior])
                        all_S[behavior] = F.normalize((1.0 - mix) * final_x_p + mix * Sp, dim=-1)
                    else:
                        all_S[behavior] = final_x_p
                else:
                    all_S[behavior] = torch.zeros_like(layer_embeddings)

            total_embeddings = total_embeddings + layer_embeddings
            all_embeddings[behavior] = total_embeddings

        self._last_all_Z = all_Z
        self._last_all_S = all_S if self.use_gate else None
        self._last_all_P = all_P

        if self.use_gate:
            self._gated_user_embedding, self._gated_item_embedding = self.fuse_with_gate(
                all_Z, all_S
            )
        else:
            self._gated_user_embedding = None
            self._gated_item_embedding = None

        return all_embeddings

    def gcn_propagate(self):
        if self.strict_pdf:
            return self._gcn_propagate_strict_pdf()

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
                    prev_x_c, prev_x_p = x_c, x_p
                    ek_cas = cascade_enc.gnn_layers[i](x=prev_x_c, edge_index=indices)
                    ek_par = parallel_enc.gnn_layers[i](x=prev_x_p, edge_index=indices)
                    if self.use_parallel_projection:
                        # p_col = ((e_par · e_cas) / ||e_cas||^2) * e_cas
                        dot = torch.sum(ek_par * ek_cas, dim=1, keepdim=True)
                        norm_sq = torch.sum(ek_cas * ek_cas, dim=1, keepdim=True) + 1e-8
                        p_col = (dot / norm_sq) * ek_cas
                        # 对应原实现的主干残差更新方式
                        x_c = ek_cas + prev_x_c + self.pa_pro_w * p_col
                        x_p = ek_par + prev_x_p
                    else:
                        # 兼容原有非投影路径：主干 + alpha * normalize(parallel)
                        x_p = F.normalize(ek_par, dim=-1)
                        x_c = ek_cas + self.alpha * x_p
                cascade_out = F.normalize(x_c, dim=-1)
                final_x_p = F.normalize(x_p, dim=-1)
            else:
                cascade_out = self.Graph_encoder[behavior](x0, indices)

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
                        # 可学习的投影：S = W(P)，避免几何投影造成 S 与 Z 共线、信息坍缩
                        Sp = self.gate_s_proj[behavior](final_x_p)
                        # 叠加一个很弱的几何投影残差（保持“投影到 Z 空间”的约束感）
                        dot = torch.sum(final_x_p * layer_embeddings, dim=1, keepdim=True)
                        norm_sq = torch.sum(layer_embeddings * layer_embeddings, dim=1, keepdim=True) + 1e-8
                        geom = (dot / norm_sq) * layer_embeddings
                        Sp = Sp + 0.1 * geom
                        # 关键：用可学习混合，初始几乎等于 P，训练后再逐步使用投影
                        mix = torch.sigmoid(self.gate_s_mix_logit[behavior])
                        all_S[behavior] = F.normalize((1.0 - mix) * final_x_p + mix * Sp, dim=-1)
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
