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


"""
class GraphEncoder(nn.Module):
    def __init__(self, layers, hidden_dim, dropout):
        super(GraphEncoder, self).__init__()
        self.gnn_layers = nn.ModuleList(
            [GCNConv(hidden_dim, hidden_dim, add_self_loops=False, cached=False) for i in range(layers)])
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, edge_index):

        for i in range(len(self.gnn_layers)):
            x = self.gnn_layers[i](x=x, edge_index=edge_index)
            # x = self.dropout(x)
        return x
"""

class GraphEncoder(nn.Module):
    def __init__(self, layers, hidden_dim, dropout):
        super(GraphEncoder, self).__init__()

        self.gnn_layers = nn.ModuleList(
            [GCNConv(hidden_dim, hidden_dim, add_self_loops=False)
             for _ in range(layers)]
        )

    def forward(self, x, edge_index, return_all=False):

        embs = []

        for conv in self.gnn_layers:
            x = conv(x, edge_index)
            embs.append(x)

        if return_all:
            return embs   # 返回每一层
        else:
            return embs[-1]   # 默认最后一层


class CRGCN(nn.Module):
    def __init__(self, args, dataset: DataSet):
        super(CRGCN, self).__init__()

        self.device = args.device
        self.layers = args.layers
        self.parallel_layers=args.parallel_layers
        self.node_dropout = args.node_dropout
        # self.message_dropout = nn.Dropout(p=args.message_dropout)
        # 未使用（legacy 里曾用），当前 thesis 主路径不需要
        self.n_users = dataset.user_count
        self.n_items = dataset.item_count
        self.edge_index = dataset.edge_index
        self.behaviors = args.behaviors
        self.embedding_size = args.embedding_size
        self.user_embedding = nn.Embedding(self.n_users + 1, self.embedding_size, padding_idx=0)
        self.item_embedding = nn.Embedding(self.n_items + 1, self.embedding_size, padding_idx=0)
        # 用于拼接 [Z || S] 后回到 embedding_size（legacy 版本使用）
        # self.user_fuse = nn.Linear(self.embedding_size * 2, self.embedding_size)
        # self.item_fuse = nn.Linear(self.embedding_size * 2, self.embedding_size)
        self.Graph_encoder = nn.ModuleDict({
            behavior: GraphEncoder(self.layers[index], self.embedding_size, self.node_dropout) for index, behavior in enumerate(self.behaviors)
        })
        # 并联编码器（结构和级联相同，但独立参数）
        self.Parallel_encoder = nn.ModuleDict({
            behavior: GraphEncoder(self.parallel_layers[index], self.embedding_size, self.node_dropout)
            for index, behavior in enumerate(self.behaviors)
        })
        # self.parallel_weight = nn.ParameterDict({
        #     behavior: nn.Parameter(torch.tensor(0.1))
        #     for behavior in self.behaviors
        # })
        # 未使用（实验中未启用该可学习权重）
        self.use_parallel = args.use_parallel_gcn
        
        # 门控网络
        self.gate_W1 = nn.ModuleDict()
        self.gate_W2 = nn.ModuleDict()
        self.enhance_W = nn.ModuleDict()
        #新增 2026/03/06
        self.use_gate = args.use_gate
        #loss函数参数
        self.alpha = args.alpha
        self.beta = args.beta
        self.gamma = args.reg_weight


        for behavior in self.behaviors:
            self.gate_W1[behavior] = nn.Linear(self.embedding_size, self.embedding_size)
            self.gate_W2[behavior] = nn.Linear(self.embedding_size, 2)
            self.enhance_W[behavior] = nn.Linear(self.embedding_size, self.embedding_size)

        self.tau = 0.2
        


        self.reg_weight = args.reg_weight
        self.bpr_loss = BPRLoss()
        self.emb_loss = EmbLoss()

        self.model_path = args.model_path
        self.check_point = args.check_point
        self.if_load_model = args.if_load_model

        #self.storage_all_embeddings = None

        self.apply(self._init_weights)


        self._load_model()

    def _init_weights(self, module):
 
        if isinstance(module, nn.Embedding):
            nn.init.xavier_uniform_(module.weight.data)
    

    def _load_model(self):#加载训练好的模型 不用从头训练
        if self.if_load_model:
            parameters = torch.load(os.path.join(self.model_path, self.check_point))
            self.load_state_dict(parameters, strict=False)


    # ===================== Legacy propagation (NOT formula-aligned) =====================
    # 旧版实现没有严格按 pdf 的：
    #   Z_{k,*} = sum z_{k,l}, P_{k,*} = sum p_{k,l}, S_{k,*} = Project(P_{k,*} -> Z_{k,*})
    # 并且并联/级联的耦合方式与公式不一致。
    # 训练/预测已改为使用 `gcn_propagate_thesis()` + `fuse_with_gate_thesis()`。
    def gcn_propagate(self):
        # legacy 传播路径已停用，请使用 `gcn_propagate_thesis()`
        pass

    def gcn_propagate_thesis(self):
        """
        按你 pdf 的公式实现：
        - 级联 LightGCN：得到 Z_{k,*} = sum_{l=0..Lk} z_{k,l}
        - 并联 LightGCN：得到 P_{k,*} = sum_{l=0..Lk} p_{k,l}（并联分支不受级联污染）
        - 投影得到补充向量：S_{k,*} = Project(P_{k,*} -> Z_{k,*})
        """

        # x_u || y_v：并联分支的初始输入（公式里 p_{1,0}）
        base_embeddings = torch.cat(
            [self.user_embedding.weight, self.item_embedding.weight],
            dim=0
        )

        # 级联分支在行为之间传递
        total_embeddings = base_embeddings

        all_Z = {}
        all_P = {}
        all_S = {}

        for behavior in self.behaviors:
            edge_index = self.edge_index[behavior].to(self.device)

            # z_{k,0}
            z_0 = total_embeddings
            z_l = z_0
            z_layers = [z_0]

            if self.use_parallel:
                # p_{k,0}：并联独立，使用相同初始输入
                p_l = base_embeddings
                p_layers = [p_l]
            else:
                p_l = None
                p_layers = None

            num_layers = len(self.Graph_encoder[behavior].gnn_layers)

            for l in range(num_layers):
                # 级联：z_{k,l+1} = A_k z_{k,l} + z_{k,l}
                e_cas = self.Graph_encoder[behavior].gnn_layers[l](z_l, edge_index)
                z_l = e_cas + z_l
                z_layers.append(z_l)

                # 并联：p_{k,l+1} = A_k p_{k,l} + p_{k,l}
                if self.use_parallel:
                    e_par = self.Parallel_encoder[behavior].gnn_layers[l](p_l, edge_index)
                    p_l = e_par + p_l
                    p_layers.append(p_l)

            # Z_{k,*} = sum_{l=0..Lk} z_{k,l}
            Zk_star = torch.stack(z_layers, dim=0).sum(dim=0)
            Zk_star = F.normalize(Zk_star, dim=-1)
            all_Z[behavior] = Zk_star

            # P_{k,*} = sum_{l=0..Lk} p_{k,l}
            # 消融控制：
            #   - 若 `use_parallel_gcn` 关闭，则 P_{k,*} 直接置 0（因此后续 S_{k,*} 也为 0）
            if self.use_parallel:
                Pk_star = torch.stack(p_layers, dim=0).sum(dim=0)
                Pk_star = F.normalize(Pk_star, dim=-1)
            else:
                Pk_star = torch.zeros_like(Zk_star)
            all_P[behavior] = Pk_star

            # S_{k,*} = Project(P_{k,*} -> Z_{k,*})
            # 公式实现：S = ( (P·Z) / ||Z||^2 ) * Z
            # 注意：这里的 Z 与 P 均已经被归一化，因此 dot/norm_sq 更稳定。
            if self.use_parallel:
                dot = torch.sum(Pk_star * Zk_star, dim=1, keepdim=True)
                norm_sq = torch.sum(Zk_star * Zk_star, dim=1, keepdim=True) + 1e-8
                Sk_star = (dot / norm_sq) * Zk_star
            else:
                Sk_star = torch.zeros_like(Zk_star)
            all_S[behavior] = Sk_star

            # 行为级级联：z_{k+1,0} = z_{k,Lk} + z_{k,0}
            # 其中 z_{k,Lk} 就是循环结束后的 z_l
            total_embeddings = z_l + z_0
            total_embeddings = F.normalize(total_embeddings, dim=-1)

        # 兼容返回：取最后行为的 Z_{K,*}
        final_emb = all_Z[self.behaviors[-1]]
        final_user, final_item = torch.split(
            final_emb,
            [self.n_users + 1, self.n_items + 1]
        )

        return final_user, final_item, all_Z, all_P, all_S

    def fuse_with_gate_thesis(self, all_Z, all_S):
        """
        按 pdf “Final Aggregation”做最终聚合：
          hk = sigma(W1 Z)
          mk = softmax(W2 hk / tau), g = mk[1]
          ebar = sigma(W3 S)
          e = sum_k (hk + g * ebar)
        """

        final_user = 0
        final_item = 0

        for behavior in self.behaviors:
            Zk = all_Z[behavior]
            Sk = all_S[behavior]

            user_Z, item_Z = torch.split(
                Zk, [self.n_users + 1, self.n_items + 1]
            )
            user_S, item_S = torch.split(
                Sk, [self.n_users + 1, self.n_items + 1]
            )

            # gate 的消融控制要点：
            # - `hk = sigma(W1 Z)` 是 pdf “Final Aggregation”的基础项，无论是否开启 use_gate 都应存在。
            # - `use_gate` 只控制是否使用增强项 `g * ebar`（其中 g 来自 W2 的 softmax，ebar 来自 S 的投影增强）。
            # - 当 `use_parallel=False` 时，gcn_propagate_thesis() 会让 S_{k,*}=0，因此即使 use_gate=True 也不会形成有效增强。

            # hk^{(k)} = sigma(W1^{(k)} Z_{k,*})
            hk_user = torch.sigmoid(self.gate_W1[behavior](user_Z))
            hk_item = torch.sigmoid(self.gate_W1[behavior](item_Z))

            user_out = hk_user
            item_out = hk_item

            # 只有并联分支 + gate 开启时，才会使用增强项 g * ebar
            if self.use_parallel and self.use_gate:
                # mk^{(k)} = softmax(W2^{(k)} hk / tau), 取 g = mk[1]
                mk_user = F.softmax(self.gate_W2[behavior](hk_user) / self.tau, dim=1)
                g_user = mk_user[:, 1].unsqueeze(1)
                mk_item = F.softmax(self.gate_W2[behavior](hk_item) / self.tau, dim=1)
                g_item = mk_item[:, 1].unsqueeze(1)

                # ebar^{(k)}_{u/v} = sigma(W3^{(k)} S_{k,*}^{u/v})
                # 其中 S_{k,*} 已在 gcn_propagate_thesis() 中完成：
                #   Project(P_{k,*} -> Z_{k,*})（你要求的“并行embedding向级联embedding投影”）
                ebar_user = torch.sigmoid(self.enhance_W[behavior](user_S))
                ebar_item = torch.sigmoid(self.enhance_W[behavior](item_S))

                user_out = hk_user + g_user * ebar_user
                item_out = hk_item + g_item * ebar_item

            final_user = final_user + user_out
            final_item = final_item + item_out

        return final_user, final_item

    # ===================== Legacy gate fusion (NOT formula-aligned) =====================
    # 旧版门控增强没有从投影补充向量 S_{k,*} 出发。
    # 训练/预测已改为使用 `fuse_with_gate_thesis()`。
    def fuse_with_gate(self, all_embeddings):#门控函数
        # legacy 门控路径已停用，请使用 `fuse_with_gate_thesis()`
        pass

    # ===================== Legacy (NOT formula-aligned) =====================
    # 原文件中存在“多任务 loss + projection 但未按 pdf 计算 S_k,*”的旧实现。
    # 由于当前 `forward()` 已由后面的同名方法覆盖（并且我们已更新该 forward 为 thesis 对齐），
    # 这里保留该方法作为参考，但不参与训练。
    def forward_legacy_multitask(self, batch_data):
        # legacy 训练路径已停用，当前训练使用 `forward()`
        pass

    def forward(self, batch_data):

        # ===== 1 进行 GCN 传播 =====
        # thesis-aligned propagation: Z_{k,*}, P_{k,*}, S_{k,*}
        _, _, all_Z, all_P, all_S = self.gcn_propagate_thesis()

        # gate fusion (Final Aggregation)
        final_user, final_item = self.fuse_with_gate_thesis(all_Z, all_S)

        # target behavior
        target_behavior = self.behaviors[-1]

        # ===== 2 MAIN LOSS =====
        # 预测公式（pdf: Prediction Formula）：
        #   y_hat_ui = e_u^T e_v
        # 这里 e_u/e_v 即最终融合后的 `final_user/final_item`
        data = batch_data[:, -1]  # buy
        users = data[:, 0].long()
        items = data[:, 1:].long()

        user_feature = final_user[users.view(-1,1)].expand(-1, items.shape[1], -1)
        item_feature = final_item[items]

        scores = torch.sum(user_feature * item_feature, dim=2)

        # Lmain（pdf: Main Prediction Loss / AutoDCS BPR）：
        #   L_main = - 1/|S| * sum_{(u,i,j)} ln σ( y_hat_ui - y_hat_uj )
        # 你的实现里由 BPRLoss() 给出（带 gamma + sigmoid(p-n) 后取 -log 并 mean）
        main_loss = self.bpr_loss(scores[:,0], scores[:,1])

        # ===== 3 PARALLEL LOSS =====
        # Lpar（pdf: Parallel Auxiliary Loss）：
        # 对每个行为 k 的并联表示 P_{k,*} 计算一套 BPR
        if self.use_parallel:
            parallel_loss = 0

            for i,behavior in enumerate(self.behaviors):

                emb = all_P[behavior]

                user_emb, item_emb = torch.split(
                    emb,
                    [self.n_users+1, self.n_items+1]
                )

                data = batch_data[:, i]

                users = data[:,0].long()
                items = data[:,1:].long()

                user_feature = user_emb[users.view(-1,1)].expand(-1,items.shape[1],-1)
                item_feature = item_emb[items]

                scores = torch.sum(user_feature*item_feature,dim=2)

                parallel_loss += (1/len(self.behaviors)) * self.bpr_loss(scores[:,0],scores[:,1])
                #parallel_loss += self.bpr_loss(scores[:,0],scores[:,1])
        else:
            parallel_loss = 0

        # ===== 4 UNIQUE LOSS =====
        # Luni（pdf: Unique Auxiliary Loss）：
        # 你这里用“差分嵌入”构造 item/user 的差异打分，再做 BPR 作为唯一性约束。
        unique_loss = 0

        # 行为区分：用“差分嵌入”做 BPR（对应你 pdf 的 L_uni 形式的思路）
        target_Z = all_Z[target_behavior]
        user_tar, item_tar = torch.split(
            target_Z,
            [self.n_users + 1, self.n_items + 1]
        )

        if len(self.behaviors) > 1:
            scale = 1.0 / (len(self.behaviors) - 1)
        else:
            scale = 0.0

        for i, behavior in enumerate(self.behaviors[:-1]):
            aux_Z = all_Z[behavior]
            user_aux, item_aux = torch.split(
                aux_Z,
                [self.n_users + 1, self.n_items + 1]
            )

            user_diff = user_aux - user_tar
            item_diff = item_aux - item_tar

            data = batch_data[:, i]
            users = data[:, 0].long()
            items = data[:, 1:].long()

            user_feature = user_diff[users.view(-1, 1)].expand(-1, items.shape[1], -1)
            item_feature = item_diff[items]
            scores = torch.sum(user_feature * item_feature, dim=2)

            unique_loss += scale * self.bpr_loss(scores[:, 0], scores[:, 1])

        # ===== 5 REGULARIZATION =====
        reg_loss = self.emb_loss(
            self.user_embedding.weight,
            self.item_embedding.weight
        )

        # ===== 6 TOTAL LOSS =====
        # L（pdf: Loss Function）：
        #   L = Lmain + alpha * Lpar + beta * Luni + gamma * ||Theta||^2
        loss = (
            main_loss
            + self.alpha * parallel_loss
            + self.beta * unique_loss
            + self.gamma * reg_loss
        )

        return loss

    def full_predict_legacy_projection(self, users):
        # legacy 预测路径已停用，当前预测使用 `full_predict()`
        pass
 

    def full_predict_legacy_gate_sum(self, users):
        # legacy 预测路径已停用，当前预测使用 `full_predict()`
        pass

    def full_predict(self, users):
        # thesis-aligned prediction:
        # y_ui_hat = e_u^T e_i
        _, _, all_Z, _, all_S = self.gcn_propagate_thesis()
        final_user, final_item = self.fuse_with_gate_thesis(all_Z, all_S)

        user_emb = final_user[users.long()]
        # Prediction Formula（pdf）：
        #   scores[u, v] = e_u^T e_v
        scores = torch.matmul(user_emb, final_item.transpose(0, 1))
        return scores
        #基于‘购买’行为学到的特征，拿当前这批用户，去跟所有商品做一次点积，算出每一个人对每一个商品的评分

