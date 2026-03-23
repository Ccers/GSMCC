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
        self.message_dropout = nn.Dropout(p=args.message_dropout)
        self.n_users = dataset.user_count
        self.n_items = dataset.item_count
        self.edge_index = dataset.edge_index
        self.behaviors = args.behaviors
        self.embedding_size = args.embedding_size
        self.user_embedding = nn.Embedding(self.n_users + 1, self.embedding_size, padding_idx=0)
        self.item_embedding = nn.Embedding(self.n_items + 1, self.embedding_size, padding_idx=0)
        # 用于拼接 [Z || S] 后回到 embedding_size
        self.user_fuse = nn.Linear(self.embedding_size * 2, self.embedding_size)
        self.item_fuse = nn.Linear(self.embedding_size * 2, self.embedding_size)     
        self.Graph_encoder = nn.ModuleDict({
            behavior: GraphEncoder(self.layers[index], self.embedding_size, self.node_dropout) for index, behavior in enumerate(self.behaviors)
        })
        # 并联编码器（结构和级联相同，但独立参数）
        self.Parallel_encoder = nn.ModuleDict({
            behavior: GraphEncoder(self.parallel_layers[index], self.embedding_size, self.node_dropout)
            for index, behavior in enumerate(self.behaviors)
        })
        self.parallel_weight = nn.ParameterDict({
            behavior: nn.Parameter(torch.tensor(0.1))
            for behavior in self.behaviors
        })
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


    def gcn_propagate(self):

        parallel_embeddings = {}
        all_embeddings = {}
        supp_embeddings = {}  # 存每个行为的 S_k,*（投影补充）

        base_embeddings = torch.cat(
            [self.user_embedding.weight, self.item_embedding.weight],
            dim=0
        )

        total_embeddings = base_embeddings

        for behavior in self.behaviors:

            edge_index = self.edge_index[behavior].to(self.device)

            z_l = total_embeddings
            p_l = base_embeddings#已修改 应该从 base_embeddings 开始，而不是 total_embeddings（否则并联分支会被级联污染，不符合“并联独立子图表征”的设定）

            num_layers = len(self.Graph_encoder[behavior].gnn_layers)

            for l in range(num_layers):

                e_cas = self.Graph_encoder[behavior].gnn_layers[l](z_l, edge_index)

                if self.use_parallel:

                    e_par = self.Parallel_encoder[behavior].gnn_layers[l](p_l, edge_index)

                    dot = torch.sum(e_par * e_cas, dim=1, keepdim=True)
                    norm_sq = torch.sum(e_cas * e_cas, dim=1, keepdim=True) + 1e-8

                    p_col = (dot / norm_sq) * e_cas

                    p_l = e_par
               

                z_l = e_cas + z_l + (0.1*p_col if self.use_parallel else 0)#降低投影权重

            h = F.normalize(z_l, dim=-1)

             # ===== 行为级投影补充 S_k,* =====
            if self.use_parallel:
                # 这里用行为最终的 z_l / p_l 做一次投影，得到 S_k,*
                # 注意：用 h 或 z_l 都可以；为了和 Z^{k,*} 一致，推荐用 h（normalize 后）
                e_cas_final = h
                e_par_final = p_l

                dot = torch.sum(e_par_final * e_cas_final, dim=1, keepdim=True)
                norm_sq = torch.sum(e_cas_final * e_cas_final, dim=1, keepdim=True) + 1e-8
                #尝试不用投影
                #s_k = (dot / norm_sq) * e_cas_final
            #else:
                #s_k = torch.zeros_like(h)

            #supp_embeddings[behavior] = s_k

            total_embeddings = h
            """

            all_embeddings[behavior] = h
            if self.use_parallel:
                parallel_embeddings[behavior] = p_l
            """
            all_embeddings[behavior] = h
            if self.use_parallel:
                parallel_embeddings[behavior] = p_l
            else:
                parallel_embeddings[behavior] = torch.zeros_like(h)

        final_emb = all_embeddings[self.behaviors[-1]]

        final_user, final_item = torch.split(
            final_emb,
            [self.n_users + 1, self.n_items + 1]
        )

        return final_user, final_item, all_embeddings, parallel_embeddings#, supp_embeddings
    def fuse_with_gate(self, all_embeddings):#门控函数

        final_user = 0
        final_item = 0

        for behavior in self.behaviors:

            h = all_embeddings[behavior]

            user_emb, item_emb = torch.split(
                h, [self.n_users + 1, self.n_items + 1]
            )

            # ===== gate =====
            h_user = torch.sigmoid(self.gate_W1[behavior](user_emb))
            m_user = F.softmax(self.gate_W2[behavior](h_user) / self.tau, dim=1)
            g_user = m_user[:, 1].unsqueeze(1)

            h_item = torch.sigmoid(self.gate_W1[behavior](item_emb))
            m_item = F.softmax(self.gate_W2[behavior](h_item) / self.tau, dim=1)
            g_item = m_item[:, 1].unsqueeze(1)

            # ===== enhance =====
            enhance_user = torch.sigmoid(self.enhance_W[behavior](user_emb))
            enhance_item = torch.sigmoid(self.enhance_W[behavior](item_emb))

            if self.use_gate:

                user_emb = user_emb + g_user * enhance_user
                item_emb = item_emb + g_item * enhance_item

            final_user = final_user + user_emb
            final_item = final_item + item_emb

        return final_user, final_item

    def forward(self, batch_data):
        # ===== 1 进行 GCN 传播 =====
        #_, _, all_embeddings, parallel_embeddings, supp_embeddings = self.gcn_propagate()
        _, _, all_embeddings, parallel_embeddings= self.gcn_propagate()

        # ===== 2 MULTI-TASK LOSS（每个行为一个任务）=====
        multi_task_loss = 0.0
        weights = [0.5/(len(self.behaviors)-1)]*(len(self.behaviors)-1) + [0.5]#强调buy
        #task_weight = 1.0 / len(self.behaviors)  # 最小改动：均匀权重；想强调 buy 可以单独加权

        for i, behavior in enumerate(self.behaviors):

            Z = all_embeddings[behavior]        # Z_k,*
            #S = supp_embeddings[behavior]       # S_k,* (Proj(P->Z))
            P = parallel_embeddings[behavior] 

            user_Z, item_Z = torch.split(Z, [self.n_users + 1, self.n_items + 1])
            #user_S, item_S = torch.split(S, [self.n_users + 1, self.n_items + 1])
            user_P, item_P = torch.split(P, [self.n_users + 1, self.n_items + 1])

            if self.use_gate:
                gate_u = torch.sigmoid(self.user_fuse(torch.cat([user_Z, user_P], dim=1)))
                user_emb = user_Z + gate_u * user_P

                gate_i = torch.sigmoid(self.item_fuse(torch.cat([item_Z, item_P], dim=1)))
                item_emb = item_Z + gate_i * item_P
            else:
                user_emb = user_Z + user_P
                item_emb = item_Z + item_P                                        # [n_items+1, d]
            """
            user_emb = self.user_fuse(torch.cat([user_Z, user_P], dim=1))
            item_emb = self.item_fuse(torch.cat([item_Z, item_P], dim=1))
            
            user_emb = self.user_fuse(torch.cat([user_Z, user_S], dim=1))
            item_emb = self.item_fuse(torch.cat([item_Z, item_S], dim=1))
            """

            data = batch_data[:, i]
            users = data[:, 0].long()
            items = data[:, 1:].long()

            user_feature = user_emb[users.view(-1, 1)].expand(-1, items.shape[1], -1)
            item_feature = item_emb[items]
            scores = torch.sum(user_feature * item_feature, dim=2)

            multi_task_loss = multi_task_loss + weights[i] * self.bpr_loss(scores[:, 0], scores[:, 1])
            #multi_task_loss = multi_task_loss + task_weight * self.bpr_loss(scores[:, 0], scores[:, 1])
           
            """emb = all_embeddings[behavior]
            user_emb, item_emb = torch.split(
                emb,
                [self.n_users + 1, self.n_items + 1]
            )

            data = batch_data[:, i]      # 第 i 个行为的 (u, pos, neg)
            users = data[:, 0].long()
            items = data[:, 1:].long()

            user_feature = user_emb[users.view(-1, 1)].expand(-1, items.shape[1], -1)
            item_feature = item_emb[items]
            scores = torch.sum(user_feature * item_feature, dim=2)

            multi_task_loss = multi_task_loss + task_weight * self.bpr_loss(scores[:, 0], scores[:, 1])"""

        # ===== 2.5 PARALLEL AUXILIARY LOSS（由 alpha 权重）=====
        parallel_loss = 0.0
        if self.use_parallel:
            for i, behavior in enumerate(self.behaviors):
                emb_par = parallel_embeddings.get(behavior, None)
                if emb_par is None:
                    continue

                user_par, item_par = torch.split(
                    emb_par,
                    [self.n_users + 1, self.n_items + 1]
                )

                data = batch_data[:, i]
                users = data[:, 0].long()
                items = data[:, 1:].long()

                user_feature = user_par[users.view(-1, 1)].expand(-1, items.shape[1], -1)
                item_feature = item_par[items]
                scores = torch.sum(user_feature * item_feature, dim=2)

                parallel_loss = parallel_loss + (1.0 / len(self.behaviors)) * self.bpr_loss(scores[:, 0], scores[:, 1])
        else:
            parallel_loss = 0.0
        # ===== 3 REGULARIZATION =====
        reg_loss = self.emb_loss(self.user_embedding.weight, self.item_embedding.weight)

        # ===== 4 TOTAL LOSS =====
        loss = multi_task_loss + self.alpha * parallel_loss + self.gamma * reg_loss
        return loss
    """ 带gate
    def forward(self, batch_data):

        # ===== 1 进行 GCN 传播 =====
        base_user, base_item, all_embeddings, parallel_embeddings = self.gcn_propagate()

        # gate fusion
        final_user, final_item = self.fuse_with_gate(all_embeddings)

        # target behavior
        target_behavior = self.behaviors[-1]

        # ===== 2 MAIN LOSS =====
        data = batch_data[:, -1]  # buy
        users = data[:, 0].long()
        items = data[:, 1:].long()

        user_feature = final_user[users.view(-1,1)].expand(-1, items.shape[1], -1)
        item_feature = final_item[items]

        scores = torch.sum(user_feature * item_feature, dim=2)

        main_loss = self.bpr_loss(scores[:,0], scores[:,1])

        # ===== 3 PARALLEL LOSS =====
        if self.use_parallel:
            parallel_loss = 0

            for i,behavior in enumerate(self.behaviors):

                emb = parallel_embeddings[behavior]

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
        unique_loss = 0

        target_emb = all_embeddings[target_behavior]

        user_tar,item_tar = torch.split(
            target_emb,
            [self.n_users+1,self.n_items+1]
        )

        for behavior in self.behaviors[:-1]:

            aux_emb = all_embeddings[behavior]

            user_aux,item_aux = torch.split(
                aux_emb,
                [self.n_users+1,self.n_items+1]
            )

            diff_user = user_aux - user_tar
            diff_item = item_aux - item_tar

            unique_loss += torch.mean(diff_user**2) + torch.mean(diff_item**2)

        # ===== 5 REGULARIZATION =====
        reg_loss = self.emb_loss(
            self.user_embedding.weight,
            self.item_embedding.weight
        )

        # ===== 6 TOTAL LOSS =====
        loss = (
            main_loss
            + self.alpha * parallel_loss
            + self.beta * unique_loss
            + self.gamma * reg_loss
        )

        return loss
    """
    def full_predict(self, users):
        _, _, all_embeddings, parallel_embeddings = self.gcn_propagate()
        #_, _, all_embeddings, _, supp_embeddings = self.gcn_propagate()

        target = self.behaviors[-1]
        Z = all_embeddings[target]
        #S = supp_embeddings[target]
        P = parallel_embeddings[target]

        user_Z, item_Z = torch.split(Z, [self.n_users + 1, self.n_items + 1])
        #user_S, item_S = torch.split(S, [self.n_users + 1, self.n_items + 1])
        user_P, item_P = torch.split(P, [self.n_users + 1, self.n_items + 1])
        if self.use_gate:
            gate_u = torch.sigmoid(self.user_fuse(torch.cat([user_Z, user_P], dim=1)))
            user_emb = user_Z + gate_u * user_P

            gate_i = torch.sigmoid(self.item_fuse(torch.cat([item_Z, item_P], dim=1)))
            item_emb = item_Z + gate_i * item_P
        else:
            user_emb = user_Z + user_P
            item_emb = item_Z + item_P
        """
        user_emb = self.user_fuse(torch.cat([user_Z, user_S], dim=1))
        item_emb = self.item_fuse(torch.cat([item_Z, item_S], dim=1))
       
        user_emb = self.user_fuse(torch.cat([user_Z, user_P], dim=1))
        item_emb = self.item_fuse(torch.cat([item_Z, item_P], dim=1)) """
        u = user_emb[users.long()]
        scores = torch.matmul(u, item_emb.transpose(0, 1))
        return scores
    """完整
    def full_predict(self, users):

        _, _, all_embeddings, _ = self.gcn_propagate()

        final_user, final_item = self.fuse_with_gate(all_embeddings)

        user_emb = final_user[users.long()]

        scores = torch.matmul(user_emb, final_item.transpose(0,1))

        return scores
    """
"""
    def full_predict(self, users):

        final_user_emb, final_item_emb, all_embeddings, _ = self.gcn_propagate()

        final_user = 0
        final_item = 0

        for behavior in self.behaviors:

            h = all_embeddings[behavior]

            user_emb, item_emb = torch.split(
                h, [self.n_users + 1, self.n_items + 1]
            )

            h_user = torch.sigmoid(self.gate_W1[behavior](user_emb))
            m_user = F.softmax(self.gate_W2[behavior](h_user) / self.tau, dim=1)
            g_user = m_user[:, 1].unsqueeze(1)

            h_item = torch.sigmoid(self.gate_W1[behavior](item_emb))
            m_item = F.softmax(self.gate_W2[behavior](h_item) / self.tau, dim=1)
            g_item = m_item[:, 1].unsqueeze(1)

            enhance_user = torch.sigmoid(self.enhance_W[behavior](user_emb))
            enhance_item = torch.sigmoid(self.enhance_W[behavior](item_emb))

            if self.use_gate:
                final_user = final_user + user_emb + g_user * enhance_user
                final_item = final_item + item_emb + g_item * enhance_item
            else:
                final_user = final_user + user_emb
                final_item = final_item + item_emb

        user_emb = final_user[users.long()]
        scores = torch.matmul(user_emb, final_item.transpose(0, 1))

        return scores
        #基于‘购买’行为学到的特征，拿当前这批用户，去跟所有商品做一次点积，算出每一个人对每一个商品的评分
    """ 
