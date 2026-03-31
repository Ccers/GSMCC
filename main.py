import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,4,6" # 避开 3 和 5
#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @File  : main.py
# @Author: yanms
# @Date  : 2021/11/1 15:25
# @Desc  :
import argparse
import random
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from loguru import logger

from data_set import DataSet

from model_cascade import CRGCN
# from model_cascade_fuse_weight import CRGCN

from trainer import Trainer

SEED = 2021
#layers=3 # GCN层数 新增 2026/02/06
random.seed(SEED)#比如 random.shuffle(list) 打乱列表顺序。
np.random.seed(SEED)#通常用于数据预处理，比如划分训练集/测试集。
torch.manual_seed(SEED)#比如模型权重参数的初始化（一开始权重是随机生成的）。
torch.cuda.manual_seed(SEED)#保证在单张显卡上进行的随机运算（如 Dropout 层）是固定的
torch.cuda.manual_seed_all(SEED)#如果你有多张显卡，这行命令确保所有显卡上的随机性都被锁死
def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('true', '1', 'yes'):
        return True
    elif v.lower() in ('false', '0', 'no'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

if __name__ == '__main__':

    parser = argparse.ArgumentParser('Set args', add_help=False)

    parser.add_argument('--embedding_size', type=int, default=64, help='')
    parser.add_argument('--reg_weight', type=float, default=1e-3, help='')
    parser.add_argument('--cascade_layers', type=int, default=3, help='级联GCN的层数（每个行为）')
    parser.add_argument('--node_dropout', type=float, default=0.75)
    parser.add_argument('--message_dropout', type=float, default=0.25)

    parser.add_argument('--data_name', type=str, default='jdata', help='')
    parser.add_argument('--behaviors', help='', action='append')
    parser.add_argument('--if_load_model', type=bool, default=False, help='')

    parser.add_argument('--topk', type=list, default=[10, 20, 50, 80], help='')
    parser.add_argument('--metrics', type=list, default=['hit', 'ndcg'], help='')
    parser.add_argument('--lr', type=float, default=0.01, help='')
    parser.add_argument('--decay', type=float, default=0, help='')
    parser.add_argument('--batch_size', type=int, default=1024, help='')
    parser.add_argument('--test_batch_size', type=int, default=3072, help='')
    parser.add_argument('--min_epoch', type=str, default=5, help='')
    parser.add_argument('--epochs', type=str, default=200, help='')
    parser.add_argument('--model_path', type=str, default='./check_point', help='')
    parser.add_argument('--check_point', type=str, default='', help='')
    parser.add_argument('--model_name', type=str, default='', help='')
    parser.add_argument('--device', type=str, default='cpu', help='')
    """
    #设置参数
    #控制并联部分的网络 新增 2026/02/06
    parser.add_argument('--use_parallel_gcn', action='store_true', default=False,help='启用并联GCN')
    parser.add_argument('--use_gate', action='store_true',default=False, help='启用门控机制')
    parser.add_argument('--use_parallel_projection', action='store_true', default=False,help='启用并联投影')
    #parser.add_argument('--use_parallel_gcn',type=bool,default=False,help='是否启用并联GCN')
    #parser.add_argument('--use_gate',type=bool,default=False,help='是否启用门控机制')
    parser.add_argument('--parallel_layers', type=int, default=3, help='并联GCN的层数（每个行为）')
    #loss函数参数部分
    parser.add_argument('--alpha', type=float, default=0.2)#并行loss融合权重
    parser.add_argument('--omega', type=float, default=0.1)#transform权重
    parser.add_argument('--pa_pro_w', type=float, default=0.1)#并行投影权重
    parser.add_argument('--beta', type=float, default=0.005)#门控权重
    parser.add_argument('--use_transform', action='store_true',default=False, help='启用级联中的矩阵变换机制')"""
    #设置参数
    #控制并联部分的网络 新增 2026/02/06
    parser.add_argument('--use_parallel_gcn', action='store_true', default=False,help='启用并联GCN')
    parser.add_argument('--use_gate', action='store_true',default=False, help='启用门控机制')
    parser.add_argument('--use_parallel_projection', action='store_true', default=False,help='启用并联投影')
    #parser.add_argument('--use_parallel_gcn',type=bool,default=False,help='是否启用并联GCN')
    #parser.add_argument('--use_gate',type=bool,default=False,help='是否启用门控机制')
    parser.add_argument('--parallel_layers', type=int, default=3, help='并联GCN的层数（每个行为）')
    # loss / 门控补充（与 change_model 中 PDF 总损失及门控一致）
    parser.add_argument('--alpha', type=float, default=0.2,
                        help='GCN 主干与并联分支混合系数（主干 + alpha * 并联）')
    parser.add_argument('--omega', type=float, default=0.1,
                        help='级联 matrix transform 残差权重（use_transform 时有效）')
    parser.add_argument('--pa_pro_w', type=float, default=1.0,
                        help='并联分支 x_p 上线性投影（parallel_transform）残差强度')
    parser.add_argument('--beta', type=float, default=0.005,
                        help='总损失中 L_uni（唯一性辅助 BPR）系数；use_unique_aux 时有效')
    parser.add_argument('--loss_alpha', type=float, default=1.0,
                        help='总损失中 L_par（并联辅助 BPR）系数')
    parser.add_argument('--gate_tau', type=float, default=0.2,
                        help='门控 softmax(W2 h / tau) 的温度 tau')
    parser.add_argument('--use_gate_s_proj', action='store_true', default=False,
                        help='门控中 S 是否按 PDF 做 P→Z 投影；关闭则 S 直接用并联 P^k')
    parser.add_argument('--use_unique_aux', action='store_true', default=False,
                        help='是否启用 L_uni（辅助与目标行为 Z 差分上的 BPR）')
    parser.add_argument('--use_transform', action='store_true', default=False,
                        help='启用级联中的矩阵变换（matrix transform）')




    args = parser.parse_args()#获取参数
    if args.data_name == 'tmall':
        args.data_path = './data/Tmall'
        args.behaviors = ['click', 'collect', 'cart', 'buy']
        args.layers =  [args.cascade_layers] * len(args.behaviors)
        args.parallel_layers = [args.parallel_layers] * len(args.behaviors)
        args.model_name = 'Tmall'
    elif args.data_name == 'tmall_cold':
        args.data_path = 'data/Tmall_cold_all'
        args.behaviors = ['click', 'cart', 'collect', 'buy']
        args.model_name = 'Tmall_cold_all'
    elif args.data_name == 'beibei':
        args.data_path = './data/beibei'
        args.behaviors = ['view', 'cart', 'buy']
        args.layers =  [args.cascade_layers] * len(args.behaviors)
        args.parallel_layers = [args.parallel_layers] * len(args.behaviors)
        args.model_name = 'beibei'
    elif args.data_name == 'beibei_cold':
        args.data_path = './data/beibei_cold_all'
        args.behaviors = ['view', 'cart', 'buy']
        args.layers =  [args.cascade_layers] * len(args.behaviors)
        args.parallel_layers = [args.parallel_layers] * len(args.behaviors)
        args.model_name = 'beibei'
    elif args.data_name == 'jdata':
        args.data_path = './data/jdata'
        args.behaviors = ['view', 'collect', 'cart', 'buy']
        args.layers =  [args.cascade_layers] * len(args.behaviors)
        args.parallel_layers = [args.parallel_layers] * len(args.behaviors)
        args.model_name = 'jdata'
    elif args.data_name == 'JD':
        args.data_path = './data/JD'
        args.behaviors = ['click', 'collect', 'cart', 'buy']
        args.layers =  [args.cascade_layers] * len(args.behaviors)
        args.parallel_layers = [args.parallel_layers] * len(args.behaviors)
        args.model_name = 'JD'
    elif args.data_name == 'UB':
        args.data_path = './data/UB'
        args.behaviors = ['click', 'collect', 'cart', 'buy']
        args.layers =  [args.cascade_layers] * len(args.behaviors)
        args.parallel_layers = [args.parallel_layers] * len(args.behaviors)
        args.model_name = 'UB'
    else:
        raise Exception('data_name cannot be None')

    TIME = time.strftime("%Y-%m-%d %H_%M_%S", time.localtime())
    args.TIME = TIME
    logfile = '{}_enb_{}_{}'.format(args.model_name, args.embedding_size, TIME)
    args.train_writer = SummaryWriter('./log/train/' + logfile)#训练Loss 曲线
    args.test_writer = SummaryWriter('./log/test/' + logfile)#测试Loss 曲线
    logger.add('./log/{}/{}.log'.format(args.model_name, logfile), encoding='utf-8')#日志

    start = time.time()
    dataset = DataSet(args)
    model = CRGCN(args, dataset)

    logger.info(args.__str__())
    logger.info(model)
    trainer = Trainer(model, dataset, args)
    trainer.train_model()
    # trainer.evaluate(0, 12, dataset.test_dataset(), dataset.test_interacts, dataset.test_gt_length, args.test_writer)
    logger.info('train end total cost time: {}'.format(time.time() - start))



