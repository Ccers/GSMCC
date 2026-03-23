#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @File  : data_process.py
# @Author:
# @Date  : 2021/11/1 10:30
# @Desc  :
#此版本将既能兼容未来可能有数据的 cart_train，又能现在利用 cart_valid合起来了

import json
import os
import random
import shutil

import numpy as np
from loguru import logger
import scipy.sparse as sp


def generate_dict(path, file):
    user_interaction = {}
    with open(os.path.join(path, file)) as f:
        data = f.readlines()
        for row in data:
            user, item = row.strip().split()
            user, item = int(user), int(item)

            if user not in user_interaction:
                user_interaction[user] = [item]
            elif item not in user_interaction[user]:
                user_interaction[user].append(item)
    return user_interaction
@logger.catch()
def generate_interact(path):
    # ==========================================
    # 1. Target Data (购买目标 - 核心标签)
    # ==========================================
    print("Processing Target Data (as Buy)...")
    if os.path.exists(os.path.join(path, 'target_train')):
        # 这里的 target_train 是原来的 buy.txt
        buy_dict = generate_dict(path, 'target_train')
        with open(os.path.join(path, 'buy_dict.txt'), 'w', encoding='utf-8') as f:
            f.write(json.dumps(buy_dict))
        shutil.copyfile(os.path.join(path, 'buy_dict.txt'), os.path.join(path, 'train_dict.txt'))
    else:
        print("Error: target_train not found!")
        return

    # ==========================================
    # 2. Click Data (点击历史 - 核心特征)
    # ==========================================
    print("Processing Click Data...")
    if os.path.exists(os.path.join(path, 'click_train')):
        click_dict = generate_dict(path, 'click_train')
        # 排序去重
        for k, v in click_dict.items():
            click_dict[k] = sorted(list(set(v)))
            
        with open(os.path.join(path, 'click_dict.txt'), 'w', encoding='utf-8') as f:
            f.write(json.dumps(click_dict))
        
        # 同时也作为 all_train_interact 的一部分
        with open(os.path.join(path, 'all_train_interact_dict.txt'), 'w', encoding='utf-8') as f:
            f.write(json.dumps(click_dict))
    else:
        with open(os.path.join(path, 'click_dict.txt'), 'w', encoding='utf-8') as f:
            f.write(json.dumps({}))

    # ==========================================
    # 3. Cart Data (购物车 - 辅助特征)
    # 修改点：同时尝试读取 cart_train 和 cart_valid 并合并
    # ==========================================
    print("Processing Cart Data...")
    cart_dict = {}
    
    # (A) 尝试读 cart_train (即使为空也读一下，防止未来有数据)
    if os.path.exists(os.path.join(path, 'cart_train')):
        try:
            cart_train_data = generate_dict(path, 'cart_train')
            if cart_train_data:
                print(f"  - Found cart_train data ({len(cart_train_data)} users).")
                for u, items in cart_train_data.items():
                    if u not in cart_dict: cart_dict[u] = []
                    cart_dict[u].extend(items)
            else:
                print("  - cart_train is empty, skipping.")
        except Exception:
            print("  - Error reading cart_train, skipping.")

    # (B) 读取 cart_valid 补充进来
    # if os.path.exists(os.path.join(path, 'cart_valid')):
    #     print("  - Merging cart_valid data as features...")
    #     cart_valid_data = generate_dict(path, 'cart_valid')
    #     for u, items in cart_valid_data.items():
    #         if u not in cart_dict: cart_dict[u] = []
    #         cart_dict[u].extend(items)
            
    # # 去重
    # for u in cart_dict:
    #     cart_dict[u] = list(set(cart_dict[u]))

    with open(os.path.join(path, 'cart_dict.txt'), 'w', encoding='utf-8') as f:
        f.write(json.dumps(cart_dict))

    # ==========================================
    # 4. Favourite Data (收藏 - 辅助特征)
    # ==========================================
    print("Processing Favourite Data...")
    collect_dict = {}
    if os.path.exists(os.path.join(path, 'favourite_train')):
        collect_dict = generate_dict(path, 'favourite_train')
    
    with open(os.path.join(path, 'collect_dict.txt'), 'w', encoding='utf-8') as f:
        f.write(json.dumps(collect_dict))

    # ==========================================
    # 5. Validation & Test Data
    # ==========================================
    print("Processing Validation Data...")
    if os.path.exists(os.path.join(path, 'target_valid')):
        validation_dict = generate_dict(path, 'target_valid')
        with open(os.path.join(path, 'validation_dict.txt'), 'w', encoding='utf-8') as f:
            f.write(json.dumps(validation_dict))

    print("Processing Test Data...")
    if os.path.exists(os.path.join(path, 'target_test')):
        test_dict = generate_dict(path, 'target_test')
        with open(os.path.join(path, 'test_dict.txt'), 'w', encoding='utf-8') as f:
            f.write(json.dumps(test_dict))

    print("Data processing finished.")
def generate_all_interact(path):
    all_dict = {}
    files = ['click', 'cart', 'collect', 'buy']
    for file in files:
        with open(os.path.join(path, file+'_dict.txt')) as r:
            data = json.load(r)
            for k, v in data.items():
                if all_dict.get(k, None) is None:
                    all_dict[k] = v
                else:
                    total = all_dict[k]
                    total.extend(v)
                    all_dict[k] = sorted(list(set(total)))
        with open(os.path.join(path, 'all.txt'), 'w') as w1, open(os.path.join(path, 'all_dict.txt'), 'w') as w2:
            for k, v in all_dict.items():
                for i in v:
                    w1.write('{} {}\n'.format(int(k), i))
            w2.write(json.dumps(all_dict))


if __name__ == '__main__':
    path = '.'
    generate_interact(path)
    generate_all_interact(path)


