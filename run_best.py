import subprocess
import sys
import itertools
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

# 公共固定参数
BASE_CMD = [sys.executable, "main.py"]  # 等价于 python main.py

common_args = [
    "--device=cuda:0",
    # "--use_parallel_gcn",  # 有这个开关，就启用并联
]

# 需要测试的配置
# 超参数范围
lr_list = [1e-2, 3e-3, 1e-3, 1e-4]
reg_list = [1e-2, 1e-3, 3e-4, 1e-4]
# 数据集列表
datasets = ["JD", "UB"]

def ensure_result_dirs():
    """确保结果目录存在"""
    base_dir = Path("best_result")
    base_dir.mkdir(exist_ok=True)
    
    for dataset in datasets:
        dataset_dir = base_dir / dataset
        dataset_dir.mkdir(exist_ok=True)
        
        # 确保日志目录存在
        log_dir = dataset_dir / "logs"
        log_dir.mkdir(exist_ok=True)
        
    return base_dir

def run_one(data_name, lr, reg_weight, result_base_dir):
    cmd = BASE_CMD + common_args + [
        f"--data_name={data_name}",
        f"--cascade_layers={1}",
        f"--parallel_layers={1}",
        f"--reg_weight={reg_weight}",
        f"--lr={lr}",
        f"--alpha={0}",
        f"--beta={0}",
    ]
    
    # 构造日志文件名
    log_filename = f"log_lr{lr}_reg{reg_weight}.txt"
    log_path = result_base_dir / data_name / "logs" / log_filename
    
    print("\n" + "="*50)
    print(f"Dataset: {data_name} | lr={lr} | reg_weight={reg_weight}")
    print(f"Log file: {log_path}")
    print("Running:", " ".join(cmd))
    print("="*50 + "\n")
    
    # 运行命令并将输出重定向到日志文件
    with open(log_path, 'w') as log_file:
        subprocess.run(cmd, stdout=log_file, stderr=subprocess.STDOUT, text=True, check=True)
    
    # 同时在控制台显示简略信息
    print(f"[INFO] {data_name} lr={lr} reg={reg_weight} 已完成，日志已保存至: {log_path}\n")

if __name__ == "__main__":
    # 确保目录结构存在
    result_base_dir = ensure_result_dirs()

    print(f"\n{'#'*60}")
    print("开始并行测试数据集: JD + UB")
    print(f"日志保存路径: {result_base_dir}/<dataset>/logs/")
    print(f"{'#'*60}\n")

    # 每组超参数下，JD 与 UB 同时运行
    for lr, reg in itertools.product(lr_list, reg_list):
        print(f"\n[GROUP] 开始并行组: lr={lr}, reg_weight={reg}")
        with ProcessPoolExecutor(max_workers=len(datasets)) as executor:
            future_to_ds = {
                executor.submit(run_one, data_name, lr, reg, result_base_dir): data_name
                for data_name in datasets
            }

            for future in as_completed(future_to_ds):
                data_name = future_to_ds[future]
                try:
                    future.result()
                except subprocess.CalledProcessError as e:
                    print(f"[ERROR] 运行失败: {data_name} lr={lr} reg={reg}")
                    print(f"错误信息: {e}")
                except Exception as e:
                    print(f"[ERROR] 运行异常: {data_name} lr={lr} reg={reg}")
                    print(f"异常信息: {e}")
    
    print("\n" + "="*60)
    print("所有测试已完成!")
    print(f"结果日志保存在: {result_base_dir.absolute()}/")
    for dataset in datasets:
        print(f"  {dataset}: {result_base_dir.absolute()}/{dataset}/logs/")
    print("="*60)