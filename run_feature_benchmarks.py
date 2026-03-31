#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
批量运行 main.py：固定 cascade_layers=1、parallel_layers=1，按给定消融实验自动组合开关。

当前实验组合（其余超参数使用 main.py 默认值）:
  E0  Baseline：所有模块关闭（无并行、无矩阵变化、无门控）
  E1  仅级联矩阵变化：只打开 --use_transform
  E2  并行，无投影、无矩阵变化：--use_parallel_gcn
  E3  并行 + 投影 + 级联矩阵变化：--use_parallel_gcn --use_parallel_projection --use_transform
  E4  并行 + 投影 + 门控（门控不投影、无矩阵变化）：
        --use_parallel_gcn --use_parallel_projection --use_gate
  E5  并行 + 投影 + 门控（门控使用 P→Z 投影，且有级联矩阵变化）：
        --use_parallel_gcn --use_parallel_projection --use_gate --use_gate_s_proj --use_transform

日志写入 experiment_logs/<数据集名>/。

用法:
  python run_feature_benchmarks.py
  python run_feature_benchmarks.py --device cuda:0 --only UB
  python run_feature_benchmarks.py --dry-run
  python run_feature_benchmarks.py --parallel-datasets --device cuda:0 --device-ub cuda:1
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# 数据集与 main.py 中 data_name 一致
DATASETS = ("JD", "UB")

# 固定层数为 1；其余超参数使用 main.py 中的默认值（如 alpha/beta 等）
BASE_ARGS = [
    "--cascade_layers",
    "1",
    "--parallel_layers",
    "1",
]

EXPERIMENTS: list[dict] = [
    # E0：所有模块关闭（无并行、无矩阵变化、无门控）
    {
        "name": "E0_baseline_all_off",
        "extra": [],
    },
    # E1：仅开启级联中的矩阵变换
    {
        "name": "E1_cascade_transform_only",
        "extra": ["--use_transform"],
    },
    # E2：开启并行分支，不做并行投影，也不做矩阵变换
    {
        "name": "E2_parallel_no_proj_no_transform",
        "extra": [
            "--use_parallel_gcn",
        ],
    },
    # E3：开启并行 + 并行投影 + 级联矩阵变换
    {
        "name": "E3_parallel_with_proj_and_transform",
        "extra": [
            "--use_parallel_gcn",
            "--use_parallel_projection",
            "--use_transform",
        ],
    },
    # E4：开启并行 + 并行投影 + 门控；门控侧不做 P→Z 投影，也不叠加矩阵变换
    {
        "name": "E4_parallel_with_proj_gate_no_P2Z_no_transform",
        "extra": [
            "--use_parallel_gcn",
            "--use_parallel_projection",
            "--use_gate",
        ],
    },
    # E5：开启并行 + 并行投影 + 门控；门控侧做 P→Z 投影，且有级联矩阵变换
    {
        "name": "E5_parallel_with_proj_gate_P2Z_with_transform",
        "extra": [
            "--use_parallel_gcn",
            "--use_parallel_projection",
            "--use_gate",
            "--use_gate_s_proj",
            "--use_transform",
        ],
    },
]


def _slug(s: str) -> str:
    s = re.sub(r"[^\w.\-]+", "_", s.strip())
    return re.sub(r"_+", "_", s).strip("_") or "run"


def build_cmd(
    data_name: str,
    device: str,
    experiment_extra: list[str],
) -> list[str]:
    return (
        [sys.executable, str(ROOT / "main.py"), "--data_name", data_name, "--device", device]
        + BASE_ARGS
        + experiment_extra
    )


def run_one(
    data_name: str,
    exp_name: str,
    extra: list[str],
    device: str,
    log_root: Path,
    dry_run: bool,
) -> int:
    log_root.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    safe_exp = _slug(exp_name)
    log_file = log_root / f"{ts}__{safe_exp}__{data_name}.log"

    cmd = build_cmd(data_name, device, extra)
    header = (
        f"# started: {datetime.now().isoformat(timespec='seconds')}\n"
        f"# cwd: {ROOT}\n"
        f"# command: {' '.join(cmd)}\n"
        f"# dataset: {data_name}  experiment: {exp_name}\n"
        f"{'=' * 72}\n"
    )
    if dry_run:
        print("[dry-run]", " ".join(cmd))
        print("  -> would log to:", log_file)
        return 0

    with open(log_file, "w", encoding="utf-8") as fp:
        fp.write(header)
        fp.flush()
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            stdout=fp,
            stderr=subprocess.STDOUT,
            text=True,
        )
    return proc.returncode


def _device_for_dataset(ds: str, device: str, device_jd: str | None, device_ub: str | None) -> str:
    if ds == "JD" and device_jd:
        return device_jd
    if ds == "UB" and device_ub:
        return device_ub
    return device


def run_dataset_all_experiments(
    ds: str,
    device: str,
    base_log: Path,
    dry_run: bool,
) -> list[tuple[str, str, int]]:
    """顺序跑完该数据集下全部 EXPERIMENTS；供主进程或子进程调用。"""
    failed: list[tuple[str, str, int]] = []
    out_dir = base_log / ds
    for exp in EXPERIMENTS:
        name = exp["name"]
        extra = list(exp.get("extra", []))
        code = run_one(ds, name, extra, device, out_dir, dry_run)
        if code != 0:
            failed.append((ds, name, code))
        elif not dry_run:
            print(f"ok  {ds}  {name}  exit={code}", flush=True)
    return failed


def main() -> None:
    ap = argparse.ArgumentParser(description="批量跑 main 并保存按数据集分目录的日志")
    ap.add_argument("--device", type=str, default="cuda:0", help="传给 main.py 的默认 --device")
    ap.add_argument(
        "--device-jd",
        type=str,
        default=None,
        help="仅 JD 使用的设备；不设则与 --device 相同",
    )
    ap.add_argument(
        "--device-ub",
        type=str,
        default=None,
        help="仅 UB 使用的设备；不设则与 --device 相同（并行两数据集时建议与 JD 错开）",
    )
    ap.add_argument(
        "--parallel-datasets",
        action="store_true",
        help="同时跑多个数据集时，每个数据集在独立进程中顺序跑实验（JD/UB 可并行）",
    )
    ap.add_argument(
        "--log-root",
        type=str,
        default="experiment_logs",
        help="日志根目录，其下为各数据集子文件夹",
    )
    ap.add_argument(
        "--only",
        type=str,
        default=None,
        choices=list(DATASETS),
        help="只跑指定数据集（JD 或 UB）",
    )
    ap.add_argument("--dry-run", action="store_true", help="只打印命令，不执行")
    args = ap.parse_args()

    datasets = [args.only] if args.only else list(DATASETS)
    base_log = (ROOT / args.log_root).resolve()

    use_parallel = args.parallel_datasets and len(datasets) > 1

    failed: list[tuple[str, str, int]] = []
    if use_parallel:
        with ProcessPoolExecutor(max_workers=len(datasets)) as ex:
            futures = {
                ex.submit(
                    run_dataset_all_experiments,
                    ds,
                    _device_for_dataset(ds, args.device, args.device_jd, args.device_ub),
                    base_log,
                    args.dry_run,
                ): ds
                for ds in datasets
            }
            for fut in as_completed(futures):
                failed.extend(fut.result())
    else:
        for ds in datasets:
            dev = _device_for_dataset(ds, args.device, args.device_jd, args.device_ub)
            failed.extend(run_dataset_all_experiments(ds, dev, base_log, args.dry_run))

    if failed:
        print("以下运行非零退出:", file=sys.stderr)
        for ds, name, code in failed:
            print(f"  {ds}  {name}  exit={code}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
