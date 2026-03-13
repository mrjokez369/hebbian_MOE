#!/usr/bin/env python3
"""检查本地缓存的 C4 数据集规模"""

import os
import glob

DATA_DIR = "/project/cy324/gz72/Research_2025_down/DeepSeek_Distillation/model/datasets/allenai___c4/en/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2"

# 统计 shard 文件数量和大小
train_shards = sorted(glob.glob(os.path.join(DATA_DIR, "c4-train-*.arrow")))
val_shards = sorted(glob.glob(os.path.join(DATA_DIR, "c4-validation-*.arrow")))

print(f"Train shards: {len(train_shards)}")
print(f"Val shards:   {len(val_shards)}")

train_size = sum(os.path.getsize(f) for f in train_shards)
val_size = sum(os.path.getsize(f) for f in val_shards)
print(f"Train total size: {train_size / 1e9:.1f} GB")
print(f"Val total size:   {val_size / 1e9:.1f} GB")

# 抽样读取几个 shard 统计行数（避免 OOM）
import pyarrow as pa


def read_arrow_table(path):
    """兼容 Arrow File 和 Stream 两种格式"""
    try:
        return pa.ipc.open_file(path).read_all()
    except pa.lib.ArrowInvalid:
        with open(path, "rb") as f:
            return pa.ipc.open_stream(f).read_all()


sample_shards = train_shards[:3]  # 只读前 3 个 shard
rows_per_shard = []
for path in sample_shards:
    table = read_arrow_table(path)
    rows_per_shard.append(table.num_rows)
    print(f"  {os.path.basename(path)}: {table.num_rows:,} rows")
    del table

avg_rows = sum(rows_per_shard) / len(rows_per_shard)
est_total_train = int(avg_rows * len(train_shards))

# Validation
val_rows = 0
for path in val_shards:
    table = read_arrow_table(path)
    val_rows += table.num_rows
    print(f"  {os.path.basename(path)}: {table.num_rows:,} rows")
    del table

print()
print("=" * 50)
print(f"Estimated total train samples: ~{est_total_train:,}")
print(f"Total validation samples:       {val_rows:,}")
print(f"Avg rows per train shard:       {int(avg_rows):,}")
print("=" * 50)

# 当前脚本使用量 vs 可用量
current_train = 2048
print(f"\nCurrent script uses:  {current_train:,} train samples")
print(f"Available:            ~{est_total_train:,} train samples")
print(f"Utilization:          {current_train / est_total_train * 100:.4f}%")
