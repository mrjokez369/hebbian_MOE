"""
画两张图（v1: min_k=1, v2: min_k=3）：
  每张图有9条曲线（layers 19-27），x轴=epoch，y轴=avg_active_experts（val集）
"""
import re, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

LOG = '/project/cy324/gz72/Research_2025_down/DeepSeek_Distillation/logs'
OUT = '/project/cy324/gz72/Research_2025_down/DeepSeek_Distillation'

def parse_avg_k_per_epoch(fname):
    """返回 [(epoch, avg_k), ...] 只取 Validation 段的 avg_active_experts"""
    path = os.path.join(LOG, fname)
    if not os.path.exists(path):
        return []
    txt = open(path).read()

    records = []
    # 按 epoch 块分割
    epoch_blocks = re.split(r'={4,}\nEpoch (\d+)/\d+\n={4,}', txt)
    # epoch_blocks[0] = header, then alternates: epoch_num, block_text
    i = 1
    while i + 1 < len(epoch_blocks):
        ep = int(epoch_blocks[i])
        block = epoch_blocks[i+1]
        # 找 Validation Results 之后的 avg_active_experts
        val_part = re.split(r'Validation Results:', block)
        if len(val_part) > 1:
            m = re.search(r'avg_active_experts:\s*([\d.]+)', val_part[1])
            if m:
                records.append((ep, float(m.group(1))))
        i += 2
    return records

jobs = {
    'v1 (min_k=1)': ('843976', 'tab:blue'),
    'v2 (min_k=3)': ('844398', 'tab:red'),
}

fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=False)
colors = plt.cm.tab10.colors

for ax, (label, (job, _)) in zip(axes, jobs.items()):
    all_final_k = []
    for i in range(9):
        layer = 19 + i
        fname = f'ds_adaptive_{job}_{i}.out'
        records = parse_avg_k_per_epoch(fname)
        if not records:
            print(f"  Warning: no data for {fname}")
            continue
        epochs = [r[0] for r in records]
        avg_ks = [r[1] for r in records]
        final_k = avg_ks[-1]
        all_final_k.append(final_k)
        ax.plot(epochs, avg_ks, color=colors[i], linewidth=1.5,
                label=f'L{layer} (final={final_k:.2f})')

    mean_final = np.mean(all_final_k) if all_final_k else 0
    ax.set_title(f'Adaptive-K {label}\nMean final avg_k = {mean_final:.2f}', fontsize=13)
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Avg activated experts (val)', fontsize=11)
    ax.axhline(30, color='black', linestyle='--', linewidth=1, alpha=0.5, label='top-K=30 (DeepSeek)')
    ax.legend(fontsize=8, loc='upper right', ncol=2)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

plt.suptitle('Adaptive-K: Average activated experts per token over training epochs', fontsize=14, y=1.01)
plt.tight_layout()
out_path = os.path.join(OUT, 'adaptive_k_curve.png')
plt.savefig(out_path, dpi=150, bbox_inches='tight')
print(f"Saved: {out_path}")
