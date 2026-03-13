import re, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

LOG = '/project/cy324/gz72/Research_2025_down/DeepSeek_Distillation/logs'
OUT = '/project/cy324/gz72/Research_2025_down/DeepSeek_Distillation'

def parse_avg_k_per_epoch(fname):
    path = os.path.join(LOG, fname)
    if not os.path.exists(path): return []
    txt = open(path).read()
    records = []
    blocks = re.split(r'={4,}\nEpoch (\d+)/\d+\n={4,}', txt)
    i = 1
    while i + 1 < len(blocks):
        ep = int(blocks[i])
        block = blocks[i+1]
        val_part = re.split(r'Validation Results:', block)
        if len(val_part) > 1:
            m = re.search(r'avg_active_experts:\s*([\d.]+)', val_part[1])
            if m:
                # subtract 2 shared experts → routed k only
                records.append((ep, float(m.group(1)) - 2.0))
        i += 2
    return records

jobs = [
    ('v1 (min_k=1)', '843976', 'Blues'),
    ('v2 (min_k=3)', '844398', 'Reds'),
]
num_shared = 2

fig, axes = plt.subplots(2, 2, figsize=(16, 10))

for col, (label, job, cmap_name) in enumerate(jobs):
    cmap = plt.get_cmap(cmap_name)
    colors = [cmap(0.35 + 0.07*i) for i in range(9)]

    all_records = []
    for i in range(9):
        layer = 19 + i
        fname = f'ds_adaptive_{job}_{i}.out'
        records = parse_avg_k_per_epoch(fname)
        if records:
            all_records.append((layer, records))

    # Full curve (top)
    ax = axes[0][col]
    for (layer, records), c in zip(all_records, colors):
        epochs = [r[0] for r in records]
        ks = [r[1] for r in records]
        ax.plot(epochs, ks, color=c, linewidth=1.4, label=f'L{layer} (={ks[-1]:.2f})')
    ax.axhline(30, color='black', linestyle='--', lw=1, alpha=0.4, label='top-30 (DeepSeek)')
    ax.axhline(num_shared, color='gray', linestyle=':', lw=1, alpha=0.5, label='min limit')
    mean_final = np.mean([r[-1][1] for _,r in all_records])
    ax.set_title(f'Adaptive-K {label} — Full training\nMean final routed-k = {mean_final:.2f}', fontsize=12)
    ax.set_xlabel('Epoch'); ax.set_ylabel('Avg routed experts (val, excl. shared)')
    ax.legend(fontsize=7.5, loc='upper right', ncol=2)
    ax.grid(True, alpha=0.3); ax.set_ylim(bottom=0, top=32)

    # Zoomed first 20 epochs (bottom)
    ax2 = axes[1][col]
    for (layer, records), c in zip(all_records, colors):
        ep20 = [(e, k) for e, k in records if e <= 20]
        if ep20:
            ax2.plot([r[0] for r in ep20], [r[1] for r in ep20],
                     color=c, linewidth=1.8, marker='o', markersize=3,
                     label=f'L{layer}')
    ax2.axhline(30, color='black', linestyle='--', lw=1, alpha=0.4)
    ax2.set_title(f'Adaptive-K {label} — First 20 epochs (zoomed)', fontsize=12)
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('Avg routed experts (val)')
    ax2.legend(fontsize=7.5, loc='upper right', ncol=2)
    ax2.grid(True, alpha=0.3); ax2.set_ylim(bottom=0, top=16)

plt.suptitle('Adaptive-K: avg routed k per token over training (2 shared experts excluded)', fontsize=13, y=1.01)
plt.tight_layout()
out_path = os.path.join(OUT, 'adaptive_k_curve_v2.png')
plt.savefig(out_path, dpi=150, bbox_inches='tight')
print(f"Saved: {out_path}")
