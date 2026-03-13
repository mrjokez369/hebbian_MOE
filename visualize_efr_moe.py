"""
EFR-MoE可视化工具

可视化：
1. 能量场分布（原始 + 平滑）
2. 峰检测结果
3. 激活半径
4. Expert激活权重
5. 峰级注意力模式
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import seaborn as sns
from typing import Optional, Dict, List
import os

from efr_moe import EFRMoE


def visualize_energy_field(
    model: EFRMoE,
    x: torch.Tensor,
    sample_idx: int = 0,
    save_path: Optional[str] = None,
    title: Optional[str] = None
):
    """
    可视化单个样本的能量场和峰检测

    Args:
        model: EFR-MoE模型
        x: 输入张量 (batch_size, d_model)
        sample_idx: 要可视化的样本索引
        save_path: 保存路径
        title: 图表标题
    """
    model.eval()

    with torch.no_grad():
        # Forward并获取调试信息
        _, debug = model(x, return_debug_info=True)

    # 提取数据
    u = debug['energy_field'][sample_idx].cpu().numpy()
    u_smooth = debug['energy_smooth'][sample_idx].cpu().numpy()
    peak_indices = debug['peak_indices'][sample_idx].cpu().numpy()
    peak_scores = debug['peak_scores'][sample_idx].cpu().numpy()
    peakness = debug['peakness'][sample_idx].cpu().numpy()
    radius = debug['radius'][sample_idx].cpu().numpy()
    peak_weights = debug['peak_weights'][sample_idx].cpu().numpy()

    num_experts = len(u)
    expert_positions = np.arange(num_experts)

    # 创建图表
    fig, axes = plt.subplots(4, 1, figsize=(14, 12))

    # === 子图1: 原始能量场 vs 平滑能量场 ===
    ax = axes[0]

    ax.plot(expert_positions, u, 'o-', label='Raw Energy', alpha=0.6, linewidth=1.5)
    ax.plot(expert_positions, u_smooth, 's-', label='Smoothed Energy', linewidth=2)

    # 标记峰位置
    for peak_idx, peak_score in zip(peak_indices, peak_scores):
        ax.axvline(peak_idx, color='red', linestyle='--', alpha=0.5)
        ax.scatter([peak_idx], [u_smooth[peak_idx]], s=200, c='red',
                  marker='*', edgecolors='black', linewidths=1.5, zorder=5,
                  label='Peak' if peak_idx == peak_indices[0] else '')

    ax.set_xlabel('Expert Position', fontsize=11)
    ax.set_ylabel('Energy', fontsize=11)
    ax.set_title('Energy Field Distribution', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # === 子图2: 峰值性（Peakness）和激活半径 ===
    ax = axes[1]

    # 峰值性
    ax.bar(expert_positions, peakness, alpha=0.6, label='Peakness', color='steelblue')

    # 双Y轴显示激活半径
    ax2 = ax.twinx()
    ax2.plot(expert_positions, radius, 'ro-', label='Activation Radius', linewidth=2)

    # 标记峰位置和半径
    for peak_idx in peak_indices:
        peak_radius = radius[peak_idx]
        # 绘制激活区域
        ax.axvspan(peak_idx - peak_radius, peak_idx + peak_radius,
                  alpha=0.2, color='yellow', label='Activation Zone' if peak_idx == peak_indices[0] else '')

    ax.set_xlabel('Expert Position', fontsize=11)
    ax.set_ylabel('Peakness', fontsize=11)
    ax2.set_ylabel('Activation Radius', fontsize=11, color='red')
    ax2.tick_params(axis='y', labelcolor='red')
    ax.set_title('Peak Detection and Activation Radius', fontsize=12, fontweight='bold')

    # 合并图例
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

    ax.grid(True, alpha=0.3)

    # === 子图3: 每个峰对experts的权重 ===
    ax = axes[2]

    num_peaks = peak_weights.shape[0]

    # 为每个峰绘制权重分布
    for i, peak_idx in enumerate(peak_indices):
        weights = peak_weights[i]
        offset = i * 0.2  # 错开显示
        ax.bar(expert_positions + offset, weights, width=0.2,
              alpha=0.7, label=f'Peak {i+1} (pos={peak_idx})')

    ax.set_xlabel('Expert Position', fontsize=11)
    ax.set_ylabel('Expert Weight', fontsize=11)
    ax.set_title('Peak-to-Expert Routing Weights', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # === 子图4: 峰聚合权重 ===
    ax = axes[3]

    agg_weights = debug['aggregation_weights'][sample_idx].cpu().numpy()
    peak_labels = [f'Peak {i+1}\n(pos={idx})' for i, idx in enumerate(peak_indices)]

    colors = plt.cm.viridis(np.linspace(0, 1, num_peaks))
    bars = ax.bar(range(num_peaks), agg_weights, color=colors, edgecolor='black', linewidth=1.5)

    # 标注数值
    for bar, weight in zip(bars, agg_weights):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, height + 0.01,
               f'{weight:.3f}', ha='center', va='bottom', fontweight='bold')

    ax.set_xticks(range(num_peaks))
    ax.set_xticklabels(peak_labels)
    ax.set_ylabel('Aggregation Weight', fontsize=11)
    ax.set_title('Peak-Level Aggregation Weights', fontsize=12, fontweight='bold')
    ax.set_ylim(0, max(agg_weights) * 1.2)
    ax.grid(True, alpha=0.3, axis='y')

    # 总标题
    if title is None:
        title = f'EFR-MoE Visualization (Sample {sample_idx})'
    fig.suptitle(title, fontsize=14, fontweight='bold', y=0.995)

    plt.tight_layout(rect=[0, 0, 1, 0.99])

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved to {save_path}")
    else:
        plt.show()

    plt.close()


def visualize_batch_patterns(
    model: EFRMoE,
    x_batch: torch.Tensor,
    labels: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    max_samples: int = 12
):
    """
    可视化batch中多个样本的能量场模式

    Args:
        model: EFR-MoE模型
        x_batch: (batch_size, d_model)
        labels: 每个样本的标签
        save_path: 保存路径
        max_samples: 最多可视化的样本数
    """
    model.eval()
    batch_size = min(x_batch.size(0), max_samples)

    with torch.no_grad():
        _, debug = model(x_batch, return_debug_info=True)

    # 子图布局
    n_cols = 4
    n_rows = (batch_size + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 3))
    if batch_size == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    num_experts = debug['energy_smooth'].size(1)
    expert_positions = np.arange(num_experts)

    for idx in range(batch_size):
        ax = axes[idx]

        u_smooth = debug['energy_smooth'][idx].cpu().numpy()
        peak_indices = debug['peak_indices'][idx].cpu().numpy()
        radius = debug['radius'][idx].cpu().numpy()

        # 绘制平滑能量场
        ax.plot(expert_positions, u_smooth, 'b-', linewidth=2)

        # 标记峰和激活区域
        for peak_idx in peak_indices:
            peak_radius = radius[peak_idx]
            ax.axvspan(peak_idx - peak_radius, peak_idx + peak_radius,
                      alpha=0.3, color='yellow')
            ax.scatter([peak_idx], [u_smooth[peak_idx]], s=150, c='red',
                      marker='*', edgecolors='black', linewidths=1.5, zorder=5)

        # 标题
        label = labels[idx] if labels and idx < len(labels) else f'Sample {idx}'
        num_peaks = len(peak_indices)
        ax.set_title(f'{label} ({num_peaks} peaks)', fontsize=10)

        ax.set_xlabel('Expert Position', fontsize=9)
        ax.set_ylabel('Energy', fontsize=9)
        ax.grid(True, alpha=0.3)

    # 隐藏多余子图
    for idx in range(batch_size, len(axes)):
        axes[idx].axis('off')

    plt.suptitle('Energy Field Patterns Across Batch', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved to {save_path}")
    else:
        plt.show()

    plt.close()


def visualize_expert_usage_heatmap(
    model: EFRMoE,
    dataloader: torch.utils.data.DataLoader,
    task_labels: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    max_batches: int = 50
):
    """
    可视化不同任务下expert的激活频率热图

    Args:
        model: EFR-MoE模型
        dataloader: 数据加载器（需要返回(x, task_id)）
        task_labels: 任务标签
        save_path: 保存路径
        max_batches: 最多处理的batch数
    """
    model.eval()

    # 收集统计信息
    expert_activation_counts = {}  # task_id -> expert_counts
    task_counts = {}

    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(dataloader):
            if batch_idx >= max_batches:
                break

            if x.device != next(model.parameters()).device:
                x = x.to(next(model.parameters()).device)

            _, debug = model(x, return_debug_info=True)
            peak_weights = debug['peak_weights']  # (batch, num_peaks, num_experts)

            # 计算每个样本激活的expert
            # 激活定义：权重 > 阈值
            threshold = 0.01
            expert_activated = (peak_weights.sum(dim=1) > threshold).cpu().numpy()  # (batch, num_experts)

            for i in range(x.size(0)):
                task_id = y[i].item() if hasattr(y[i], 'item') else y[i]

                if task_id not in expert_activation_counts:
                    expert_activation_counts[task_id] = np.zeros(model.num_experts)
                    task_counts[task_id] = 0

                expert_activation_counts[task_id] += expert_activated[i]
                task_counts[task_id] += 1

    # 计算激活频率
    task_ids = sorted(expert_activation_counts.keys())
    num_tasks = len(task_ids)

    activation_freq = np.zeros((num_tasks, model.num_experts))
    for i, task_id in enumerate(task_ids):
        activation_freq[i] = expert_activation_counts[task_id] / task_counts[task_id]

    # 可视化
    plt.figure(figsize=(14, max(6, num_tasks * 0.5)))

    sns.heatmap(
        activation_freq,
        annot=True,
        fmt='.2f',
        cmap='YlOrRd',
        cbar_kws={'label': 'Activation Frequency'},
        xticklabels=[f'E{i}' for i in range(model.num_experts)],
        yticklabels=task_labels if task_labels else [f'Task {tid}' for tid in task_ids]
    )

    plt.xlabel('Expert Index', fontsize=12)
    plt.ylabel('Task', fontsize=12)
    plt.title('Expert Specialization: Activation Frequency by Task',
             fontsize=14, fontweight='bold')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved to {save_path}")
    else:
        plt.show()

    plt.close()

    return activation_freq


def plot_training_curves(
    history: Dict[str, List[float]],
    save_path: Optional[str] = None
):
    """
    绘制训练曲线

    Args:
        history: 训练历史（来自DistillationTrainer.train()）
        save_path: 保存路径
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(history['train_loss']) + 1)

    # 总损失
    ax = axes[0]
    ax.plot(epochs, history['train_loss'], 'o-', label='Train Loss', linewidth=2)
    if 'val_loss' in history and history['val_loss']:
        ax.plot(epochs, history['val_loss'], 's-', label='Val Loss', linewidth=2)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('Total Loss', fontsize=13, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 蒸馏损失
    ax = axes[1]
    ax.plot(epochs, history['train_distill'], 'o-', label='Train Distill Loss', linewidth=2)
    if 'val_distill' in history and history['val_distill']:
        ax.plot(epochs, history['val_distill'], 's-', label='Val Distill Loss', linewidth=2)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Distillation Loss', fontsize=12)
    ax.set_title('Distillation Loss (MSE)', fontsize=13, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.suptitle('Training Curves', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved to {save_path}")
    else:
        plt.show()

    plt.close()


if __name__ == "__main__":
    print("Testing EFR-MoE Visualization...")

    # 创建模型
    model = EFRMoE(
        d_model=512,
        d_ff=2048,
        num_experts=16,
        top_k_peaks=3
    )

    # 测试数据
    x = torch.randn(8, 512)

    # 可视化单个样本
    print("\n1. Visualizing single sample...")
    visualize_energy_field(
        model, x, sample_idx=0,
        save_path='efr_moe_single_sample.png',
        title='EFR-MoE Energy Field Visualization'
    )

    # 可视化batch模式
    print("\n2. Visualizing batch patterns...")
    labels = [f'Sample {i}' for i in range(8)]
    visualize_batch_patterns(
        model, x,
        labels=labels,
        save_path='efr_moe_batch_patterns.png'
    )

    # 创建模拟训练历史
    print("\n3. Plotting training curves...")
    history = {
        'train_loss': [1.5, 1.2, 0.9, 0.7, 0.5],
        'train_distill': [1.4, 1.1, 0.85, 0.65, 0.48],
        'val_loss': [1.6, 1.3, 1.0, 0.8, 0.6],
        'val_distill': [1.5, 1.2, 0.95, 0.75, 0.58]
    }
    plot_training_curves(history, save_path='training_curves.png')

    print("\n✓ Visualization tests completed!")
    print("  Generated files:")
    print("    - efr_moe_single_sample.png")
    print("    - efr_moe_batch_patterns.png")
    print("    - training_curves.png")
