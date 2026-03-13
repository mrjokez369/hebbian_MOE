"""
能量场可视化工具

用于可视化：
1. 能量场分布
2. 极大值点位置
3. 激活的experts及其权重
4. 不同任务的能量场模式
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from typing import Optional, List
import seaborn as sns

from energy_field_moe import EnergyField1DMoE, EnergyField2DMoE


def visualize_1d_energy_field(
    model: EnergyField1DMoE,
    x: torch.Tensor,
    sample_idx: int = 0,
    save_path: Optional[str] = None,
    title: Optional[str] = None
):
    """
    可视化1维能量场

    Args:
        model: EnergyField1DMoE模型
        x: 输入数据 (batch_size, input_dim)
        sample_idx: 要可视化的样本索引
        save_path: 保存路径
        title: 图表标题
    """
    model.eval()
    with torch.no_grad():
        # 获取能量场和调试信息
        _, debug = model(x, return_debug_info=True)

        energy = debug['energy_fields'][sample_idx].cpu().numpy()
        expert_mask = debug['expert_masks'][sample_idx].cpu().numpy()
        expert_weights = debug['expert_weights'][sample_idx].cpu().numpy()

        # 插值能量场
        positions = model.expert_positions.numpy()
        x_dense, y_dense, cs = model.interpolate_energy_field(
            debug['energy_fields'][sample_idx]
        )

        # 找到极大值点
        peak_positions, peak_energies, peak_indices = model.find_local_maxima(
            x_dense, y_dense
        )

        # 绘图
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

        # 上图：能量场分布
        ax1.plot(x_dense, y_dense, 'b-', linewidth=2, label='Interpolated Energy Field')
        ax1.scatter(positions, energy, c='red', s=100, zorder=5,
                   label='Discrete Expert Positions', alpha=0.7)

        # 标记极大值点
        ax1.scatter(peak_positions, peak_energies, c='green', s=200,
                   marker='*', zorder=6, label='Local Maxima', edgecolors='black')

        # 标记激活的experts
        activated_positions = positions[expert_mask]
        activated_energies = energy[expert_mask]
        ax1.scatter(activated_positions, activated_energies, c='orange',
                   s=150, marker='s', zorder=7, label='Activated Experts',
                   edgecolors='black', linewidths=2)

        ax1.set_xlabel('Expert Position in 1D Space', fontsize=12)
        ax1.set_ylabel('Energy', fontsize=12)
        ax1.set_title(title or 'Energy Field Distribution', fontsize=14, fontweight='bold')
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3)

        # 下图：激活的experts及其权重
        expert_indices = np.arange(len(positions))
        colors = ['orange' if mask else 'lightgray' for mask in expert_mask]
        bars = ax2.bar(expert_indices, expert_weights, color=colors, edgecolor='black')

        # 在激活的experts上标注权重
        for idx, (weight, mask) in enumerate(zip(expert_weights, expert_mask)):
            if mask:
                ax2.text(idx, weight + 0.01, f'{weight:.3f}',
                        ha='center', va='bottom', fontsize=9, fontweight='bold')

        ax2.set_xlabel('Expert Index', fontsize=12)
        ax2.set_ylabel('Normalized Weight', fontsize=12)
        ax2.set_title(f'Expert Activation Weights (Activated: {expert_mask.sum()})',
                     fontsize=14, fontweight='bold')
        ax2.set_xticks(expert_indices)
        ax2.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved to {save_path}")
        else:
            plt.show()

        plt.close()


def visualize_2d_energy_field(
    model: EnergyField2DMoE,
    x: torch.Tensor,
    sample_idx: int = 0,
    save_path: Optional[str] = None,
    title: Optional[str] = None
):
    """
    可视化2维能量场

    Args:
        model: EnergyField2DMoE模型
        x: 输入数据
        sample_idx: 样本索引
        save_path: 保存路径
        title: 图表标题
    """
    model.eval()
    with torch.no_grad():
        _, debug = model(x, return_debug_info=True)

        energy = debug['energy_fields'][sample_idx]
        expert_mask = debug['expert_masks'][sample_idx].cpu().numpy()
        expert_weights = debug['expert_weights'][sample_idx].cpu().numpy()

        # 插值能量场
        x_grid, y_grid, energy_grid = model.interpolate_energy_field_2d(energy)

        # 找到极大值点
        peak_positions, peak_energies = model.find_local_maxima_2d(
            energy_grid, x_grid, y_grid
        )

        # 绘图
        fig = plt.figure(figsize=(16, 5))

        # 左图：能量场热图（密集）
        ax1 = plt.subplot(1, 3, 1)
        xx, yy = np.meshgrid(x_grid, y_grid)
        contour = ax1.contourf(xx, yy, energy_grid, levels=20, cmap='viridis')
        plt.colorbar(contour, ax=ax1, label='Energy')

        # 标记expert位置
        positions = model.expert_positions.numpy()
        ax1.scatter(positions[:, 1], positions[:, 0], c='white',
                   s=50, marker='o', edgecolors='black', linewidths=1,
                   label='Expert Positions', alpha=0.7)

        # 标记极大值点
        if len(peak_positions) > 0:
            ax1.scatter(peak_positions[:, 1], peak_positions[:, 0],
                       c='red', s=200, marker='*', edgecolors='white',
                       linewidths=2, label='Local Maxima', zorder=5)

        ax1.set_xlabel('X Position')
        ax1.set_ylabel('Y Position')
        ax1.set_title('Interpolated Energy Field (Heatmap)')
        ax1.legend()

        # 中图：离散expert的能量值
        ax2 = plt.subplot(1, 3, 2)
        energy_np = energy.cpu().numpy()
        energy_reshaped = energy_np.reshape(model.grid_size)
        im = ax2.imshow(energy_reshaped, cmap='viridis', origin='lower',
                       extent=[0, 1, 0, 1], aspect='auto')
        plt.colorbar(im, ax=ax2, label='Energy')

        # 叠加网格和数值
        for i in range(model.grid_size[0]):
            for j in range(model.grid_size[1]):
                idx = i * model.grid_size[1] + j
                text_color = 'white' if energy_np[idx] > energy_np.mean() else 'black'
                ax2.text(j/(model.grid_size[1]-1), i/(model.grid_size[0]-1),
                        f'{energy_np[idx]:.2f}',
                        ha='center', va='center', color=text_color,
                        fontsize=8, fontweight='bold')

        ax2.set_xlabel('X Position')
        ax2.set_ylabel('Y Position')
        ax2.set_title('Discrete Expert Energy Values')

        # 右图：激活的experts
        ax3 = plt.subplot(1, 3, 3)
        activated_mask = expert_mask.reshape(model.grid_size)
        weights_reshaped = expert_weights.reshape(model.grid_size)

        # 创建一个RGB图像：灰色表示未激活，颜色强度表示权重
        activation_map = np.zeros((*model.grid_size, 3))
        for i in range(model.grid_size[0]):
            for j in range(model.grid_size[1]):
                if activated_mask[i, j]:
                    # 橙色，强度由权重决定
                    intensity = weights_reshaped[i, j] / (weights_reshaped.max() + 1e-8)
                    activation_map[i, j] = [1.0, 0.5 * intensity, 0.0]
                else:
                    activation_map[i, j] = [0.8, 0.8, 0.8]  # 灰色

        ax3.imshow(activation_map, origin='lower', extent=[0, 1, 0, 1], aspect='auto')

        # 叠加权重数值
        for i in range(model.grid_size[0]):
            for j in range(model.grid_size[1]):
                if activated_mask[i, j]:
                    weight_val = weights_reshaped[i, j]
                    ax3.text(j/(model.grid_size[1]-1), i/(model.grid_size[0]-1),
                            f'{weight_val:.3f}',
                            ha='center', va='center', color='white',
                            fontsize=9, fontweight='bold',
                            bbox=dict(boxstyle='round', facecolor='black', alpha=0.5))

        ax3.set_xlabel('X Position')
        ax3.set_ylabel('Y Position')
        ax3.set_title(f'Activated Experts (Count: {expert_mask.sum()})')

        plt.suptitle(title or '2D Energy Field Visualization', fontsize=16, fontweight='bold')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved to {save_path}")
        else:
            plt.show()

        plt.close()


def visualize_batch_energy_patterns(
    model: EnergyField1DMoE,
    x_batch: torch.Tensor,
    labels: Optional[List[str]] = None,
    save_path: Optional[str] = None
):
    """
    可视化一个batch中所有样本的能量场模式，用于分析不同任务的能量分布

    Args:
        model: EnergyField1DMoE模型
        x_batch: 输入batch (batch_size, input_dim)
        labels: 每个样本的标签
        save_path: 保存路径
    """
    model.eval()
    batch_size = x_batch.shape[0]

    with torch.no_grad():
        _, debug = model(x_batch, return_debug_info=True)

    # 创建子图
    n_cols = min(4, batch_size)
    n_rows = (batch_size + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 3))

    if batch_size == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    positions = model.expert_positions.numpy()

    for idx in range(batch_size):
        ax = axes[idx]

        energy = debug['energy_fields'][idx].cpu().numpy()
        expert_mask = debug['expert_masks'][idx].cpu().numpy()

        # 插值
        x_dense, y_dense, _ = model.interpolate_energy_field(
            debug['energy_fields'][idx]
        )

        # 绘制
        ax.plot(x_dense, y_dense, 'b-', linewidth=1.5)
        ax.scatter(positions, energy, c='red', s=50, alpha=0.6)

        # 高亮激活的experts
        activated_positions = positions[expert_mask]
        activated_energies = energy[expert_mask]
        ax.scatter(activated_positions, activated_energies, c='orange',
                  s=100, marker='s', edgecolors='black', linewidths=1.5, zorder=5)

        # 标题
        label = labels[idx] if labels and idx < len(labels) else f'Sample {idx}'
        n_activated = expert_mask.sum()
        ax.set_title(f'{label}\n({n_activated} experts)', fontsize=10)
        ax.set_xlabel('Position', fontsize=8)
        ax.set_ylabel('Energy', fontsize=8)
        ax.grid(True, alpha=0.3)

    # 隐藏多余的子图
    for idx in range(batch_size, len(axes)):
        axes[idx].axis('off')

    plt.suptitle('Energy Field Patterns Across Batch', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved to {save_path}")
    else:
        plt.show()

    plt.close()


def analyze_expert_specialization(
    model: EnergyField1DMoE,
    data_loader: torch.utils.data.DataLoader,
    task_labels: List[str],
    max_batches: int = 50
):
    """
    分析expert的专业化程度 - 记录每个expert在不同任务下的激活频率

    Args:
        model: EnergyField1DMoE模型
        data_loader: 数据加载器
        task_labels: 任务标签列表
        max_batches: 最多分析的batch数量

    Returns:
        activation_matrix: (num_tasks, num_experts) 激活频率矩阵
    """
    model.eval()
    num_tasks = len(task_labels)
    num_experts = model.num_experts

    # 记录每个任务下每个expert的激活次数
    activation_counts = np.zeros((num_tasks, num_experts))
    task_counts = np.zeros(num_tasks)

    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(data_loader):
            if batch_idx >= max_batches:
                break

            _, debug = model(x, return_debug_info=True)

            for i in range(x.shape[0]):
                task_id = y[i].item() if isinstance(y, torch.Tensor) else y[i]
                if task_id < num_tasks:
                    expert_mask = debug['expert_masks'][i].cpu().numpy()
                    activation_counts[task_id] += expert_mask
                    task_counts[task_id] += 1

    # 归一化为频率
    activation_freq = activation_counts / (task_counts[:, None] + 1e-8)

    # 可视化
    plt.figure(figsize=(12, 6))
    sns.heatmap(activation_freq, annot=True, fmt='.2f', cmap='YlOrRd',
               xticklabels=[f'E{i}' for i in range(num_experts)],
               yticklabels=task_labels,
               cbar_kws={'label': 'Activation Frequency'})
    plt.xlabel('Expert Index', fontsize=12)
    plt.ylabel('Task Type', fontsize=12)
    plt.title('Expert Specialization Analysis - Activation Frequency by Task',
             fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('expert_specialization.png', dpi=300, bbox_inches='tight')
    print("Saved expert specialization analysis to expert_specialization.png")
    plt.show()

    return activation_freq


if __name__ == "__main__":
    # 测试可视化
    print("Creating visualization examples...")

    # 1D可视化
    model_1d = EnergyField1DMoE(input_dim=64, output_dim=64, num_experts=8)
    x_1d = torch.randn(4, 64)

    print("\nVisualizing 1D energy field...")
    visualize_1d_energy_field(
        model_1d, x_1d, sample_idx=0,
        save_path='energy_field_1d_example.png',
        title='1D Energy Field Example'
    )

    print("\nVisualizing batch patterns...")
    visualize_batch_energy_patterns(
        model_1d, x_1d,
        labels=['Task A', 'Task B', 'Task C', 'Task D'],
        save_path='batch_patterns_example.png'
    )

    # 2D可视化
    model_2d = EnergyField2DMoE(input_dim=64, output_dim=64, grid_size=(4, 4))
    x_2d = torch.randn(2, 64)

    print("\nVisualizing 2D energy field...")
    visualize_2d_energy_field(
        model_2d, x_2d, sample_idx=0,
        save_path='energy_field_2d_example.png',
        title='2D Energy Field Example'
    )

    print("\nVisualization examples created successfully!")
