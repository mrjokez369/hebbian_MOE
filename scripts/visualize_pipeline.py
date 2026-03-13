#!/usr/bin/env python3
"""
EFR-MoE 数学管道可视化验证（硬峰检测版）

随机生成高斯叠加的强度场模拟 Router 输出，
通过完整的数学管道（平滑→硬峰检测→曲率→半径→峰内路由→预算）
验证管道能否正确找到连续曲线的极值点并合理分配Expert。

新5步算法：
  1. 硬峰检测：u[e] > u[e-1] AND u[e] > u[e+1]（环形拓扑）
  2. 按能量降序选Top-K真实峰，不足则全选（valid_mask标记无效位置）
  3. 曲率 → 激活半径
  4. 基于半径比例分配Expert预算（半径大 → 多Expert）
  5. 峰内按能量排序，激活半径内前budget个Expert（softmax权重）

纯 CPU，不需要 GPU。

用法:
    python scripts/visualize_pipeline.py --num_trials 10
    python scripts/visualize_pipeline.py --num_trials 5 --seed 42
"""

import argparse
import os
import numpy as np
from scipy.interpolate import CubicSpline
import matplotlib
matplotlib.use('Agg')  # 无头模式，适配 HPC
import matplotlib.pyplot as plt
from datetime import datetime

# ============================================================
# 默认超参数（与 efr_moe.py 一致）
# ============================================================
NUM_EXPERTS = 16
TOP_K_PEAKS = 3
MAX_ACTIVE_EXPERTS = 8
SMOOTH_SIGMA = 1.0
SMOOTH_KERNEL_SIZE = 5
R_MIN = 0.5
R_MAX = 3.0
CURVATURE_BETA = 1.0
CURVATURE_TAU = 1.0
GATE_TEMPERATURE = 1.0
AGGREGATION_TEMPERATURE = 1.0


# ============================================================
# 信号生成
# ============================================================

def generate_energy_field(num_experts=NUM_EXPERTS, seed=None):
    """
    在环形域 [0, 2π) 上生成随机高斯叠加的强度场，
    模拟 Router MLP 的输出。
    """
    rng = np.random.RandomState(seed)

    num_gaussians = rng.randint(2, 5)  # 2-4 个高斯
    angles = np.linspace(0, 2 * np.pi, num_experts, endpoint=False)

    energy = np.zeros(num_experts)
    gaussian_params = []

    for _ in range(num_gaussians):
        center = rng.uniform(0, 2 * np.pi)
        amplitude = rng.uniform(0.5, 3.0)
        sigma = rng.uniform(0.3, 1.5)

        # 环形距离
        diff = angles - center
        circ_diff = np.abs(diff)
        circ_diff = np.minimum(circ_diff, 2 * np.pi - circ_diff)

        energy += amplitude * np.exp(-circ_diff ** 2 / (2 * sigma ** 2))
        gaussian_params.append((center, amplitude, sigma))

    # 加噪声模拟 MLP 输出的不完美
    energy += rng.normal(0, 0.05, num_experts)

    return energy, angles, gaussian_params


# ============================================================
# 数学管道（纯 NumPy 实现，与 efr_moe.py 完全对应）
# ============================================================

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def gaussian_smooth(u):
    """步骤2: 高斯平滑（环形填充）"""
    K = SMOOTH_KERNEL_SIZE // 2
    k_range = np.arange(-K, K + 1)
    kernel = np.exp(-k_range ** 2 / (2 * SMOOTH_SIGMA ** 2))
    kernel /= kernel.sum()

    u_padded = np.concatenate([u[-K:], u, u[:K]])
    return np.convolve(u_padded, kernel, mode='valid')


def hard_peak_detect(u_smooth, top_k=TOP_K_PEAKS):
    """
    步骤3: 硬峰检测（严格局部极大值，环形拓扑）

    条件：u[e] > u[e-1] AND u[e] > u[e+1]（环形）
    然后按能量降序选前top_k个。
    不足top_k个真实峰时，无效位置用 valid_mask=False 标记。

    Returns:
        peak_indices: (top_k,) - 峰索引（无效位置填0）
        peak_energies: (top_k,) - 峰能量（无效位置填-inf）
        valid_mask: (top_k,) bool
    """
    u_left = np.roll(u_smooth, 1)    # u[e-1]（环形）
    u_right = np.roll(u_smooth, -1)   # u[e+1]（环形）
    is_peak = (u_smooth > u_left) & (u_smooth > u_right)

    # 非峰能量置-inf
    energies_masked = np.where(is_peak, u_smooth, -np.inf)

    # 按能量降序选前top_k个
    top_indices = np.argsort(energies_masked)[::-1][:top_k]
    top_energies = energies_masked[top_indices]

    # valid_mask
    valid_mask = np.isfinite(top_energies)

    # 无效位置索引置0（避免越界）
    peak_indices = np.where(valid_mask, top_indices, 0)
    peak_energies = top_energies  # 无效位置保留-inf

    return peak_indices, peak_energies, valid_mask


def compute_curvature(u_smooth):
    """步骤4a: 离散曲率（环形）"""
    u_left = np.roll(u_smooth, 1)
    u_right = np.roll(u_smooth, -1)
    return -(u_left - 2 * u_smooth + u_right)


def curvature_to_radius(curvature):
    """步骤4b: 曲率 → 激活半径"""
    return R_MIN + (R_MAX - R_MIN) * _sigmoid(CURVATURE_BETA * (CURVATURE_TAU - curvature))


def allocate_budgets_from_radius(peak_radii, valid_mask):
    """
    步骤4.5: 基于激活半径比例分配每个峰的Expert激活预算

    fraction_k = r_k / Σ r_j  （只统计valid峰；无效峰半径已为0）
    budget_k = floor(fraction_k × max_active_experts)，每个valid峰至少1
    余量按小数部分降序分配给valid峰

    Args:
        peak_radii: (top_k,) - 各峰激活半径（无效峰已置0）
        valid_mask: (top_k,) bool
    Returns:
        budgets: (top_k,) int
    """
    num_peaks = len(peak_radii)
    total_r = max(peak_radii.sum(), 1e-8)
    fractions = peak_radii / total_r

    continuous = fractions * MAX_ACTIVE_EXPERTS
    floor_budgets = np.floor(continuous).astype(int)

    # 无效峰预算为0；valid峰至少1
    floor_budgets = np.where(valid_mask, np.maximum(floor_budgets, 1), 0)

    # 分配剩余
    num_valid = int(valid_mask.sum())
    leftover = MAX_ACTIVE_EXPERTS - floor_budgets.sum()

    fractional = continuous - np.floor(continuous)
    fractional = np.where(valid_mask, fractional, -1.0)  # 无效峰不参与竞争
    priority = np.argsort(fractional)[::-1]

    budgets = floor_budgets.copy()
    for i in range(num_peaks):
        if leftover <= 0 or i >= num_valid:
            break
        budgets[priority[i]] += 1
        leftover -= 1

    return budgets


def route_within_peak(u_smooth, peak_idx, radius, budget, valid):
    """
    步骤5: 峰内路由（硬半径边界 + 按能量排序激活前budget个Expert）

    Args:
        u_smooth: (N,) 平滑能量场
        peak_idx: int 峰索引
        radius:   float 激活半径
        budget:   int Expert激活预算
        valid:    bool 是否是真实峰
    Returns:
        weights: (N,) 归一化权重（无效峰全为0）
    """
    N = len(u_smooth)

    if not valid or budget == 0:
        return np.zeros(N)

    positions = np.arange(N, dtype=float)
    peak_pos = float(peak_idx)

    # 环形距离
    linear_dist = np.abs(positions - peak_pos)
    circular_dist = np.minimum(linear_dist, N - linear_dist)

    # 激活半径内的Expert（严格小于）
    in_radius = circular_dist < radius

    # 半径外能量置-inf
    masked_energy = np.where(in_radius, u_smooth, -np.inf)

    # 按能量降序排序，激活前budget个（且在半径内）
    sorted_indices = np.argsort(masked_energy)[::-1]
    activated = np.zeros(N, dtype=bool)
    count = 0
    for idx in sorted_indices:
        if count >= budget:
            break
        if np.isfinite(masked_energy[idx]):
            activated[idx] = True
            count += 1

    if not activated.any():
        return np.zeros(N)

    # Softmax权重（基于能量，只对激活Expert）
    acts_energy = u_smooth[activated] / GATE_TEMPERATURE
    acts_energy = acts_energy - acts_energy.max()  # 数值稳定
    acts_w = np.exp(acts_energy)
    acts_w /= acts_w.sum() + 1e-8

    weights = np.zeros(N)
    weights[activated] = acts_w
    return weights


def run_pipeline(energy):
    """运行完整 EFR-MoE 数学管道（新5步算法）"""
    # 步骤2: 平滑
    u_smooth = gaussian_smooth(energy)

    # 步骤3: 硬峰检测
    peak_indices, peak_energies, valid_mask = hard_peak_detect(u_smooth)

    # 步骤4: 曲率 → 激活半径
    curvature = compute_curvature(u_smooth)
    radius = curvature_to_radius(curvature)

    # 各峰的激活半径（无效峰置0）
    peak_radii = np.where(valid_mask, radius[peak_indices], 0.0)

    # 步骤4.5: 基于半径分配预算
    budgets = allocate_budgets_from_radius(peak_radii, valid_mask)

    # 步骤5: 峰内路由
    peak_weights = []
    for k in range(len(peak_indices)):
        w = route_within_peak(
            u_smooth,
            peak_indices[k],
            peak_radii[k],
            budgets[k],
            bool(valid_mask[k])
        )
        peak_weights.append(w)

    # 步骤8: 聚合权重（无效峰=-inf → 权重=0）
    if np.any(np.isfinite(peak_energies)):
        finite_max = np.max(peak_energies[np.isfinite(peak_energies)])
        agg_w = np.where(
            np.isfinite(peak_energies),
            np.exp((peak_energies - finite_max) / AGGREGATION_TEMPERATURE),
            0.0
        )
        agg_w /= agg_w.sum() + 1e-8
    else:
        agg_w = np.zeros(len(peak_energies))

    # 合并为最终权重
    merged = np.zeros(len(energy))
    for k in range(len(peak_indices)):
        merged += agg_w[k] * peak_weights[k]

    return {
        'u_smooth': u_smooth,
        'peak_indices': peak_indices,
        'peak_energies': peak_energies,
        'valid_mask': valid_mask,
        'curvature': curvature,
        'radius': radius,
        'peak_radii': peak_radii,
        'peak_weights': peak_weights,
        'budgets': budgets,
        'agg_weights': agg_w,
        'merged_weights': merged,
    }


# ============================================================
# 周期样条拟合 + 寻找解析极值
# ============================================================

def fit_periodic_spline(angles, values, n_fine=1000):
    """
    对环上 16 个离散点拟合周期三次样条，
    返回精细采样点和解析极值位置。
    """
    # 闭合：首尾相连
    angles_closed = np.append(angles, 2 * np.pi)
    values_closed = np.append(values, values[0])

    spline = CubicSpline(angles_closed, values_closed, bc_type='periodic')
    angles_fine = np.linspace(0, 2 * np.pi, n_fine, endpoint=False)
    values_fine = spline(angles_fine)

    # 一阶导数过零点（正→负 = 极大值）
    deriv = spline(angles_fine, 1)
    maxima_angles = []
    maxima_values = []
    for i in range(len(deriv) - 1):
        if deriv[i] > 0 and deriv[i + 1] <= 0:
            # 线性插值找更精确的零点
            t = deriv[i] / (deriv[i] - deriv[i + 1] + 1e-12)
            angle_zero = angles_fine[i] + t * (angles_fine[i + 1] - angles_fine[i])
            maxima_angles.append(angle_zero)
            maxima_values.append(float(spline(angle_zero)))

    return angles_fine, values_fine, spline, maxima_angles, maxima_values


# ============================================================
# 可视化
# ============================================================

def plot_trial(energy, angles, gaussian_params, result, trial_idx, save_dir):
    """绘制单次试验的完整可视化（新5步算法）"""
    N = len(energy)
    u_smooth = result['u_smooth']
    peak_indices = result['peak_indices']
    peak_energies = result['peak_energies']
    valid_mask = result['valid_mask']
    budgets = result['budgets']
    merged = result['merged_weights']
    curvature = result['curvature']
    radius = result['radius']
    peak_radii = result['peak_radii']

    # 周期样条拟合
    a_fine, v_fine, spline, maxima_a, maxima_v = fit_periodic_spline(angles, u_smooth)

    activated_mask = merged > 0.01
    num_activated = int(activated_mask.sum())
    num_valid_peaks = int(valid_mask.sum())

    fig, axes = plt.subplots(4, 1, figsize=(16, 18), gridspec_kw={'height_ratios': [4, 1.8, 1.8, 3]})
    fig.suptitle(
        f'EFR-MoE Pipeline Visualization (Hard Peak Detection) — Trial {trial_idx}\n'
        f'Valid peaks: {num_valid_peaks}/{TOP_K_PEAKS}  |  Activated experts: {num_activated}/{N}',
        fontsize=14, fontweight='bold'
    )

    # ----------------------------------------------------------
    # 上图：能量场 + 平滑 + 样条曲线 + 硬峰检测
    # ----------------------------------------------------------
    ax1 = axes[0]

    # 原始能量（柱状）
    ax1.bar(angles, energy, width=0.22, alpha=0.35, color='steelblue', label='Raw energy (Router output)', zorder=2)

    # 平滑后（离散点 + 连线）
    ax1.plot(angles, u_smooth, 'o-', color='darkorange', linewidth=2, markersize=7,
             label='Smoothed energy (discrete)', zorder=3)

    # 周期样条拟合曲线（连续）
    ax1.plot(a_fine, v_fine, '-', color='seagreen', linewidth=2, alpha=0.85,
             label='Periodic cubic spline (continuous fit)', zorder=4)

    # 样条解析极值（绿色星号）
    for i, (ma, mv) in enumerate(zip(maxima_a, maxima_v)):
        label = 'Spline analytical maxima' if i == 0 else None
        ax1.plot(ma, mv, '*', color='seagreen', markersize=18, zorder=5, label=label,
                 markeredgecolor='black', markeredgewidth=0.5)

    # 每个峰使用不同颜色，并显示激活半径范围
    PEAK_COLORS = ['crimson', 'royalblue', 'darkorange']
    angle_step = 2 * np.pi / N

    valid_plotted = 0
    for k in range(len(peak_indices)):
        if not valid_mask[k]:
            continue
        pk = peak_indices[k]
        color = PEAK_COLORS[k % len(PEAK_COLORS)]
        peak_angle = angles[pk]
        r_experts = peak_radii[k]        # 半径（expert索引单位）
        span = r_experts * angle_step    # 换算为弧度

        # 激活半径阴影区域（处理环形越界）
        left = peak_angle - span
        right = peak_angle + span
        ax1.axvspan(max(left, 0), min(right, 2 * np.pi),
                    alpha=0.12, color=color, zorder=0)
        if left < 0:                              # 左侧越过 0，补充右侧
            ax1.axvspan(2 * np.pi + left, 2 * np.pi, alpha=0.12, color=color, zorder=0)
        if right > 2 * np.pi:                    # 右侧越过 2π，补充左侧
            ax1.axvspan(0, right - 2 * np.pi, alpha=0.12, color=color, zorder=0)

        # 激活半径内的 expert：空心圆标记（排除峰本身）
        for e in range(N):
            lin = abs(e - pk)
            circ_d = min(lin, N - lin)
            if 0 < circ_d < r_experts:   # 在半径内且不是峰本身
                ax1.plot(angles[e], u_smooth[e], 'o', color=color,
                         markersize=13, alpha=0.45, zorder=4,
                         markerfacecolor='none', markeredgewidth=2.5)

        # 峰标记（彩色倒三角）
        label = f'Peak {valid_plotted + 1}: E{pk}  r={r_experts:.2f}  budget={budgets[k]}'
        ax1.plot(angles[pk], u_smooth[pk], 'v', color=color, markersize=16,
                 markeredgecolor='black', markeredgewidth=0.8, zorder=6, label=label)

        # r 值标注（峰标记正下方）
        ax1.annotate(
            f'r = {r_experts:.2f}',
            xy=(peak_angle, u_smooth[pk]),
            xytext=(0, -28), textcoords='offset points',
            ha='center', fontsize=9, color=color, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.88,
                      ec=color, linewidth=1.3)
        )

        # 峰位置虚线（使用峰颜色）
        ax1.axvline(x=peak_angle, color=color, linestyle='--', alpha=0.35, zorder=1)
        valid_plotted += 1

    # 底部标注：硬检测说明 + 高斯参数
    gauss_str = '  '.join([f'G{i + 1}(θ={c:.1f}, A={a:.1f}, σ={s:.1f})'
                           for i, (c, a, s) in enumerate(gaussian_params)])
    ax1.text(0.01, 0.02,
             f'Hard detection: u[e] > u[e-1] AND u[e] > u[e+1] (circular)  |  Gaussians: {gauss_str}',
             transform=ax1.transAxes, fontsize=7, color='gray', verticalalignment='bottom')

    ax1.set_ylabel('Energy value', fontsize=11)
    ax1.set_title('Step 3: Hard Peak Detection (strict local max)  vs  Spline Analytical Maxima', fontsize=12)
    ax1.legend(loc='upper right', fontsize=8, ncol=2)
    ax1.set_xticks(angles)
    ax1.set_xticklabels([f'E{i}' for i in range(N)], fontsize=9)
    ax1.grid(axis='y', alpha=0.3)

    # ----------------------------------------------------------
    # 中图A：曲率
    # ----------------------------------------------------------
    ax2 = axes[1]
    ax2.bar(angles, curvature, width=0.22, alpha=0.6, color='mediumpurple', label='Curvature c_e')
    ax2.axhline(y=0, color='black', linewidth=0.8, linestyle='-')

    for k in range(len(peak_indices)):
        if not valid_mask[k]:
            continue
        pk = peak_indices[k]
        color = PEAK_COLORS[k % len(PEAK_COLORS)]
        ax2.axvline(x=angles[pk], color=color, linestyle='--', alpha=0.45)
        ax2.annotate(f'c={curvature[pk]:.2f}',
                     xy=(angles[pk], curvature[pk]),
                     xytext=(4, 4), textcoords='offset points', fontsize=8, color=color,
                     bbox=dict(boxstyle='round,pad=0.2', fc='lightyellow', alpha=0.85))

    ax2.set_ylabel('Curvature c_e', fontsize=10, color='mediumpurple')
    ax2.set_title('Step 4a: Curvature  (positive = convex peak, negative = concave valley)', fontsize=11)
    ax2.legend(loc='upper right', fontsize=8)
    ax2.set_xticks(angles)
    ax2.set_xticklabels([f'E{i}' for i in range(N)], fontsize=9)
    ax2.grid(axis='y', alpha=0.3)

    # ----------------------------------------------------------
    # 中图B：激活半径（始终 > 0）+ 预算分配
    # ----------------------------------------------------------
    ax3 = axes[2]
    ax3.plot(angles, radius, 's-', color='sienna', linewidth=2, markersize=7, label='Activation radius r_e')
    ax3.fill_between(angles, radius, alpha=0.15, color='sienna')
    ax3.axhline(y=0, color='black', linewidth=0.8, linestyle='-')

    valid_budget_str = []
    for k in range(len(peak_indices)):
        if not valid_mask[k]:
            continue
        pk = peak_indices[k]
        color = PEAK_COLORS[k % len(PEAK_COLORS)]
        ax3.axvline(x=angles[pk], color=color, linestyle='--', alpha=0.45)
        ax3.annotate(f'r={peak_radii[k]:.2f}\nbudget={budgets[k]}',
                     xy=(angles[pk], peak_radii[k]),
                     xytext=(4, 4), textcoords='offset points', fontsize=8, color=color,
                     bbox=dict(boxstyle='round,pad=0.2', fc='lightyellow', alpha=0.85))
        valid_budget_str.append(f'E{pk}:b={budgets[k]}')

    budget_title = ', '.join(valid_budget_str) if valid_budget_str else 'no valid peaks'
    ax3.set_ylabel('Radius r_e  (always > 0)', fontsize=10, color='sienna')
    ax3.set_title(
        f'Step 4b: Activation Radius [{R_MIN}, {R_MAX}]  →  Step 4.5: Budget = [{budget_title}]  '
        f'(radius-proportional, max={MAX_ACTIVE_EXPERTS})',
        fontsize=10
    )
    ax3.legend(loc='upper right', fontsize=8)
    ax3.set_xticks(angles)
    ax3.set_xticklabels([f'E{i}' for i in range(N)], fontsize=9)
    ax3.set_ylim(bottom=0)  # 强制 y 轴从 0 开始
    ax3.grid(axis='y', alpha=0.3)

    # ----------------------------------------------------------
    # 下图：最终合并权重 + 激活Expert
    # ----------------------------------------------------------
    ax4 = axes[3]

    colors = ['crimson' if activated_mask[i] else 'lightgray' for i in range(N)]
    edge_colors = ['darkred' if activated_mask[i] else 'gray' for i in range(N)]
    ax4.bar(angles, merged, width=0.28, color=colors, edgecolor=edge_colors, linewidth=0.8, zorder=2)

    # 红色圆点标记激活的Expert
    for i in range(N):
        if activated_mask[i]:
            ax4.plot(angles[i], merged[i] + 0.008, 'o', color='red', markersize=10, zorder=3)
            ax4.annotate(f'E{i}\n{merged[i]:.3f}',
                         xy=(angles[i], merged[i]), xytext=(0, 18),
                         textcoords='offset points', ha='center',
                         fontsize=8, color='darkred', fontweight='bold')

    # 峰位置虚线（只画valid峰）
    for k in range(len(peak_indices)):
        if valid_mask[k]:
            ax4.axvline(x=angles[peak_indices[k]], color='blue', linestyle=':', alpha=0.4, zorder=1)

    # 汇总信息
    agg_str = ', '.join(f'{w:.2f}' for w in result['agg_weights'])
    info_text = (f'Step 5: hard radius boundary + energy-sort activation  |  '
                 f'Activated: {num_activated}/{N}  |  Agg weights: [{agg_str}]')
    ax4.set_xlabel('Expert position (radians)', fontsize=11)
    ax4.set_ylabel('Merged weight', fontsize=11)
    ax4.set_title(f'Steps 5-8: Final Expert Activation — {info_text}', fontsize=10)
    ax4.set_xticks(angles)
    ax4.set_xticklabels([f'E{i}' for i in range(N)], fontsize=9)
    ax4.grid(axis='y', alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    # 保存
    date_str = datetime.now().strftime('%Y%m%d')
    filename = f'{date_str}_trial_{trial_idx:03d}.png'
    filepath = os.path.join(save_dir, filename)
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()

    return filepath, maxima_a


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='EFR-MoE Math Pipeline Visualization (Hard Peak Detection)')
    parser.add_argument('--num_trials', type=int, default=10,
                        help='Number of repeated trials (default: 10)')
    parser.add_argument('--save_dir', type=str, default='./visualization_results',
                        help='Directory to save figures')
    parser.add_argument('--seed', type=int, default=None,
                        help='Base random seed (None for fully random)')
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    print(f'EFR-MoE Pipeline Visualization (Hard Peak Detection)')
    print(f'  Experts: {NUM_EXPERTS}, Top-K peaks: {TOP_K_PEAKS}, Max active: {MAX_ACTIVE_EXPERTS}')
    print(f'  r_min={R_MIN}, r_max={R_MAX}, sigma={SMOOTH_SIGMA}')
    print(f'  Peak detection: HARD (strict local max, circular topology)')
    print(f'  Budget allocation: radius-proportional')
    print(f'  Trials: {args.num_trials}, Save dir: {args.save_dir}')
    print('=' * 70)

    for trial in range(1, args.num_trials + 1):
        seed = (args.seed + trial) if args.seed is not None else None
        energy, angles, gauss_params = generate_energy_field(seed=seed)
        result = run_pipeline(energy)
        filepath, spline_maxima = plot_trial(energy, angles, gauss_params, result, trial, args.save_dir)

        # 对比：检测到的valid峰 vs 样条解析极值
        valid_peak_angles = angles[result['peak_indices'][result['valid_mask']]]
        spline_maxima_sorted = sorted(spline_maxima)

        match_errors = []
        for da in valid_peak_angles:
            if spline_maxima_sorted:
                dists = [min(abs(da - sa), 2 * np.pi - abs(da - sa)) for sa in spline_maxima_sorted]
                match_errors.append(min(dists))

        avg_match_deg = np.degrees(np.mean(match_errors)) if match_errors else float('nan')

        # 构建峰信息字符串（只显示valid峰）
        peak_parts = []
        for k in range(len(result['peak_indices'])):
            if result['valid_mask'][k]:
                pk = result['peak_indices'][k]
                peak_parts.append(f'E{pk}(b={result["budgets"][k]},r={result["peak_radii"][k]:.1f})')
        pk_str = ', '.join(peak_parts) if peak_parts else 'NONE'

        activated = int((result['merged_weights'] > 0.01).sum())
        num_valid = int(result['valid_mask'].sum())

        print(f'Trial {trial:3d}: valid_peaks={num_valid}  [{pk_str}]  '
              f'activated={activated}/{NUM_EXPERTS}  '
              f'peak↔spline_err={avg_match_deg:.1f}°  → {os.path.basename(filepath)}')

    print(f'\nAll {args.num_trials} figures saved to {args.save_dir}/')


if __name__ == '__main__':
    main()
