"""
Energy-Field Routed Mixture-of-Experts (EFR-MoE)

基于能量场的MoE机制，用于蒸馏替换现有模型的dense FFN或MoE层。

核心特性：
1. Expert固定在环形拓扑的均匀位置（circular topology）
2. Router输出能量场，通过硬峰检测动态确定激活模式
3. 严格局部极大值判断（u[e] > u[e-1] AND u[e] > u[e+1]）
4. 基于曲率的自适应激活半径（不确定性感知）
5. 基于半径的Expert预算分配（半径大 → 多Expert）
6. 峰内按能量排序激活最多budget个Expert
7. Softmax加权求和融合峰输出（主流MoE范式）
8. 可通过蒸馏直接替换teacher层
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Dict
import math


class Expert(nn.Module):
    """单个Expert网络（FFN）"""
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, d_model) or (seq_len, batch_size, d_model)
        """
        return self.w2(self.dropout(self.activation(self.w1(x))))


class EnergyFieldRouter(nn.Module):
    """
    能量场Router

    输出每个expert位置的能量值，构成能量场的离散采样
    """
    def __init__(
        self,
        d_model: int,
        num_experts: int,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.0
    ):
        super().__init__()
        self.num_experts = num_experts

        # hidden_dim=0 → 纯线性 router（无隐藏层，参数量最小）
        # hidden_dim=None → 默认 d_model（原始 MLP router）
        if hidden_dim == 0:
            self.router = nn.Linear(d_model, num_experts, bias=False)
        else:
            hidden_dim = hidden_dim or d_model
            self.router = nn.Sequential(
                nn.Linear(d_model, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_experts)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (..., d_model)
        Returns:
            u: (..., num_experts) - 能量值（未归一化）
        """
        return self.router(x)


class GaussianSmoother(nn.Module):
    """
    高斯平滑：将离散能量值平滑为连续场的近似

    公式: ũ_e = Σ_k w_k * u_{e+k}
    其中 w_k ∝ exp(-k²/2σ²)
    """
    def __init__(self, sigma: float = 1.0, kernel_size: int = 5):
        super().__init__()
        self.sigma = sigma
        self.kernel_size = kernel_size

        # 预计算高斯核
        K = kernel_size // 2
        k_range = torch.arange(-K, K + 1, dtype=torch.float32)
        kernel = torch.exp(-k_range**2 / (2 * sigma**2))
        kernel = kernel / kernel.sum()  # 归一化

        # 注册为buffer（不可训练）
        self.register_buffer('kernel', kernel.view(1, 1, -1))

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """
        Args:
            u: (..., num_experts) - 离散能量值
        Returns:
            u_smooth: (..., num_experts) - 平滑后的能量值
        """
        original_shape = u.shape

        # Reshape to (batch, 1, num_experts) for conv1d
        u_flat = u.view(-1, 1, u.size(-1))

        # 环形填充：expert排列成闭环，首尾相连
        pad = self.kernel_size // 2
        u_padded = F.pad(u_flat, (pad, pad), mode='circular')
        u_smooth = F.conv1d(u_padded, self.kernel)

        # Reshape back
        u_smooth = u_smooth.view(original_shape)

        return u_smooth


class HardPeakDetector(nn.Module):
    """
    硬峰检测器：严格局部极大值检测（环形拓扑）

    条件：u[e] > u[e-1] AND u[e] > u[e+1]
    然后按能量值降序排列，选择前top_k_peaks个。
    若真实峰数量 < top_k_peaks，则全选，不足位置用 valid_mask=False 标记。
    """
    def __init__(self, top_k_peaks: int = 3):
        super().__init__()
        self.top_k_peaks = top_k_peaks

    def forward(
        self,
        u_smooth: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            u_smooth: (..., num_experts) - 平滑后的能量值
        Returns:
            peak_indices: (..., top_k_peaks) - 选中的峰索引（无效位置填0）
            peak_energies: (..., top_k_peaks) - 峰能量值（无效位置填-inf）
            valid_mask: (..., top_k_peaks) - bool，True表示是真实峰
        """
        # 环形左右邻居
        u_left = torch.roll(u_smooth, 1, dims=-1)   # u[e-1]（环形）
        u_right = torch.roll(u_smooth, -1, dims=-1)  # u[e+1]（环形）

        # 严格局部极大值：必须严格大于两侧
        is_peak = (u_smooth > u_left) & (u_smooth > u_right)  # (..., num_experts)

        # 遮住非峰位置（-inf），只暴露峰的真实能量
        peak_energies_all = u_smooth.masked_fill(~is_peak, float('-inf'))

        # 按能量降序选前top_k_peaks个
        k = min(self.top_k_peaks, u_smooth.size(-1))
        top_values, top_indices = torch.topk(peak_energies_all, k, dim=-1)

        # valid_mask：该位置是真实峰（能量不是-inf）
        valid_mask = top_values.isfinite()  # (..., top_k_peaks)

        # 无效位置索引设为0（避免后续gather越界）
        peak_indices = top_indices.masked_fill(~valid_mask, 0)
        peak_energies = top_values  # 无效位置保留-inf（聚合时softmax自动置0）

        return peak_indices, peak_energies, valid_mask


class CurvatureEstimator(nn.Module):
    """
    曲率估计器：计算峰的曲率并映射到激活半径

    曲率估计（离散二阶差分）:
    c_e = -(ũ_{e-1} - 2ũ_e + ũ_{e+1})

    曲率 → 激活半径映射:
    r_m = r_min + (r_max - r_min) · σ(β(τ - c_m))
    """
    def __init__(
        self,
        r_min: float = 0.5,   # 最小激活半径
        r_max: float = 3.0,   # 最大激活半径
        beta: float = 1.0,    # 映射锐度
        tau: float = 1.0      # 曲率阈值
    ):
        super().__init__()
        self.r_min = r_min
        self.r_max = r_max
        self.beta = beta
        self.tau = tau

    def compute_curvature(self, u_smooth: torch.Tensor) -> torch.Tensor:
        """
        计算离散曲率（环形拓扑）

        Args:
            u_smooth: (..., num_experts)
        Returns:
            curvature: (..., num_experts)
        """
        # 环形邻居
        u_left = torch.roll(u_smooth, 1, dims=-1)
        u_right = torch.roll(u_smooth, -1, dims=-1)

        # 二阶差分: c_e = -(u_{e-1} - 2u_e + u_{e+1})
        curvature = -(u_left - 2 * u_smooth + u_right)

        return curvature

    def curvature_to_radius(self, curvature: torch.Tensor) -> torch.Tensor:
        """
        曲率 → 激活半径

        r = r_min + (r_max - r_min) · σ(β(τ - c))

        高曲率（尖峰）-> 小半径
        低曲率（平峰）-> 大半径
        """
        radius = self.r_min + (self.r_max - self.r_min) * torch.sigmoid(
            self.beta * (self.tau - curvature)
        )
        return radius

    def forward(self, u_smooth: torch.Tensor) -> torch.Tensor:
        """
        Args:
            u_smooth: (..., num_experts)
        Returns:
            radius: (..., num_experts) - 每个位置的激活半径
        """
        curvature = self.compute_curvature(u_smooth)
        radius = self.curvature_to_radius(curvature)
        return radius


class EFRMoE(nn.Module):
    """
    Energy-Field Routed MoE（完整模块）

    可作为dense FFN或传统MoE层的直接替换。
    路由流程：
      Router → LayerNorm（稳定训练）→ 高斯平滑 → 硬峰检测 →
      曲率→半径 → 半径比例预算分配 → 峰内按能量激活Expert →
      Softmax加权求和融合峰输出

    LayerNorm的作用：
      对Router输出在expert维度上做归一化（均值0，方差1），
      防止能量场数值量级随训练漂移，保证曲率→半径映射的sigmoid处于
      有效工作区间，同时稳定峰内softmax计算。
    """
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_experts: int = 16,
        expert_d_ff: Optional[int] = None,
        max_active_experts: int = 8,
        # Router参数
        router_hidden_dim: Optional[int] = None,
        # 平滑参数
        smooth_sigma: float = 1.0,
        smooth_kernel_size: int = 5,
        # 峰检测参数
        top_k_peaks: int = 3,
        # 曲率参数
        r_min: float = 0.5,
        r_max: float = 3.0,
        curvature_beta: float = 1.0,
        curvature_tau: float = 1.0,
        # 峰路由参数
        gate_temperature: float = 1.0,
        # 峰聚合参数
        aggregation_temperature: float = 1.0,
        # 通用参数
        dropout: float = 0.0,
        # 共享Expert参数（DeepSeekMoE风格，始终激活）
        num_shared_experts: int = 0,
        # 稀疏计算参数
        sparse_computation: bool = False,
        sparse_threshold: float = 0.01
    ):
        super().__init__()

        self.d_model = d_model
        self.d_ff = d_ff
        self.expert_d_ff = expert_d_ff if expert_d_ff is not None else d_ff // 8
        self.num_experts = num_experts
        self.num_shared_experts = num_shared_experts
        self.top_k_peaks = top_k_peaks
        self.max_active_experts = max_active_experts
        self.gate_temperature = gate_temperature
        self.aggregation_temperature = aggregation_temperature
        self.sparse_computation = sparse_computation
        self.sparse_threshold = sparse_threshold

        # Expert位置（固定，均匀分布在 [0, num_experts-1]）
        positions = torch.arange(num_experts, dtype=torch.float32)
        self.register_buffer('expert_positions', positions)

        # 1. 路由Expert网络（每个expert使用expert_d_ff而非完整d_ff）
        self.experts = nn.ModuleList([
            Expert(d_model, self.expert_d_ff, dropout) for _ in range(num_experts)
        ])

        # 1.5. 共享Expert（始终激活，处理通用特征；DeepSeekMoE风格）
        self.shared_experts = nn.ModuleList([
            Expert(d_model, self.expert_d_ff, dropout) for _ in range(num_shared_experts)
        ])

        # 2. 能量场Router
        self.router = EnergyFieldRouter(
            d_model, num_experts, router_hidden_dim, dropout
        )

        # 2.3. 环形输出层权重（Ring Graph Convolution）
        # EFR-MoE 特有：Expert 呈环形分布，相邻 Expert 空间上相连。
        # ring_weights[i] 是边 (N_i ↔ N_{i+1 mod E}) 的可学习标量权重。
        # 每个神经元聚合左右邻居的信息：
        #   u_out[i] = u[i] + w[i]*u[i+1] + w[i-1]*u[i-1]   (环形下标)
        # 初始化为0：训练初期与无此结构完全等价，不破坏已有 checkpoint 的行为。
        self.ring_weights = nn.Parameter(torch.zeros(num_experts))

        # 2.5. Router输出归一化（在expert维度上LayerNorm，均值0方差1）
        # 作用：防止能量场数值随训练膨胀，保证曲率/sigmoid/softmax处于有效工作区间
        self.router_norm = nn.LayerNorm(num_experts)

        # 3. 高斯平滑器
        self.smoother = GaussianSmoother(smooth_sigma, smooth_kernel_size)

        # 4. 硬峰检测器
        self.peak_detector = HardPeakDetector(top_k_peaks)

        # 5. 曲率估计器
        self.curvature_estimator = CurvatureEstimator(r_min, r_max, curvature_beta, curvature_tau)

    def _allocate_budgets_from_radius(
        self,
        peak_radii: torch.Tensor,
        valid_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        基于激活半径分配每个峰的Expert激活预算

        fraction_k = r_k / Σ r_j （仅对valid峰求和）
        budget_k = floor(fraction_k × max_active_experts)，每个valid峰至少1
        余量按小数部分降序分配给valid峰

        Args:
            peak_radii: (batch, num_peaks) - 各峰激活半径（无效峰已置0）
            valid_mask: (batch, num_peaks) - bool，True表示是真实峰
        Returns:
            budgets: (batch, num_peaks) - long tensor，每个峰的Expert预算
        """
        batch_size, num_peaks = peak_radii.shape
        device = peak_radii.device

        # 无效峰半径已为0，总半径只统计valid峰
        total_radius = peak_radii.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        fractions = peak_radii / total_radius  # (batch, num_peaks)

        # 连续预算
        continuous = fractions * self.max_active_experts  # (batch, num_peaks)

        # 向下取整
        floor_budgets = continuous.floor().long()

        # 无效峰预算强制为0；valid峰至少为1
        floor_budgets = torch.where(valid_mask, floor_budgets.clamp(min=1), torch.zeros_like(floor_budgets))

        # 分配剩余（避免总预算超出 max_active_experts 同时补足取整丢失的量）
        num_valid = valid_mask.long().sum(dim=-1)  # (batch,)
        leftover = self.max_active_experts - floor_budgets.sum(dim=-1)  # (batch,)
        leftover = leftover.clamp(min=0)

        # 按小数部分降序分配给valid峰
        fractional = continuous - continuous.floor()
        fractional = fractional.masked_fill(~valid_mask, -1.0)  # 无效峰不参与竞争
        _, priority = fractional.sort(dim=-1, descending=True)

        budgets = floor_budgets.clone()
        batch_idx = torch.arange(batch_size, device=device)
        for i in range(num_peaks):
            if not (leftover > 0).any():
                break
            active = (leftover > 0) & (i < num_valid)
            if not active.any():
                break
            peak_pos = priority[:, i]
            budgets[batch_idx[active], peak_pos[active]] += 1
            leftover[active] -= 1

        return budgets  # (batch, num_peaks) long

    def _route_within_peak(
        self,
        u_smooth: torch.Tensor,
        peak_idx: torch.Tensor,
        radius: torch.Tensor,
        budget: torch.Tensor,
        valid: torch.Tensor
    ) -> torch.Tensor:
        """
        峰内路由：在激活半径内按能量排序，激活前budget个Expert

        Args:
            u_smooth: (batch, num_experts) - 平滑能量场
            peak_idx: (batch,) - 峰索引（long）
            radius:   (batch,) - 激活半径（float）
            budget:   (batch,) - Expert激活预算（long）
            valid:    (batch,) - bool，是否是真实峰
        Returns:
            weights: (batch, num_experts) - 归一化权重（无效峰全为0）
        """
        batch_size = u_smooth.shape[0]
        num_experts = self.num_experts
        device = u_smooth.device

        # 峰位置（索引即位置）
        peak_pos = self.expert_positions[peak_idx]  # (batch,)

        # 环形距离：min(|e - peak|, N - |e - peak|)
        linear_dist = torch.abs(
            self.expert_positions.unsqueeze(0) - peak_pos.unsqueeze(-1)
        )  # (batch, num_experts)
        circular_dist = torch.min(linear_dist, num_experts - linear_dist)  # (batch, num_experts)

        # 激活半径内的Expert（严格小于）
        in_radius = circular_dist < radius.unsqueeze(-1)  # (batch, num_experts)

        # 半径外能量置-inf，只考虑半径内
        masked_energy = u_smooth.masked_fill(~in_radius, float('-inf'))  # (batch, num_experts)

        # 按能量降序排序
        sorted_energy, sorted_indices = masked_energy.sort(dim=-1, descending=True)

        # 保留前budget个（每样本budget不同）
        positions = torch.arange(num_experts, device=device).unsqueeze(0)  # (1, num_experts)
        keep_mask = positions < budget.unsqueeze(-1)  # (batch, num_experts)

        # 只激活：排序前budget位 且 能量有限（在半径内）
        activated_sorted = keep_mask & sorted_energy.isfinite()  # (batch, num_experts)

        # 还原到原始Expert顺序
        activated = torch.zeros(batch_size, num_experts, dtype=torch.bool, device=device)
        activated.scatter_(1, sorted_indices, activated_sorted)

        # 对激活Expert用softmax计算权重（基于能量）
        weights_raw = u_smooth.masked_fill(~activated, float('-inf'))  # (batch, num_experts)
        weights = F.softmax(weights_raw / self.gate_temperature, dim=-1)
        weights = torch.nan_to_num(weights, nan=0.0)  # 处理全-inf行

        # 无效峰权重全为0
        weights = weights * valid.float().unsqueeze(-1)  # (batch, num_experts)

        return weights

    def forward(
        self,
        x: torch.Tensor,
        return_debug_info: bool = False
    ) -> Tuple[torch.Tensor, Optional[Dict]]:
        """
        Args:
            x: (batch_size, d_model) or (batch_size, seq_len, d_model)
        Returns:
            output: same shape as x
            debug_info: 调试信息（可选）
        """
        original_shape = x.shape

        # 处理不同输入形状
        if x.dim() == 3:
            # (batch, seq_len, d_model) -> (batch * seq_len, d_model)
            batch_size, seq_len, d_model = x.shape
            x_flat = x.reshape(-1, d_model)
        else:
            # (batch, d_model)
            x_flat = x
            batch_size = x.size(0)
            seq_len = None

        B = x_flat.size(0)

        # === 步骤1: Router输出能量场 ===
        u = self.router(x_flat)      # (B, E)，原始输出

        # === 步骤1.5: 环形图消息传递（Ring Graph Convolution）===
        # 让相邻 Expert 对应的神经元互相感知，编码环形空间结构。
        # u_out[i] = u[i] + w[i]*u[(i+1)%E] + w[(i-1)%E]*u[(i-1)%E]
        u_right = torch.roll(u, -1, dims=-1)                        # u[(i+1)%E]
        u_left  = torch.roll(u,  1, dims=-1)                        # u[(i-1)%E]
        w_left  = torch.roll(self.ring_weights, 1, dims=-1)         # w[(i-1)%E]
        u = u + self.ring_weights * u_right + w_left * u_left

        u = self.router_norm(u)      # (B, E)，归一化：每个token跨expert维度均值0方差1

        # === 步骤2: 能量场平滑 ===
        u_smooth = self.smoother(u)  # (B, E)

        # === 步骤3: 硬峰检测（严格局部极大值，环形拓扑）===
        peak_indices, peak_energies, valid_mask = self.peak_detector(u_smooth)
        # peak_indices:  (B, top_k_peaks) long
        # peak_energies: (B, top_k_peaks) float, 无效位置=-inf
        # valid_mask:    (B, top_k_peaks) bool

        # === 步骤4: 曲率 → 激活半径 ===
        curvature = self.curvature_estimator.compute_curvature(u_smooth)  # (B, E)
        all_radius = self.curvature_estimator.curvature_to_radius(curvature)  # (B, E)

        # 各峰的激活半径（无效峰置0）
        peak_radii = torch.gather(all_radius, 1, peak_indices)  # (B, top_k_peaks)
        peak_radii = peak_radii * valid_mask.float()

        # === 步骤4.5: 基于半径比例分配Expert预算 ===
        budgets = self._allocate_budgets_from_radius(peak_radii, valid_mask)
        # budgets: (B, top_k_peaks) long

        # === 步骤5: 峰内路由（硬半径边界 + 按能量排序激活）===
        num_peaks = peak_indices.size(1)
        peak_weights_list = []
        for k in range(num_peaks):
            w_k = self._route_within_peak(
                u_smooth,
                peak_indices[:, k],   # (B,) long
                peak_radii[:, k],     # (B,) float
                budgets[:, k],        # (B,) long
                valid_mask[:, k]      # (B,) bool
            )  # (B, num_experts)
            peak_weights_list.append(w_k)

        peak_weights = torch.stack(peak_weights_list, dim=1)  # (B, top_k_peaks, E)

        # === 步骤6: 计算expert输出 ===
        if self.sparse_computation:
            # 稀疏计算模式：只计算被激活的experts
            expert_mask = (peak_weights.sum(dim=1) > self.sparse_threshold)  # (B, E)
            active_experts = expert_mask.any(dim=0)  # (E,)
            active_expert_indices = torch.where(active_experts)[0]

            expert_outputs = torch.zeros(
                B, self.num_experts, self.d_model,
                device=x_flat.device, dtype=x_flat.dtype
            )
            for idx in active_expert_indices:
                expert_outputs[:, idx, :] = self.experts[idx](x_flat)
        else:
            # 密集计算模式：计算所有experts（训练时推荐）
            expert_outputs = []
            for expert in self.experts:
                expert_outputs.append(expert(x_flat))
            expert_outputs = torch.stack(expert_outputs, dim=1)  # (B, E, d_model)

        # === 步骤7: 峰输出（局部加权求和）===
        # y_m = Σ_e g_{m,e} * f_e(x)
        peak_tokens = torch.bmm(peak_weights, expert_outputs)  # (B, top_k_peaks, d_model)

        # === 步骤8: Softmax加权聚合 ===
        # 无效峰 peak_energies=-inf → softmax → 0，自动忽略
        aggregation_weights = F.softmax(
            peak_energies / self.aggregation_temperature, dim=-1
        )  # (B, top_k_peaks)
        aggregation_weights = torch.nan_to_num(aggregation_weights, nan=0.0)

        # y = Σ_m a_m * y_m
        output = torch.bmm(
            aggregation_weights.unsqueeze(1),  # (B, 1, top_k_peaks)
            peak_tokens                        # (B, top_k_peaks, d_model)
        ).squeeze(1)  # (B, d_model)

        # === 步骤9: 共享Expert（始终激活，叠加到路由输出上）===
        if self.num_shared_experts > 0:
            for shared_expert in self.shared_experts:
                output = output + shared_expert(x_flat)

        # Reshape回原始形状
        if seq_len is not None:
            output = output.view(batch_size, seq_len, self.d_model)

        # 调试信息
        debug_info = None
        if return_debug_info:
            # 每个token激活的去重Expert数
            expert_active_mask = (peak_weights > 0.01).any(dim=1)  # (B, E) bool
            num_active_experts = expert_active_mask.sum(dim=1).float().mean().item()

            debug_info = {
                'energy_field': u,
                'energy_smooth': u_smooth,
                'peak_indices': peak_indices,
                'peak_energies': peak_energies,
                'valid_mask': valid_mask,
                'curvature': curvature,
                'radius': all_radius,
                'peak_radii': peak_radii,
                'peak_budgets': budgets,
                'peak_weights': peak_weights,
                'aggregation_weights': aggregation_weights,
                'expert_mask': expert_active_mask,           # (B, E) bool，三种类型统一字段
                'num_active_peaks': valid_mask.float().sum(dim=1).mean().item(),
                'num_active_experts': num_active_experts,
                'sparse_computation': self.sparse_computation
            }
            if self.sparse_computation:
                debug_info['num_active_experts'] = len(active_expert_indices)
                debug_info['active_expert_indices'] = active_expert_indices.cpu().tolist()

        return output, debug_info


# ===========================================================================
# Baseline MoE mechanisms（用于对比实验）
# ===========================================================================

class TopKMoE(nn.Module):
    """
    标准 Top-K MoE（Mixtral 风格 baseline）

    路由：Router MLP → top-K 选择 → softmax（仅对选中的K个expert）
    等同于 Mixtral-8x7B 的路由机制，作为最重要的基线对比。

    与 EFRMoE 的对比：
    - 相同的 Router MLP 结构（EnergyFieldRouter），保证参数量可比
    - 相同的 expert 数量和 expert_d_ff
    - top_k = max_active_experts，保证计算量可比
    - 区别：纯学习型路由（无能量场/峰检测机制）
    """
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_experts: int = 16,
        expert_d_ff: Optional[int] = None,
        top_k: int = 8,
        router_hidden_dim: Optional[int] = None,
        dropout: float = 0.0,
        sparse_computation: bool = False,
        sparse_threshold: float = 0.01,
        **kwargs
    ):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.expert_d_ff = expert_d_ff if expert_d_ff is not None else d_ff // 8
        self.num_experts = num_experts
        self.top_k = min(top_k, num_experts)
        self.sparse_computation = sparse_computation
        self.sparse_threshold = sparse_threshold

        self.experts = nn.ModuleList([
            Expert(d_model, self.expert_d_ff, dropout) for _ in range(num_experts)
        ])

        # 与 EFRMoE 使用相同结构的 Router MLP，保证参数量可比
        self.router = EnergyFieldRouter(d_model, num_experts, router_hidden_dim, dropout)

    def forward(
        self,
        x: torch.Tensor,
        return_debug_info: bool = False
    ) -> Tuple[torch.Tensor, Optional[Dict]]:
        original_shape = x.shape
        if x.dim() == 3:
            batch_size, seq_len, d_model = x.shape
            x_flat = x.reshape(-1, d_model)
        else:
            x_flat = x
            batch_size = x.size(0)
            seq_len = None

        B = x_flat.size(0)

        # Router → top-K → softmax over selected
        logits = self.router(x_flat)                                   # (B, E)
        topk_vals, topk_idx = torch.topk(logits, self.top_k, dim=-1)  # (B, K)
        weights = F.softmax(topk_vals, dim=-1)                         # (B, K)，和为1

        # Expert 输出
        if self.sparse_computation:
            unique_idx = topk_idx.unique().tolist()
            expert_outputs = torch.zeros(
                B, self.num_experts, self.d_model,
                device=x_flat.device, dtype=x_flat.dtype
            )
            for i in unique_idx:
                expert_outputs[:, i, :] = self.experts[i](x_flat)
        else:
            expert_outputs = torch.stack(
                [e(x_flat) for e in self.experts], dim=1
            )  # (B, E, d_model)

        # Gather selected experts 并加权求和
        idx_exp = topk_idx.unsqueeze(-1).expand(-1, -1, self.d_model)  # (B, K, d_model)
        selected = torch.gather(expert_outputs, 1, idx_exp)            # (B, K, d_model)
        output = (weights.unsqueeze(-1) * selected).sum(dim=1)         # (B, d_model)

        if seq_len is not None:
            output = output.view(batch_size, seq_len, self.d_model)

        debug_info = None
        if return_debug_info:
            # expert_mask: (B, E) bool，哪些 expert 被该 token 激活
            expert_mask = torch.zeros(
                B, self.num_experts, dtype=torch.bool, device=x_flat.device
            )
            expert_mask.scatter_(1, topk_idx, True)
            debug_info = {
                'router_logits': logits,
                'top_k_indices': topk_idx,
                'weights': weights,
                'expert_mask': expert_mask,                  # (B, E) bool，三种类型统一字段
                'num_active_experts': float(self.top_k),
                'num_active_peaks': float(self.top_k),
            }

        return output, debug_info


class ExpertChoiceMoE(nn.Module):
    """
    Expert Choice MoE（Zhou et al., 2022 baseline）

    路由逻辑翻转：每个 Expert 主动从 batch 中选 top-C 个 token，
    而非每个 token 选 expert。天然保证 Expert 间负载均衡，无需辅助 loss。

    capacity_factor：每个 expert 处理的 token 比例
        capacity = max(1, round(B × capacity_factor))
        设 capacity_factor = max_active_experts / num_experts 时，
        平均每 token 被 max_active_experts 个 expert 处理（与 TopKMoE 等效计算量）

    注：推理时（B=1），退化为密集计算（所有 expert 都选唯一的 token）。
    原论文: "Mixture-of-Experts with Expert Choice Routing", Zhou et al., 2022
    """
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_experts: int = 16,
        expert_d_ff: Optional[int] = None,
        capacity_factor: float = 0.5,
        router_hidden_dim: Optional[int] = None,
        dropout: float = 0.0,
        **kwargs
    ):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.expert_d_ff = expert_d_ff if expert_d_ff is not None else d_ff // 8
        self.num_experts = num_experts
        self.capacity_factor = capacity_factor

        self.experts = nn.ModuleList([
            Expert(d_model, self.expert_d_ff, dropout) for _ in range(num_experts)
        ])

        # 与 EFRMoE 使用相同结构的 Router MLP
        self.router = EnergyFieldRouter(d_model, num_experts, router_hidden_dim, dropout)

    def forward(
        self,
        x: torch.Tensor,
        return_debug_info: bool = False
    ) -> Tuple[torch.Tensor, Optional[Dict]]:
        original_shape = x.shape
        if x.dim() == 3:
            batch_size, seq_len, d_model = x.shape
            x_flat = x.reshape(-1, d_model)
        else:
            x_flat = x
            batch_size = x.size(0)
            seq_len = None

        B = x_flat.size(0)

        # Token-to-expert affinity scores
        logits = self.router(x_flat)  # (B, E)

        # 每个 expert 处理的 token 数
        capacity = max(1, round(B * self.capacity_factor))
        capacity = min(capacity, B)

        # Expert 视角：每列选 top-C 个 token
        # logits.t(): (E, B)  →  top_token_idx: (E, capacity)
        _, top_token_idx = torch.topk(logits.t(), capacity, dim=-1)  # (E, capacity)

        # 指示矩阵 I: (B, E)，I[t,e]=1 表示 expert e 选中了 token t
        I = torch.zeros(B, self.num_experts, device=x_flat.device, dtype=x_flat.dtype)
        expert_idx = torch.arange(self.num_experts, device=x_flat.device) \
                         .unsqueeze(-1).expand(-1, capacity)  # (E, capacity)
        I[top_token_idx.flatten(), expert_idx.flatten()] = 1.0  # scatter

        # 门控权重：token 视角的 softmax，再用 I 遮罩非选中位置
        G = F.softmax(logits, dim=-1)   # (B, E)
        G_masked = G * I                # (B, E)，未选中处为0

        # 密集模式：计算所有 expert 输出
        expert_outputs = torch.stack(
            [e(x_flat) for e in self.experts], dim=1
        )  # (B, E, d_model)

        # 加权求和：output[t] = Σ_e G_masked[t,e] × expert_outputs[t,e]
        output = (G_masked.unsqueeze(-1) * expert_outputs).sum(dim=1)  # (B, d_model)

        if seq_len is not None:
            output = output.view(batch_size, seq_len, self.d_model)

        debug_info = None
        if return_debug_info:
            avg_per_token = I.sum(dim=1).mean().item()  # 平均每 token 被几个 expert 选中
            debug_info = {
                'router_logits': logits,
                'capacity': capacity,
                'selection_mask': I,
                'expert_mask': I.bool(),                     # (B, E) bool，三种类型统一字段
                'num_active_experts': avg_per_token,
                'num_active_peaks': avg_per_token,
            }

        return output, debug_info


# ===========================================================================
# DeepSeekMoE（Dai et al., ACL 2024）
# ===========================================================================

class DeepSeekMoE(nn.Module):
    """
    DeepSeekMoE (Dai et al., ACL 2024)

    三个核心设计：
    1. Fine-grained expert segmentation：将 FFN 切分为 N 个小 expert，
       每个 expert 的中间维度 = expert_d_ff（远小于原始 d_ff），
       使 expert 知识更细粒度、更专一。

    2. Shared expert isolation：K_s 个 expert 始终激活，负责处理
       通用（共性）信息；其余 N 个 expert 参与 top-K 路由，负责
       处理专属（个性）信息。

    3. Simple linear router：用单层 Linear(d_model, N) 计算
       token-to-expert affinity，不带隐藏层（区别于我们的 EnergyFieldRouter）。

    4. Expert-level balance loss（辅助损失）：
       L_balance = α × N × Σ_i f_i × P_i
       其中 f_i = 该 batch 中被路由到 expert i 的 token 比例，
            P_i = router 对 expert i 的平均概率。
       防止 expert 塌陷，仅在训练时计算。

    Forward 输出：
       y = Σ_{i∈shared} FFN_i(x)
         + Σ_{i∈TopK_r(logits)} s_i · FFN_i(x)
       其中 s_i = Softmax over selected top-K scores
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_experts: int = 64,           # 路由 expert 总数
        expert_d_ff: Optional[int] = None,
        num_shared_experts: int = 2,     # 共享 expert 数量（始终激活）
        top_k: int = 6,                  # 每个 token 激活的路由 expert 数
        balance_loss_coef: float = 0.01, # 辅助负载均衡损失系数 α
        use_ring_conv: bool = False,     # 是否在 router 输出上施加环形图卷积
        dropout: float = 0.0,
        **kwargs                         # 忽略 MoE 无关参数
    ):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.num_shared_experts = num_shared_experts
        self.top_k = top_k
        self.balance_loss_coef = balance_loss_coef
        self.use_ring_conv = use_ring_conv
        self.expert_d_ff = expert_d_ff if expert_d_ff is not None else max(1, d_ff // num_experts)

        # 共享 expert（始终激活，处理通用特征）
        self.shared_experts = nn.ModuleList([
            Expert(d_model, self.expert_d_ff, dropout)
            for _ in range(num_shared_experts)
        ])

        # 路由 expert（细粒度，top-K 选择）
        self.routed_experts = nn.ModuleList([
            Expert(d_model, self.expert_d_ff, dropout)
            for _ in range(num_experts)
        ])

        # 简单线性 router（无隐藏层，与论文一致）
        self.router = nn.Linear(d_model, num_experts, bias=False)

        # 环形图卷积权重（仅 use_ring_conv=True 时启用）
        # ring_weights[i] 表示 expert i 到 expert (i+1) 的有向边权重
        # 初始化为 0：训练开始时等价于普通线性 router，梯度非零可学习
        if use_ring_conv:
            self.ring_weights = nn.Parameter(torch.zeros(num_experts))

    def forward(
        self,
        x: torch.Tensor,
        return_debug_info: bool = False
    ) -> Tuple[torch.Tensor, Optional[Dict]]:
        original_shape = x.shape
        if x.dim() == 3:
            batch_size, seq_len, d_model = x.shape
            x_flat = x.reshape(-1, d_model)
        else:
            x_flat = x
            seq_len = None

        B = x_flat.size(0)

        # === Router: token-to-expert affinity ===
        logits = self.router(x_flat)                                        # (B, N)

        # 环形图卷积：聚合相邻 expert 的 logit 信息
        # s'[i] = s[i] + ring_weights[i]*s[i+1] + ring_weights[i-1]*s[i-1]
        # 仅在 use_ring_conv=True 时生效；初始权重为 0 不影响训练起点
        if self.use_ring_conv:
            s_right = torch.roll(logits, -1, dims=-1)          # s[i+1]
            s_left  = torch.roll(logits,  1, dims=-1)          # s[i-1]
            w_left  = torch.roll(self.ring_weights, 1, dims=-1) # ring_weights[i-1]
            logits  = logits + self.ring_weights * s_right + w_left * s_left

        topk_vals, topk_idx = torch.topk(logits, self.top_k, dim=-1)       # (B, K)
        weights = F.softmax(topk_vals, dim=-1)                              # (B, K)

        # === 路由 expert 输出 ===
        expert_outputs = torch.stack(
            [e(x_flat) for e in self.routed_experts], dim=1
        )  # (B, N, d_model)
        idx_exp = topk_idx.unsqueeze(-1).expand(-1, -1, self.d_model)
        selected = torch.gather(expert_outputs, 1, idx_exp)                 # (B, K, d_model)
        routed_out = (weights.unsqueeze(-1) * selected).sum(dim=1)          # (B, d_model)

        # === 共享 expert 输出（始终激活）===
        shared_out = sum(e(x_flat) for e in self.shared_experts) \
            if self.num_shared_experts > 0 else 0

        output = routed_out + shared_out                                     # (B, d_model)

        # === Expert-level balance loss（仅训练时）===
        balance_loss = None
        if self.training and self.balance_loss_coef > 0:
            router_probs = F.softmax(logits, dim=-1)            # (B, N)
            expert_mask  = torch.zeros_like(router_probs)
            expert_mask.scatter_(1, topk_idx, 1.0)
            f_i = expert_mask.mean(dim=0)                       # (N,) token 分配比例
            P_i = router_probs.mean(dim=0)                      # (N,) 平均路由概率
            balance_loss = self.balance_loss_coef * self.num_experts * (f_i * P_i).sum()

        if seq_len is not None:
            output = output.view(original_shape)

        debug_info = None
        if return_debug_info:
            expert_mask_bool = torch.zeros(
                B, self.num_experts, dtype=torch.bool, device=x_flat.device
            )
            expert_mask_bool.scatter_(1, topk_idx, True)
            total_active = float(self.top_k + self.num_shared_experts)
            debug_info = {
                'router_logits':     logits,
                'top_k_indices':     topk_idx,
                'expert_mask':       expert_mask_bool,        # (B, N) bool
                'num_active_experts': total_active,
                'num_active_peaks':   total_active,
                'balance_loss':      balance_loss,            # scalar or None
            }

        return output, debug_info


# ===========================================================================
# GraphMoE：全连接图结构 Expert 路由
#
# 两个版本：
#   GraphMoEHebbian  — 边权重由 Hebbian 规则（共激活加强）手动更新，不走梯度
#   GraphMoEGrad     — 边权重用 softmax 参数化，由梯度下降训练
#
# 共同架构：
#   1. Linear router:  logits = W @ x            (B, N)
#   2. Graph conv:     E = α·logits + γ·(logits @ B)  (B 是行归一化邻接矩阵)
#   3. Top-K on E → expert 输出 + 共享 expert
#   4. Balance loss（同 DeepSeekMoE）
#
# 参数量（N=64，d_model=4096）：
#   vs DeepSeek: 多 α,γ 两个标量
#   Hebbian: 边权重为 buffer（不计入参数），额外参数仅 +2
#   Grad:    边权重为 Parameter N×N=4096，额外参数 +4098
# ===========================================================================

class GraphMoEHebbian(nn.Module):
    """
    GraphMoE - Hebbian 版本

    边权重矩阵 B (N×N, 行和=1, 对角=0) 存为 buffer，不走梯度。
    每次训练 forward 后，按论文保守性更新规则调整：
      - 共激活 expert 对之间的边加强（E_act 内部）
      - 跨组边（act ↔ un_act）削弱
      - 非激活 expert 对之间的边补偿加强（E_un_act 内部）
    保证每个结点的边权重之和始终为 1。
    """
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_experts: int = 64,
        expert_d_ff: Optional[int] = None,
        num_shared_experts: int = 2,
        top_k: int = 30,
        balance_loss_coef: float = 0.01,
        hebbian_lr: float = 0.005,       # Hebbian 学习率 β
        act_threshold: float = 0.4,      # batch 中激活比例超过该值才算"激活"
        dropout: float = 0.0,
        **kwargs
    ):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.num_shared_experts = num_shared_experts
        self.top_k = top_k
        self.balance_loss_coef = balance_loss_coef
        self.hebbian_lr = hebbian_lr
        self.act_threshold = act_threshold
        self.expert_d_ff = expert_d_ff if expert_d_ff is not None else max(1, d_ff // num_experts)

        self.shared_experts = nn.ModuleList([
            Expert(d_model, self.expert_d_ff, dropout) for _ in range(num_shared_experts)
        ])
        self.routed_experts = nn.ModuleList([
            Expert(d_model, self.expert_d_ff, dropout) for _ in range(num_experts)
        ])
        self.router = nn.Linear(d_model, num_experts, bias=False)

        # 图聚合系数（可学习标量）：γ=0.5 初始 → 自身 logit 与图聚合各占一半
        # 公式：E = γ·logits + (1-γ)·(logits @ B)
        # γ→1: 退化为纯线性 router；γ→0: 纯图聚合
        self.gamma = nn.Parameter(torch.full((1,), 0.5))

        # 边权重矩阵：buffer（不计入梯度），初始均匀 β_ij = 1/(N-1)
        N = num_experts
        B_init = torch.ones(N, N) / (N - 1)
        B_init.fill_diagonal_(0.0)
        self.register_buffer('edge_weights', B_init)

    @torch.no_grad()
    def _hebbian_update(self, topk_idx: torch.Tensor):
        """
        基于 batch 内的激活频率做 Hebbian 更新。
        topk_idx: (B_tokens, K)
        """
        N = self.num_experts
        B_tokens = topk_idx.shape[0]
        device = self.edge_weights.device

        # 统计每个 expert 的激活次数
        act_counts = torch.zeros(N, device=device)
        act_counts.scatter_add_(0, topk_idx.reshape(-1),
                                torch.ones(topk_idx.numel(), device=device))

        # 激活比例超过阈值的视为"激活"组
        act_mask = (act_counts / B_tokens) >= self.act_threshold  # (N,)
        N1 = int(act_mask.sum().item())
        N2 = N - N1

        if N1 <= 1 or N2 <= 1:
            return  # 无法区分两组，跳过

        S = act_mask.nonzero(as_tuple=True)[0]    # 激活 expert 索引
        U = (~act_mask).nonzero(as_tuple=True)[0]  # 非激活 expert 索引

        # act-unact 边权重总和
        V = self.edge_weights[S][:, U].sum().item()
        if V <= 0:
            return

        # 每条 act-unact 边的减少量
        delta = self.hebbian_lr * V / (N1 * N2)

        # 非负性保证
        min_edge = self.edge_weights[S][:, U].min().item()
        if min_edge <= 0:
            return
        delta = min(delta, 0.5 * min_edge)
        if delta <= 0:
            return

        # 削弱 act-unact 边（对称）
        self.edge_weights[S[:, None], U[None, :]] -= delta
        self.edge_weights[U[:, None], S[None, :]] -= delta

        # 补偿：加强 act-act 边（保证激活结点行和不变）
        if N1 > 1:
            delta_act = delta * N2 / (N1 - 1)
            self.edge_weights[S[:, None], S[None, :]] += delta_act
            self.edge_weights.fill_diagonal_(0.0)

        # 补偿：加强 un_act-un_act 边（保证非激活结点行和不变）
        if N2 > 1:
            delta_unact = delta * N1 / (N2 - 1)
            self.edge_weights[U[:, None], U[None, :]] += delta_unact
            self.edge_weights.fill_diagonal_(0.0)

        # PDF 的数学推导保证行和精确守恒，无需归一化。
        # 仅做 clamp 防止浮点误差引入极小负值，保持对角线为 0。
        self.edge_weights.clamp_(min=0.0)
        self.edge_weights.fill_diagonal_(0.0)

    def forward(self, x: torch.Tensor, return_debug_info: bool = False):
        original_shape = x.shape
        if x.dim() == 3:
            B_sz, seq_len, d_model = x.shape
            x_flat = x.reshape(-1, d_model)
        else:
            x_flat = x
            seq_len = None
        B = x_flat.size(0)

        # 1. Linear router
        logits = self.router(x_flat)                            # (B, N)

        # 2. 图卷积聚合（edge_weights 不走梯度）
        # clone() 创建计算快照：Hebbian 在后续原地更新 buffer，
        # 不影响此处已记录的计算图（避免 in-place version mismatch）
        E = self.gamma * logits + (1 - self.gamma) * (logits @ self.edge_weights.clone())  # (B, N)

        # 3. Top-K routing
        topk_vals, topk_idx = torch.topk(E, self.top_k, dim=-1)
        weights = F.softmax(topk_vals, dim=-1)

        # 4. Expert 计算
        expert_outputs = torch.stack([e(x_flat) for e in self.routed_experts], dim=1)
        idx_exp = topk_idx.unsqueeze(-1).expand(-1, -1, self.d_model)
        selected = torch.gather(expert_outputs, 1, idx_exp)
        routed_out = (weights.unsqueeze(-1) * selected).sum(dim=1)

        shared_out = sum(e(x_flat) for e in self.shared_experts) \
            if self.num_shared_experts > 0 else 0
        output = routed_out + shared_out

        # 5. Hebbian 更新（仅训练，不影响当前 batch 路由结果）
        if self.training:
            self._hebbian_update(topk_idx.detach())

        # 6. Balance loss
        balance_loss = None
        if self.training and self.balance_loss_coef > 0:
            router_probs = F.softmax(E, dim=-1)
            expert_mask_f = torch.zeros_like(router_probs)
            expert_mask_f.scatter_(1, topk_idx, 1.0)
            f_i = expert_mask_f.mean(dim=0)
            P_i = router_probs.mean(dim=0)
            balance_loss = self.balance_loss_coef * self.num_experts * (f_i * P_i).sum()

        if seq_len is not None:
            output = output.view(original_shape)

        debug_info = None
        if return_debug_info:
            expert_mask_bool = torch.zeros(B, self.num_experts, dtype=torch.bool, device=x_flat.device)
            expert_mask_bool.scatter_(1, topk_idx, True)
            total_active = float(self.top_k + self.num_shared_experts)
            debug_info = {
                'router_logits':      logits,
                'graph_logits':       E,
                'top_k_indices':      topk_idx,
                'expert_mask':        expert_mask_bool,
                'num_active_experts': total_active,
                'num_active_peaks':   total_active,
                'balance_loss':       balance_loss,
                'gamma':              self.gamma.item(),
                'edge_w_mean':        self.edge_weights.mean().item(),
                'edge_w_std':         self.edge_weights.std().item(),
            }
        return output, debug_info


class GraphMoEGrad(nn.Module):
    """
    GraphMoE - 梯度下降版本

    边权重用 softmax 参数化（对角线屏蔽 -inf 去掉自环）：
        B_ij = softmax(edge_logits + diag_mask, dim=1)_ij
    所有参数（router, experts, edge_logits, α, γ）统一由梯度下降训练。
    初始化：edge_logits=0 → B 均匀分布（1/(N-1)），α=1，γ=0。
    """
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_experts: int = 64,
        expert_d_ff: Optional[int] = None,
        num_shared_experts: int = 2,
        top_k: int = 30,
        balance_loss_coef: float = 0.01,
        dropout: float = 0.0,
        **kwargs
    ):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.num_shared_experts = num_shared_experts
        self.top_k = top_k
        self.balance_loss_coef = balance_loss_coef
        self.expert_d_ff = expert_d_ff if expert_d_ff is not None else max(1, d_ff // num_experts)

        self.shared_experts = nn.ModuleList([
            Expert(d_model, self.expert_d_ff, dropout) for _ in range(num_shared_experts)
        ])
        self.routed_experts = nn.ModuleList([
            Expert(d_model, self.expert_d_ff, dropout) for _ in range(num_experts)
        ])
        self.router = nn.Linear(d_model, num_experts, bias=False)

        # 图聚合系数（可学习），γ=0 初始 → 起点等同纯线性 top-K
        self.alpha = nn.Parameter(torch.ones(1))
        self.gamma = nn.Parameter(torch.zeros(1))

        # 边 logits：可训练 N×N 参数，初始=0 → softmax 后均匀分布
        self.edge_logits = nn.Parameter(torch.zeros(num_experts, num_experts))

        # 对角线掩码（buffer）：屏蔽自环，softmax 时自环概率=0
        diag_mask = torch.zeros(num_experts, num_experts)
        diag_mask.fill_diagonal_(float('-inf'))
        self.register_buffer('diag_mask', diag_mask)

    def _get_B(self) -> torch.Tensor:
        """计算行归一化邻接矩阵（去除自环）。"""
        return F.softmax(self.edge_logits + self.diag_mask, dim=1)  # (N, N)

    def forward(self, x: torch.Tensor, return_debug_info: bool = False):
        original_shape = x.shape
        if x.dim() == 3:
            B_sz, seq_len, d_model = x.shape
            x_flat = x.reshape(-1, d_model)
        else:
            x_flat = x
            seq_len = None
        B = x_flat.size(0)

        # 1. Linear router
        logits = self.router(x_flat)                            # (B, N)

        # 2. 图卷积聚合（梯度流经 edge_logits）
        B_matrix = self._get_B()                               # (N, N)
        E = self.alpha * logits + self.gamma * (logits @ B_matrix)  # (B, N)

        # 3. Top-K routing
        topk_vals, topk_idx = torch.topk(E, self.top_k, dim=-1)
        weights = F.softmax(topk_vals, dim=-1)

        # 4. Expert 计算
        expert_outputs = torch.stack([e(x_flat) for e in self.routed_experts], dim=1)
        idx_exp = topk_idx.unsqueeze(-1).expand(-1, -1, self.d_model)
        selected = torch.gather(expert_outputs, 1, idx_exp)
        routed_out = (weights.unsqueeze(-1) * selected).sum(dim=1)

        shared_out = sum(e(x_flat) for e in self.shared_experts) \
            if self.num_shared_experts > 0 else 0
        output = routed_out + shared_out

        # 5. Balance loss
        balance_loss = None
        if self.training and self.balance_loss_coef > 0:
            router_probs = F.softmax(E, dim=-1)
            expert_mask_f = torch.zeros_like(router_probs)
            expert_mask_f.scatter_(1, topk_idx, 1.0)
            f_i = expert_mask_f.mean(dim=0)
            P_i = router_probs.mean(dim=0)
            balance_loss = self.balance_loss_coef * self.num_experts * (f_i * P_i).sum()

        if seq_len is not None:
            output = output.view(original_shape)

        debug_info = None
        if return_debug_info:
            expert_mask_bool = torch.zeros(B, self.num_experts, dtype=torch.bool, device=x_flat.device)
            expert_mask_bool.scatter_(1, topk_idx, True)
            total_active = float(self.top_k + self.num_shared_experts)
            debug_info = {
                'router_logits':      logits,
                'graph_logits':       E,
                'top_k_indices':      topk_idx,
                'expert_mask':        expert_mask_bool,
                'num_active_experts': total_active,
                'num_active_peaks':   total_active,
                'balance_loss':       balance_loss,
                'alpha':              self.alpha.item(),
                'gamma':              self.gamma.item(),
                'edge_w_mean':        B_matrix.mean().item(),
                'edge_w_std':         B_matrix.std().item(),
            }
        return output, debug_info


# ===========================================================================
# DeepSeekMoE + 自适应 K（排序曲率法）
#
# 核心思想：将 router 输出降序排列，视 rank=0 为 peak，
# 通过二阶差分找到曲线的 elbow（下降速率最突然放缓处），
# 激活 rank 0 到 elbow 之间的所有 expert（数量随输入动态变化）。
#
# 相比固定 top-K：
#   - 简单输入 → 少量 expert 激活（模型"确定"时不浪费计算）
#   - 复杂输入 → 更多 expert 激活（自然适应难度）
#   - 不为凑数而激活低激活值 expert
#
# Elbow 检测公式：
#   sorted_E: E_0 >= E_1 >= ... >= E_{max_k-1}
#   d1[i]  = E_i - E_{i+1}          (一阶差分，下降速率，恒 >= 0)
#   d2[i]  = d1[i+1] - d1[i]        (二阶差分，下降速率的变化量)
#   elbow  = argmin(d2)              (d2 最负处：下降速率最突然减小)
#   k      = clamp(elbow + 2, min_k, max_k)
# ===========================================================================

class DeepSeekMoEAdaptive(nn.Module):
    """
    DeepSeekMoE with adaptive-K routing via sorted logit curvature.

    替代固定 top-K：通过 router 输出的排序曲线二阶差分找 elbow，
    激活数量由 min_k 到 max_k 动态决定。
    其余结构与 DeepSeekMoE 完全相同（linear router + shared experts）。

    elbow_mode 选项：
        'first'  - 第一个 elbow（d2 最负处），当前默认行为
        'second' - 第二个 elbow（d2 第二负处），跳过最早的尖锐转折
        'double' - 第一个 elbow 的 2 倍：k = clamp(first_k * 2, min_k, max_k)
    """
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_experts: int = 64,
        expert_d_ff: Optional[int] = None,
        num_shared_experts: int = 2,
        min_k: int = 1,              # 每个 token 最少激活的路由 expert 数
        max_k: int = 30,             # 每个 token 最多激活的路由 expert 数（预算上限）
        elbow_mode: str = 'first',   # 'first' | 'second' | 'double'
        balance_loss_coef: float = 0.01,
        dropout: float = 0.0,
        **kwargs
    ):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.num_shared_experts = num_shared_experts
        self.min_k = min_k
        self.max_k = max_k
        assert elbow_mode in ('first', 'second', 'double'), \
            f"elbow_mode must be 'first'/'second'/'double', got {elbow_mode!r}"
        self.elbow_mode = elbow_mode
        self.balance_loss_coef = balance_loss_coef
        self.expert_d_ff = expert_d_ff if expert_d_ff is not None else max(1, d_ff // num_experts)

        self.shared_experts = nn.ModuleList([
            Expert(d_model, self.expert_d_ff, dropout)
            for _ in range(num_shared_experts)
        ])
        self.routed_experts = nn.ModuleList([
            Expert(d_model, self.expert_d_ff, dropout)
            for _ in range(num_experts)
        ])
        self.router = nn.Linear(d_model, num_experts, bias=False)

    def _adaptive_k(self, logits: torch.Tensor):
        """
        对 router logits 降序排列，用二阶差分找 elbow，返回自适应 K。

        Returns:
            cand_vals: (B, max_k)  排序后的 top-max_k logit 值
            cand_idx:  (B, max_k)  对应的 expert 原始索引
            k_per_token: (B,)      每个 token 实际激活的 expert 数量
            active_mask: (B, max_k) True 表示该位置被激活
        """
        B, N = logits.shape
        sorted_vals, sorted_idx = torch.sort(logits, dim=-1, descending=True)

        # 只考虑 top-max_k 候选（节省计算）
        cand_vals = sorted_vals[:, :self.max_k]   # (B, max_k)
        cand_idx  = sorted_idx[:, :self.max_k]    # (B, max_k)

        if self.max_k >= self.min_k + 1:
            # 一阶差分：相邻排名之间的 logit 下降量（恒 >= 0）
            d1 = cand_vals[:, :-1] - cand_vals[:, 1:]   # (B, max_k-1)
            # 二阶差分：下降速率的变化量
            d2 = d1[:, 1:] - d1[:, :-1]                  # (B, max_k-2)

            # 搜索区间从 rank=min_k-1 开始，跳过最开头的转折
            # d2[j] 对应 "k=j+2"；要保证 k≥min_k，从 j=min_k-2 开始
            start = max(0, self.min_k - 2)               # min_k=3 → start=1
            d2_search = d2[:, start:]                    # (B, max_k-2-start)

            if self.elbow_mode == 'first':
                # 第一个 elbow：d2 最负处
                elbow = d2_search.argmin(dim=-1)         # (B,)
                k_per_token = (elbow + self.min_k).clamp(self.min_k, self.max_k)

            elif self.elbow_mode == 'second':
                # 第二个 elbow：d2 第二负处（跳过最尖锐的第一个转折）
                n_search = d2_search.shape[1]
                if n_search >= 2:
                    # topk(..., largest=False) 返回最小的 2 个值的索引
                    _, top2_idx = torch.topk(d2_search, k=2, dim=-1, largest=False)
                    second_elbow = top2_idx[:, 1]        # (B,) 第二负处的位置
                    k_per_token = (second_elbow + self.min_k).clamp(self.min_k, self.max_k)
                else:
                    # 搜索区间不足 2 个点，退化为 first
                    elbow = d2_search.argmin(dim=-1)
                    k_per_token = (elbow + self.min_k).clamp(self.min_k, self.max_k)

            elif self.elbow_mode == 'double':
                # 第一个 elbow 的 2 倍：k = clamp(first_k * 2, min_k, max_k)
                elbow = d2_search.argmin(dim=-1)         # (B,)
                k_first = elbow + self.min_k             # 第一个 elbow 对应的 k
                k_per_token = (k_first * 2).clamp(self.min_k, self.max_k)

        else:
            k_per_token = torch.full(
                (B,), self.min_k, dtype=torch.long, device=logits.device
            )

        # 构建激活 mask
        rank_range  = torch.arange(self.max_k, device=logits.device).unsqueeze(0)  # (1, max_k)
        active_mask = rank_range < k_per_token.unsqueeze(1)   # (B, max_k)

        return cand_vals, cand_idx, k_per_token, active_mask

    def forward(self, x: torch.Tensor, return_debug_info: bool = False):
        original_shape = x.shape
        if x.dim() == 3:
            B_sz, seq_len, d_model = x.shape
            x_flat = x.reshape(-1, d_model)
        else:
            x_flat = x
            seq_len = None
        B = x_flat.size(0)

        # 1. Linear router
        logits = self.router(x_flat)                                    # (B, N)

        # 2. 自适应 K 选择
        cand_vals, cand_idx, k_per_token, active_mask = self._adaptive_k(logits)
        # cand_vals, cand_idx: (B, max_k)  active_mask: (B, max_k)

        # 3. Softmax 权重（仅在激活位置有效，其余 -inf → 0）
        masked_vals = cand_vals.masked_fill(~active_mask, float('-inf'))
        weights = F.softmax(masked_vals, dim=-1)                        # (B, max_k)

        # 4. Expert 计算（计算所有 expert，gather 选中的）
        all_expert_out = torch.stack(
            [e(x_flat) for e in self.routed_experts], dim=1
        )                                                               # (B, N, d_model)
        idx_exp = cand_idx.unsqueeze(-1).expand(-1, -1, self.d_model)  # (B, max_k, d_model)
        selected   = torch.gather(all_expert_out, 1, idx_exp)          # (B, max_k, d_model)
        routed_out = (weights.unsqueeze(-1) * selected).sum(dim=1)     # (B, d_model)

        # 5. Shared experts（始终激活）
        shared_out = sum(e(x_flat) for e in self.shared_experts) \
            if self.num_shared_experts > 0 else 0
        output = routed_out + shared_out

        # 6. Balance loss（向量化 scatter，支持可变 K）
        balance_loss = None
        if self.training and self.balance_loss_coef > 0:
            router_probs = F.softmax(logits, dim=-1)                   # (B, N)
            # expert_mask_f[b, expert_i] = 1 若 expert_i 被 token b 激活
            expert_mask_f = torch.zeros(B, self.num_experts, device=x_flat.device)
            expert_mask_f.scatter_(1, cand_idx, active_mask.float())   # 向量化，无需循环
            f_i = expert_mask_f.mean(dim=0)                            # (N,)
            P_i = router_probs.mean(dim=0)                             # (N,)
            balance_loss = self.balance_loss_coef * self.num_experts * (f_i * P_i).sum()

        if seq_len is not None:
            output = output.view(original_shape)

        debug_info = None
        if return_debug_info:
            expert_mask_bool = torch.zeros(
                B, self.num_experts, dtype=torch.bool, device=x_flat.device
            )
            expert_mask_bool.scatter_(1, cand_idx, active_mask)
            avg_k = k_per_token.float().mean().item()
            total_active = avg_k + float(self.num_shared_experts)
            debug_info = {
                'router_logits':      logits,
                'top_k_indices':      cand_idx,
                'expert_mask':        expert_mask_bool,
                'k_per_token':        k_per_token,
                'avg_k_routed':       avg_k,
                'num_active_experts': total_active,
                'num_active_peaks':   total_active,
                'balance_loss':       balance_loss,
            }
        return output, debug_info


# ===========================================================================
# Dense FFN baseline（与 teacher 相同结构，用于测量各层蒸馏理论上限）
# ===========================================================================

class DenseMLP(nn.Module):
    """
    Dense FFN baseline

    与 teacher（DeepSeek MLP）完全相同的结构：
        Linear(d_model, d_ff) → GELU → Dropout → Linear(d_ff, d_model)

    用途：
        测量各层蒸馏的理论上限——如果 dense→dense 也有较高 val_distill，
        说明深层本身固有复杂性高；如果 dense→dense 接近 0，说明 MoE 架构是瓶颈。
    """
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.0,
        **kwargs   # 忽略 num_experts 等 MoE 专用参数
    ):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(
        self,
        x: torch.Tensor,
        return_debug_info: bool = False
    ) -> Tuple[torch.Tensor, Optional[Dict]]:
        original_shape = x.shape
        if x.dim() == 3:
            batch_size, seq_len, d_model = x.shape
            x_flat = x.reshape(-1, d_model)
        else:
            x_flat = x
            seq_len = None

        output = self.ffn(x_flat)

        if seq_len is not None:
            output = output.view(original_shape)

        debug_info = None
        if return_debug_info:
            debug_info = {
                'num_active_experts': 1.0,   # 整个 FFN 视为一个"expert"
                'num_active_peaks':   1.0,
            }

        return output, debug_info


# ===========================================================================
# 工厂函数：统一创建入口（通过 moe_type 参数控制机制）
# ===========================================================================

MOE_TYPES = ['efr_moe', 'efr_moe_linear', 'topk', 'expert_choice',
             'deepseek', 'deepseek_ring', 'graph_hebbian', 'graph_grad',
             'deepseek_adaptive', 'deepseek_adaptive_elbow2', 'deepseek_adaptive_double',
             'dense']

def create_moe(
    moe_type: str,
    d_model: int,
    d_ff: int,
    num_experts: int = 16,
    expert_d_ff: Optional[int] = None,
    max_active_experts: int = 8,
    top_k_peaks: int = 3,
    router_hidden_dim: Optional[int] = None,
    dropout: float = 0.0,
    **kwargs
) -> nn.Module:
    """
    MoE 模块统一工厂函数

    所有类型使用相同的 expert 配置（num_experts, expert_d_ff）和等效计算预算
    （max_active_experts），保证对比实验的公平性。

    moe_type 选项：
        'efr_moe'       - EFR-MoE（本文方法，能量场路由 + 硬峰检测）
        'topk'          - 标准 Top-K MoE（Mixtral 风格，top_k=max_active_experts）
        'expert_choice' - Expert Choice MoE（Zhou et al., 2022，
                          capacity_factor=max_active_experts/num_experts）
        'dense'         - Dense FFN baseline（与 teacher 相同结构，
                          测量各层蒸馏的理论上限）
    """
    if moe_type not in MOE_TYPES:
        raise ValueError(
            f"Unknown moe_type: '{moe_type}'. Available: {MOE_TYPES}"
        )

    common = dict(
        d_model=d_model,
        d_ff=d_ff,
        num_experts=num_experts,
        expert_d_ff=expert_d_ff,
        router_hidden_dim=router_hidden_dim,
        dropout=dropout,
    )

    if moe_type in ('efr_moe', 'efr_moe_linear'):
        # 空间超参自动随 num_experts 缩放（默认值针对 16 experts 校准）
        # r_min/r_max: 激活半径以 expert 索引为单位，需按 expert 数量等比缩放
        # smooth_sigma/kernel_size: 高斯平滑范围同理
        r_scale = num_experts / 16
        eff_r_min = kwargs.pop('r_min', 0.5 * r_scale)
        eff_r_max = kwargs.pop('r_max', 3.0 * r_scale)
        eff_sigma = kwargs.pop('smooth_sigma', round(1.0 * r_scale, 1))
        raw_ks    = max(5, int(round(5 * r_scale)))
        eff_ks    = raw_ks if raw_ks % 2 == 1 else raw_ks + 1   # must be odd
        eff_ks    = kwargs.pop('smooth_kernel_size', eff_ks)
        # efr_moe_linear: router_hidden_dim=0 → 去掉隐藏层，改用纯线性 router
        eff_router_hidden = 0 if moe_type == 'efr_moe_linear' else router_hidden_dim
        return EFRMoE(
            **{**common, 'router_hidden_dim': eff_router_hidden},
            max_active_experts=max_active_experts,
            top_k_peaks=top_k_peaks,
            r_min=eff_r_min,
            r_max=eff_r_max,
            smooth_sigma=eff_sigma,
            smooth_kernel_size=eff_ks,
            **kwargs
        )
    elif moe_type == 'topk':
        return TopKMoE(
            **common,
            top_k=max_active_experts,
            **kwargs
        )
    elif moe_type == 'expert_choice':
        return ExpertChoiceMoE(
            **common,
            capacity_factor=max_active_experts / num_experts,
            **kwargs
        )
    elif moe_type in ('deepseek', 'deepseek_ring'):
        # top_k = max_active_experts - num_shared_experts（路由部分的激活数）
        num_shared = kwargs.pop('num_shared_experts', 2)
        top_k_routed = max(1, max_active_experts - num_shared)
        return DeepSeekMoE(
            d_model=d_model,
            d_ff=d_ff,
            num_experts=num_experts,
            expert_d_ff=expert_d_ff,
            num_shared_experts=num_shared,
            top_k=top_k_routed,
            use_ring_conv=(moe_type == 'deepseek_ring'),
            dropout=dropout,
            **kwargs
        )
    elif moe_type in ('graph_hebbian', 'graph_grad'):
        num_shared = kwargs.pop('num_shared_experts', 2)
        top_k_routed = max(1, max_active_experts - num_shared)
        graph_cls = GraphMoEHebbian if moe_type == 'graph_hebbian' else GraphMoEGrad
        return graph_cls(
            d_model=d_model,
            d_ff=d_ff,
            num_experts=num_experts,
            expert_d_ff=expert_d_ff,
            num_shared_experts=num_shared,
            top_k=top_k_routed,
            dropout=dropout,
            **kwargs
        )
    elif moe_type in ('deepseek_adaptive', 'deepseek_adaptive_elbow2', 'deepseek_adaptive_double'):
        # 自适应 K：曲率 elbow 决定激活数量，与 DeepSeekMoE 相同的 shared expert 配置
        # min_k=3：从第3高的 expert 之后开始找 elbow，避免 elbow 永远卡在 rank0-1
        num_shared = kwargs.pop('num_shared_experts', 2)
        max_k_routed = max(1, max_active_experts - num_shared)
        mode_map = {
            'deepseek_adaptive':        'first',
            'deepseek_adaptive_elbow2': 'second',
            'deepseek_adaptive_double': 'double',
        }
        return DeepSeekMoEAdaptive(
            d_model=d_model,
            d_ff=d_ff,
            num_experts=num_experts,
            expert_d_ff=expert_d_ff,
            num_shared_experts=num_shared,
            min_k=3,
            max_k=max_k_routed,
            elbow_mode=mode_map[moe_type],
            dropout=dropout,
            **kwargs
        )
    elif moe_type == 'dense':
        # 只传 d_model、d_ff、dropout；忽略所有 MoE 专用参数
        return DenseMLP(d_model=d_model, d_ff=d_ff, dropout=dropout)


class EFRMoEWrapper(nn.Module):
    """
    MoE 模型集成包装器（兼容所有 moe_type：efr_moe / topk / expert_choice）

    LlamaMLP.forward(x) 返回单个 tensor，但各 MoE.forward(x) 返回 (tensor, debug_info)。
    此包装器让任意 MoE 模块可以直接替换 LlamaMLP，同时可选地记录激活信息。
    """
    def __init__(self, moe_module: nn.Module):
        super().__init__()
        self.moe_module = moe_module
        self.record_activation = False
        self.last_debug_info = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, debug_info = self.moe_module(
            x, return_debug_info=self.record_activation
        )
        if self.record_activation:
            self.last_debug_info = debug_info
        return output

    def enable_recording(self):
        self.record_activation = True

    def disable_recording(self):
        self.record_activation = False
        self.last_debug_info = None


class DistillationLoss(nn.Module):
    """
    蒸馏损失函数

    L = L_mse + λ_cos * L_cosine + λ₁ * L_expert_entropy + λ₂ * L_peak_entropy
    """
    def __init__(
        self,
        lambda_expert: float = 0.01,
        lambda_peak: float = 0.01,
        lambda_cosine: float = 1.0
    ):
        super().__init__()
        self.lambda_expert = lambda_expert
        self.lambda_peak = lambda_peak
        self.lambda_cosine = lambda_cosine

    def compute_entropy(self, probs: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """计算熵"""
        return -(probs * (probs + 1e-8).log()).sum(dim=dim)

    def forward(
        self,
        student_output: torch.Tensor,
        teacher_output: torch.Tensor,
        peak_weights: Optional[torch.Tensor] = None,
        aggregation_weights: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            student_output: (batch, d_model)
            teacher_output: (batch, d_model)
            peak_weights: (batch, num_peaks, num_experts) - 可选
            aggregation_weights: (batch, num_peaks) - 可选
        Returns:
            loss: 总损失
            loss_dict: 各项损失的详细信息
        """
        # 主蒸馏损失（MSE）
        distill_loss = F.mse_loss(student_output, teacher_output)

        loss_dict = {'distill': distill_loss.item()}
        total_loss = distill_loss

        # 方向对齐损失（Cosine Similarity）
        if self.lambda_cosine > 0:
            cosine_loss = 1.0 - F.cosine_similarity(student_output, teacher_output, dim=-1).mean()
            loss_dict['cosine'] = cosine_loss.item()
            total_loss = total_loss + self.lambda_cosine * cosine_loss

        # Expert激活熵正则（鼓励稀疏）
        if peak_weights is not None and self.lambda_expert > 0:
            # 计算每个样本的expert使用分布
            expert_usage = peak_weights.sum(dim=1)  # (batch, num_experts)
            expert_usage = expert_usage / (expert_usage.sum(dim=-1, keepdim=True) + 1e-8)

            expert_entropy = self.compute_entropy(expert_usage, dim=-1).mean()
            loss_dict['expert_entropy'] = expert_entropy.item()
            total_loss = total_loss + self.lambda_expert * expert_entropy

        # 峰权重熵正则（鼓励少量峰）
        if aggregation_weights is not None and self.lambda_peak > 0:
            peak_entropy = self.compute_entropy(aggregation_weights, dim=-1).mean()
            loss_dict['peak_entropy'] = peak_entropy.item()
            total_loss = total_loss + self.lambda_peak * peak_entropy

        loss_dict['total'] = total_loss.item()

        return total_loss, loss_dict


if __name__ == "__main__":
    # 测试
    print("Testing EFR-MoE (Hard Peak Detection)...")

    batch_size = 4
    d_model = 512
    d_ff = 2048
    num_experts = 16

    # 创建模型
    model = EFRMoE(
        d_model=d_model,
        d_ff=d_ff,
        num_experts=num_experts,
        top_k_peaks=3,
        max_active_experts=8,
    )

    # 测试输入
    x = torch.randn(batch_size, d_model)

    # 前向传播
    output, debug = model(x, return_debug_info=True)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Average active peaks: {debug['num_active_peaks']:.2f}")
    print(f"Average active experts: {debug['num_active_experts']:.2f}")
    print(f"Expert budgets (batch 0): {debug['peak_budgets'][0].tolist()}")
    print(f"Valid mask (batch 0): {debug['valid_mask'][0].tolist()}")
    print(f"Peak indices (batch 0): {debug['peak_indices'][0].tolist()}")
    print(f"Peak energies (batch 0): {[f'{v:.3f}' for v in debug['peak_energies'][0].tolist()]}")

    # 测试蒸馏损失
    teacher_output = torch.randn(batch_size, d_model)
    distill_criterion = DistillationLoss(lambda_expert=0.01, lambda_peak=0.01)

    loss, loss_dict = distill_criterion(
        output,
        teacher_output,
        debug['peak_weights'],
        debug['aggregation_weights']
    )

    print(f"\nDistillation loss: {loss.item():.4f}")
    print(f"Loss details: {loss_dict}")

    # 测试3D输入（batch × seq_len × d_model）
    x3d = torch.randn(2, 10, d_model)
    output3d, _ = model(x3d)
    assert output3d.shape == x3d.shape, f"Shape mismatch: {output3d.shape} != {x3d.shape}"
    print(f"\n3D input test passed: {x3d.shape} -> {output3d.shape}")

    print("\nEFR-MoE test completed successfully!")
