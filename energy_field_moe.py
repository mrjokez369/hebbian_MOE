"""
Energy Field Based Mixture of Experts (EF-MoE)

核心思想：
- 将每个expert固定在N维空间的固定位置
- Router输出能量场分布
- 通过能量场的极大值点和曲率动态决定激活哪些experts
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List, Optional
import numpy as np
from scipy import interpolate
from scipy.signal import find_peaks
from scipy.ndimage import maximum_filter


class Expert(nn.Module):
    """单个Expert网络"""
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EnergyFieldRouter(nn.Module):
    """能量场Router - 输出能量分布而非直接的routing权重"""
    def __init__(self, input_dim: int, num_experts: int, hidden_dim: int = 256):
        super().__init__()
        self.num_experts = num_experts

        # Router网络输出能量值
        self.router = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_experts)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, input_dim)
        Returns:
            energy: (batch_size, num_experts) - 每个expert位置的能量值
        """
        energy = self.router(x)
        # 使用softplus确保能量值非负
        energy = F.softplus(energy)
        return energy


class EnergyField1DMoE(nn.Module):
    """
    1维能量场MoE实现

    每个expert在1维空间均匀分布，router输出能量场，
    通过拟合、极值检测、曲率计算来动态选择experts
    """
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_experts: int = 8,
        expert_hidden_dim: int = 512,
        router_hidden_dim: int = 256,
        interpolation_points: int = 100,
        min_curvature_radius: float = 0.5,
        max_curvature_radius: float = 3.0,
        curvature_scale: float = 1.0
    ):
        super().__init__()

        self.num_experts = num_experts
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.interpolation_points = interpolation_points
        self.min_curvature_radius = min_curvature_radius
        self.max_curvature_radius = max_curvature_radius
        self.curvature_scale = curvature_scale

        # Experts在1维空间的固定位置 (均匀分布在[0, 1])
        self.expert_positions = torch.linspace(0, 1, num_experts)

        # 创建experts
        self.experts = nn.ModuleList([
            Expert(input_dim, expert_hidden_dim, output_dim)
            for _ in range(num_experts)
        ])

        # 能量场router
        self.router = EnergyFieldRouter(input_dim, num_experts, router_hidden_dim)

    def interpolate_energy_field(
        self,
        energy: torch.Tensor
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        拟合能量场为连续函数

        Args:
            energy: (num_experts,) - 离散能量值
        Returns:
            x_dense: 密集采样的x坐标
            y_dense: 对应的能量值
        """
        positions = self.expert_positions.cpu().numpy()
        energy_np = energy.detach().cpu().numpy()

        # 使用三次样条插值
        if len(positions) >= 4:
            cs = interpolate.CubicSpline(positions, energy_np, bc_type='natural')
        else:
            # 如果expert数量太少，使用线性插值
            cs = interpolate.interp1d(positions, energy_np, kind='linear',
                                     fill_value='extrapolate')

        # 在更密集的点上评估
        x_dense = np.linspace(0, 1, self.interpolation_points)
        y_dense = cs(x_dense)

        return x_dense, y_dense, cs

    def find_local_maxima(
        self,
        x_dense: np.ndarray,
        y_dense: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        找到能量场的局部极大值点

        Returns:
            peak_positions: 极大值点的位置
            peak_energies: 极大值点的能量
            peak_indices: 极大值点在密集数组中的索引
        """
        # 找到局部极大值
        peaks, properties = find_peaks(y_dense, prominence=0.1)

        if len(peaks) == 0:
            # 如果没有找到极大值，使用全局最大值
            peak_idx = np.argmax(y_dense)
            peaks = np.array([peak_idx])

        peak_positions = x_dense[peaks]
        peak_energies = y_dense[peaks]

        return peak_positions, peak_energies, peaks

    def compute_curvature_radius(
        self,
        cs: interpolate.CubicSpline,
        peak_position: float
    ) -> float:
        """
        计算极大值点的曲率，并转换为激活半径

        曲率大 -> 峰尖锐 -> 半径小（router确定）
        曲率小 -> 峰平缓 -> 半径大（router不确定）
        """
        # 计算二阶导数（曲率相关）
        second_derivative = cs(peak_position, 2)

        # 曲率 κ ≈ |f''(x)| (在极值点处一阶导数为0)
        curvature = abs(second_derivative)

        # 激活半径与曲率成反比
        # 使用可调节的缩放因子
        if curvature < 1e-6:
            radius = self.max_curvature_radius
        else:
            radius = self.curvature_scale / curvature
            # 限制在合理范围
            radius = np.clip(radius, self.min_curvature_radius, self.max_curvature_radius)

        return radius

    def select_experts(
        self,
        energy: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        根据能量场选择experts并计算权重

        Args:
            energy: (num_experts,) - 单个样本的能量分布
        Returns:
            expert_mask: (num_experts,) - bool tensor，表示哪些experts被激活
            expert_weights: (num_experts,) - 归一化后的权重
        """
        # 插值能量场
        x_dense, y_dense, cs = self.interpolate_energy_field(energy)

        # 找到局部极大值
        peak_positions, peak_energies, peak_indices = self.find_local_maxima(x_dense, y_dense)

        # 初始化mask
        expert_mask = torch.zeros(self.num_experts, dtype=torch.bool, device=energy.device)

        # 对每个极大值点，根据曲率计算激活半径
        for peak_pos in peak_positions:
            radius = self.compute_curvature_radius(cs, peak_pos)

            # 找到激活半径内的experts
            positions_device = self.expert_positions.to(energy.device)
            distances = torch.abs(positions_device - peak_pos)
            within_radius = distances <= radius
            expert_mask = expert_mask | within_radius

        # 计算权重：使用被激活experts的能量值
        expert_weights = torch.zeros_like(energy)
        if expert_mask.any():
            expert_weights[expert_mask] = energy[expert_mask]
            # Softmax归一化
            expert_weights[expert_mask] = F.softmax(energy[expert_mask], dim=0)
        else:
            # 如果没有expert被激活（理论上不应该发生），使用全局最大值
            max_idx = torch.argmax(energy)
            expert_mask[max_idx] = True
            expert_weights[max_idx] = 1.0

        return expert_mask, expert_weights

    def forward(
        self,
        x: torch.Tensor,
        return_debug_info: bool = False
    ) -> torch.Tensor:
        """
        Args:
            x: (batch_size, input_dim)
            return_debug_info: 是否返回调试信息
        Returns:
            output: (batch_size, output_dim)
            debug_info (optional): 包含能量场、激活信息等
        """
        batch_size = x.shape[0]

        # Router输出能量场
        energy_field = self.router(x)  # (batch_size, num_experts)

        # 计算所有experts的输出
        expert_outputs = torch.stack([
            expert(x) for expert in self.experts
        ], dim=1)  # (batch_size, num_experts, output_dim)

        # 对每个样本选择experts并计算加权输出
        outputs = []
        debug_info = {
            'energy_fields': [],
            'expert_masks': [],
            'expert_weights': [],
            'num_activated_experts': []
        } if return_debug_info else None

        for i in range(batch_size):
            # 选择experts
            expert_mask, expert_weights = self.select_experts(energy_field[i])

            # 加权组合expert输出
            weighted_output = (expert_outputs[i] * expert_weights.unsqueeze(1)).sum(dim=0)
            outputs.append(weighted_output)

            if return_debug_info:
                debug_info['energy_fields'].append(energy_field[i])
                debug_info['expert_masks'].append(expert_mask)
                debug_info['expert_weights'].append(expert_weights)
                debug_info['num_activated_experts'].append(expert_mask.sum().item())

        output = torch.stack(outputs, dim=0)

        if return_debug_info:
            return output, debug_info
        return output


class EnergyField2DMoE(nn.Module):
    """
    2维能量场MoE实现

    Experts在2维网格上均匀分布，router输出2维能量矩阵
    """
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        grid_size: Tuple[int, int] = (4, 4),  # (height, width)
        expert_hidden_dim: int = 512,
        router_hidden_dim: int = 256,
        interpolation_factor: int = 4,
        min_curvature_radius: float = 0.3,
        max_curvature_radius: float = 2.0,
        curvature_scale: float = 0.5
    ):
        super().__init__()

        self.grid_size = grid_size
        self.num_experts = grid_size[0] * grid_size[1]
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.interpolation_factor = interpolation_factor
        self.min_curvature_radius = min_curvature_radius
        self.max_curvature_radius = max_curvature_radius
        self.curvature_scale = curvature_scale

        # Experts在2维网格上的固定位置
        y_positions = torch.linspace(0, 1, grid_size[0])
        x_positions = torch.linspace(0, 1, grid_size[1])
        yy, xx = torch.meshgrid(y_positions, x_positions, indexing='ij')
        self.expert_positions = torch.stack([yy.flatten(), xx.flatten()], dim=1)  # (num_experts, 2)

        # 创建experts
        self.experts = nn.ModuleList([
            Expert(input_dim, expert_hidden_dim, output_dim)
            for _ in range(self.num_experts)
        ])

        # 能量场router
        self.router = EnergyFieldRouter(input_dim, self.num_experts, router_hidden_dim)

    def interpolate_energy_field_2d(
        self,
        energy: torch.Tensor
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        拟合2维能量场

        Args:
            energy: (num_experts,) - 离散能量值
        Returns:
            x_grid, y_grid: 密集网格坐标
            energy_grid: 插值后的能量场
        """
        positions = self.expert_positions.cpu().numpy()  # (num_experts, 2)
        energy_np = energy.detach().cpu().numpy()

        # 重塑为2维网格
        energy_grid_coarse = energy_np.reshape(self.grid_size)

        # 使用双三次插值
        from scipy.ndimage import zoom
        zoom_factor = (self.interpolation_factor, self.interpolation_factor)
        energy_grid_dense = zoom(energy_grid_coarse, zoom_factor, order=3)

        # 生成密集网格坐标
        dense_h, dense_w = energy_grid_dense.shape
        y_grid = np.linspace(0, 1, dense_h)
        x_grid = np.linspace(0, 1, dense_w)

        return x_grid, y_grid, energy_grid_dense

    def find_local_maxima_2d(
        self,
        energy_grid: np.ndarray,
        x_grid: np.ndarray,
        y_grid: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        找到2维能量场的局部极大值点

        Returns:
            peak_positions: (num_peaks, 2) - 极大值点的(y, x)坐标
            peak_energies: (num_peaks,) - 极大值点的能量
        """
        # 使用最大值滤波器找局部极大值
        local_max = maximum_filter(energy_grid, size=3)
        maxima_mask = (energy_grid == local_max) & (energy_grid > energy_grid.mean())

        # 获取极大值点的坐标
        peak_indices = np.argwhere(maxima_mask)

        if len(peak_indices) == 0:
            # 如果没有找到，使用全局最大值
            peak_idx = np.unravel_index(np.argmax(energy_grid), energy_grid.shape)
            peak_indices = np.array([peak_idx])

        # 转换为实际坐标
        peak_positions = []
        peak_energies = []
        for idx in peak_indices:
            y_pos = y_grid[idx[0]]
            x_pos = x_grid[idx[1]]
            peak_positions.append([y_pos, x_pos])
            peak_energies.append(energy_grid[idx[0], idx[1]])

        return np.array(peak_positions), np.array(peak_energies)

    def compute_average_curvature_2d(
        self,
        energy_grid: np.ndarray,
        peak_idx: Tuple[int, int],
        x_grid: np.ndarray,
        y_grid: np.ndarray
    ) -> float:
        """
        计算2维极大值点的平均曲率

        使用Hessian矩阵的迹作为曲率的度量
        """
        i, j = peak_idx
        h, w = energy_grid.shape

        # 计算数值二阶导数
        # 确保不越界
        if i > 0 and i < h-1 and j > 0 and j < w-1:
            # 二阶导数 (简单的中心差分)
            dy = y_grid[1] - y_grid[0] if len(y_grid) > 1 else 1.0
            dx = x_grid[1] - x_grid[0] if len(x_grid) > 1 else 1.0

            d2_dy2 = (energy_grid[i+1, j] - 2*energy_grid[i, j] + energy_grid[i-1, j]) / (dy**2)
            d2_dx2 = (energy_grid[i, j+1] - 2*energy_grid[i, j] + energy_grid[i, j-1]) / (dx**2)

            # Hessian的迹作为平均曲率
            avg_curvature = abs(d2_dy2 + d2_dx2) / 2
        else:
            # 边界情况，使用较小的曲率
            avg_curvature = 0.1

        # 转换为激活半径
        if avg_curvature < 1e-6:
            radius = self.max_curvature_radius
        else:
            radius = self.curvature_scale / avg_curvature
            radius = np.clip(radius, self.min_curvature_radius, self.max_curvature_radius)

        return radius

    def select_experts_2d(
        self,
        energy: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        根据2维能量场选择experts
        """
        # 插值能量场
        x_grid, y_grid, energy_grid = self.interpolate_energy_field_2d(energy)

        # 找到局部极大值
        peak_positions, peak_energies = self.find_local_maxima_2d(energy_grid, x_grid, y_grid)

        # 初始化mask
        expert_mask = torch.zeros(self.num_experts, dtype=torch.bool, device=energy.device)

        # 对每个极大值点，根据曲率计算激活半径
        for peak_pos in peak_positions:
            # 找到peak在密集网格中的索引
            y_idx = np.argmin(np.abs(y_grid - peak_pos[0]))
            x_idx = np.argmin(np.abs(x_grid - peak_pos[1]))

            radius = self.compute_average_curvature_2d(
                energy_grid, (y_idx, x_idx), x_grid, y_grid
            )

            # 找到激活半径内的experts (欧氏距离)
            positions_device = self.expert_positions.to(energy.device)
            peak_tensor = torch.tensor(peak_pos, device=energy.device, dtype=torch.float32)
            distances = torch.norm(positions_device - peak_tensor, dim=1)
            within_radius = distances <= radius
            expert_mask = expert_mask | within_radius

        # 计算权重
        expert_weights = torch.zeros_like(energy)
        if expert_mask.any():
            expert_weights[expert_mask] = energy[expert_mask]
            expert_weights[expert_mask] = F.softmax(energy[expert_mask], dim=0)
        else:
            max_idx = torch.argmax(energy)
            expert_mask[max_idx] = True
            expert_weights[max_idx] = 1.0

        return expert_mask, expert_weights

    def forward(
        self,
        x: torch.Tensor,
        return_debug_info: bool = False
    ) -> torch.Tensor:
        """
        Args:
            x: (batch_size, input_dim)
        Returns:
            output: (batch_size, output_dim)
        """
        batch_size = x.shape[0]

        # Router输出能量场
        energy_field = self.router(x)  # (batch_size, num_experts)

        # 计算所有experts的输出
        expert_outputs = torch.stack([
            expert(x) for expert in self.experts
        ], dim=1)  # (batch_size, num_experts, output_dim)

        # 对每个样本选择experts
        outputs = []
        debug_info = {
            'energy_fields': [],
            'expert_masks': [],
            'expert_weights': [],
            'num_activated_experts': []
        } if return_debug_info else None

        for i in range(batch_size):
            expert_mask, expert_weights = self.select_experts_2d(energy_field[i])
            weighted_output = (expert_outputs[i] * expert_weights.unsqueeze(1)).sum(dim=0)
            outputs.append(weighted_output)

            if return_debug_info:
                debug_info['energy_fields'].append(energy_field[i])
                debug_info['expert_masks'].append(expert_mask)
                debug_info['expert_weights'].append(expert_weights)
                debug_info['num_activated_experts'].append(expert_mask.sum().item())

        output = torch.stack(outputs, dim=0)

        if return_debug_info:
            return output, debug_info
        return output


if __name__ == "__main__":
    # 简单测试
    print("Testing 1D Energy Field MoE...")
    model_1d = EnergyField1DMoE(
        input_dim=128,
        output_dim=128,
        num_experts=8
    )

    x = torch.randn(4, 128)
    output, debug = model_1d(x, return_debug_info=True)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Num activated experts per sample: {debug['num_activated_experts']}")

    print("\nTesting 2D Energy Field MoE...")
    model_2d = EnergyField2DMoE(
        input_dim=128,
        output_dim=128,
        grid_size=(4, 4)
    )

    output_2d, debug_2d = model_2d(x, return_debug_info=True)
    print(f"Output shape: {output_2d.shape}")
    print(f"Num activated experts per sample: {debug_2d['num_activated_experts']}")
