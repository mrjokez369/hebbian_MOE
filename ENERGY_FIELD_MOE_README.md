# Energy Field Based Mixture of Experts (EF-MoE)

## 概述

这是一种全新的MoE（Mixture of Experts）机制，通过**能量场**的概念来动态选择和激活experts。与传统MoE相比，该机制具有以下创新点：

### 核心思想

1. **空间固定的Experts**: 每个expert被固定在N维空间的一个位置（均匀分布）
2. **能量场输出**: Router不直接输出routing权重，而是输出一个能量场分布
3. **连续函数拟合**: 通过插值将离散的能量值拟合为连续的能量场函数
4. **极值检测**: 找到能量场的局部极大值点，代表"能量密度中心"
5. **曲率自适应**: 根据极大值点的曲率计算激活半径
   - 曲率大（峰尖锐） → 半径小 → Router确定性高
   - 曲率小（峰平缓） → 半径大 → Router不确定性高
6. **动态激活**: 激活半径内的experts，数量根据任务自适应

## 解决的问题

### 1. 激活数量固定的问题

**传统MoE**: Top-K机制强制每次激活固定数量的experts（如Top-2）

**EF-MoE**:
- 简单任务可能只激活1个expert（单个尖锐的能量峰）
- 复杂任务可能激活多个experts（多个能量峰或较宽的能量峰）
- 数量完全由能量场的形态决定

### 2. 训练不稳定性问题

**传统MoE**: Load balancing损失强制router选择不同的experts，导致：
- 训练不稳定
- Expert难以实现专业化
- 梯度冲突

**EF-MoE**:
- Router输出平滑的能量场，训练更稳定
- 不需要额外的load balancing损失
- 空间上相邻的experts可以自然地形成功能簇
- 有利于expert的功能特异化

### 3. 可解释性问题

**EF-MoE**:
- 可以记录不同任务的能量场分布模式
- 像神经科学划分大脑功能区一样，为experts划分功能区
- 能量场的可视化直观展示routing决策

## 实现

### 1维实现 (`EnergyField1DMoE`)

```python
from energy_field_moe import EnergyField1DMoE

model = EnergyField1DMoE(
    input_dim=128,
    output_dim=128,
    num_experts=8,
    interpolation_points=100,  # 插值密度
    min_curvature_radius=0.5,  # 最小激活半径
    max_curvature_radius=3.0,  # 最大激活半径
    curvature_scale=1.0        # 曲率缩放因子
)

x = torch.randn(batch_size, 128)
output = model(x)

# 获取调试信息
output, debug = model(x, return_debug_info=True)
print(f"Activated experts: {debug['num_activated_experts']}")
```

#### 工作流程

1. Experts均匀分布在[0, 1]区间
2. Router输出每个expert位置的能量值（N维向量）
3. 使用三次样条插值拟合连续能量函数
4. 找到能量函数的局部极大值点
5. 对每个极大值点：
   - 计算二阶导数（曲率）
   - 激活半径 = `curvature_scale / |f''(x)|`
   - 激活半径内的experts被选中
6. 使用能量值作为权重（经过softmax）组合expert输出

### 2维实现 (`EnergyField2DMoE`)

```python
from energy_field_moe import EnergyField2DMoE

model = EnergyField2DMoE(
    input_dim=128,
    output_dim=128,
    grid_size=(4, 4),          # 4x4网格，共16个experts
    interpolation_factor=4,     # 插值密度倍数
    min_curvature_radius=0.3,
    max_curvature_radius=2.0,
    curvature_scale=0.5
)

x = torch.randn(batch_size, 128)
output = model(x)
```

#### 工作流程

1. Experts均匀分布在2维网格上
2. Router输出能量矩阵（展平为1维向量）
3. 重塑为2维并使用双三次插值
4. 使用最大值滤波器找到局部极大值点
5. 计算Hessian矩阵的迹作为平均曲率
6. 根据欧氏距离激活半径内的experts

## 可视化

### 基本可视化

```python
from visualize_energy_field import visualize_1d_energy_field

visualize_1d_energy_field(
    model=model,
    x=input_tensor,
    sample_idx=0,
    save_path='energy_field.png',
    title='Energy Field Distribution'
)
```

这将生成包含以下信息的图表：
- **上图**:
  - 蓝色曲线：插值后的连续能量场
  - 红点：离散expert位置的能量值
  - 绿色星：局部极大值点
  - 橙色方块：被激活的experts
- **下图**: 各expert的归一化权重

### Batch模式可视化

```python
from visualize_energy_field import visualize_batch_energy_patterns

visualize_batch_energy_patterns(
    model=model,
    x_batch=batch_tensor,
    labels=['Task A', 'Task B', 'Task C', 'Task D'],
    save_path='batch_patterns.png'
)
```

用于比较不同任务/样本的能量场模式。

### 2维能量场可视化

```python
from visualize_energy_field import visualize_2d_energy_field

visualize_2d_energy_field(
    model=model_2d,
    x=input_tensor,
    sample_idx=0,
    save_path='2d_energy_field.png'
)
```

显示：
- 能量场热图（插值后的连续分布）
- 离散expert的能量值
- 激活的experts及其权重

## 训练示例

```python
from example_train import SimpleClassificationModel

# 创建使用EF-MoE的分类模型
model = SimpleClassificationModel(
    input_dim=64,
    hidden_dim=128,
    num_classes=4,
    num_experts=8
)

# 标准训练流程
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

for epoch in range(num_epochs):
    for X, y in dataloader:
        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
```

运行完整示例：

```bash
python example_train.py
```

这将：
1. 在合成分类任务上训练模型
2. 定期可视化能量场分布
3. 分析每个类别激活的平均expert数量
4. 生成训练曲线和能量场可视化

## 超参数调优指南

### 关键超参数

1. **`num_experts`** / **`grid_size`**
   - 1维：建议8-16个experts
   - 2维：建议(3,3)到(5,5)，即9-25个experts
   - 太少：表达能力不足
   - 太多：训练困难，可能欠拟合

2. **`min_curvature_radius`** 和 **`max_curvature_radius`**
   - 控制激活半径的范围
   - `min`: 最确定情况下至少激活多大范围（建议0.3-0.5）
   - `max`: 最不确定情况下最多激活多大范围（建议2.0-3.0）
   - 半径以expert间距为单位（1维中相邻expert间距为1/(n-1)）

3. **`curvature_scale`**
   - 控制曲率到半径的转换灵敏度
   - 越大：同样曲率下激活半径越大
   - 建议：1维用0.5-1.5，2维用0.3-0.8
   - 需要根据具体任务调整

4. **`interpolation_points`** / **`interpolation_factor`**
   - 控制插值密度
   - 1维：100-200个点通常足够
   - 2维：4-8倍插值因子
   - 太高：计算开销大
   - 太低：可能遗漏极值点

### 调优策略

1. **初期**：先用较大的`curvature_scale`和`max_curvature_radius`，让模型倾向于激活更多experts
2. **中期**：逐渐减小，促进expert专业化
3. **监控**：观察每个样本平均激活的expert数量
   - 如果总是只激活1个 → 增大半径参数
   - 如果总是激活大部分 → 减小半径参数
   - 理想情况：根据样本复杂度自适应，平均2-4个

## 与传统MoE对比

| 特性 | 传统MoE (Top-K) | Energy Field MoE |
|------|-----------------|------------------|
| 激活数量 | 固定（K个） | 动态（1到多个） |
| 训练稳定性 | 需要load balancing损失 | 天然稳定 |
| Expert专业化 | 受load balancing限制 | 容易实现 |
| 可解释性 | 较低 | 高（能量场可视化） |
| 计算复杂度 | O(N) | O(N + 插值开销) |
| 适用场景 | 通用 | 任务复杂度差异大 |

## 扩展到Transformer

可以将EF-MoE集成到Transformer的FFN层：

```python
class TransformerBlockWithEFMoE(nn.Module):
    def __init__(self, d_model, num_experts=8):
        super().__init__()
        self.attention = MultiHeadAttention(d_model)
        self.moe = EnergyField1DMoE(
            input_dim=d_model,
            output_dim=d_model,
            num_experts=num_experts
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        # Self-attention
        x = x + self.attention(self.norm1(x))

        # EF-MoE FFN
        x = x + self.moe(self.norm2(x))

        return x
```

## 理论优势

### 1. 平滑性带来的稳定性

能量场的连续性使得：
- 梯度更加平滑
- 相邻experts可以共同参与（软边界）
- 避免discrete routing的梯度问题

### 2. 自然的专业化

- Expert的位置固定 → 每个expert有固定的"服务区域"
- 能量场学习将不同输入映射到不同区域
- 类似self-organizing map的效果

### 3. 任务复杂度感知

- 简单任务 → 尖锐能量峰 → 少量experts → 高效
- 复杂任务 → 平缓能量峰/多峰 → 更多experts → 表达力强

## 局限性与未来工作

### 当前局限

1. **插值开销**: 相比直接Top-K，有额外的插值和极值检测开销
2. **超参数敏感**: 曲率半径参数需要针对任务调整
3. **批处理**: 当前实现对batch中每个样本分别处理，不够高效

### 未来改进方向

1. **高效实现**:
   - GPU加速的批量插值
   - 可学习的插值方法（神经网络拟合）

2. **自适应超参数**:
   - 可学习的`curvature_scale`
   - 动态调整半径范围

3. **更高维度**:
   - 3维及以上的能量场
   - 更复杂的几何结构（球面、流形）

4. **理论分析**:
   - 收敛性证明
   - 与传统MoE的关系
   - Expert专业化的理论保证

## 文件说明

- `energy_field_moe.py`: 核心实现（1D和2D）
- `visualize_energy_field.py`: 可视化工具
- `example_train.py`: 完整训练示例
- `ENERGY_FIELD_MOE_README.md`: 本文档

## 引用

如果你使用了这个实现，请引用：

```bibtex
@misc{energy_field_moe2024,
  title={Energy Field Based Mixture of Experts},
  author={Your Name},
  year={2024},
  note={Dynamic expert activation through energy field modeling}
}
```

## 许可

MIT License

## 联系

如有问题或建议，欢迎提issue或联系作者。
