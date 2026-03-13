"""
完整的蒸馏示例

演示如何：
1. 加载预训练模型（或创建测试模型）
2. 提取teacher层的输入输出
3. 训练student EFR-MoE层
4. 替换原模型中的层
5. 评估性能
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import math
import os

from efr_moe import EFRMoE, DistillationLoss
from distillation_trainer import (
    TeacherLayerExtractor,
    DistillationTrainer,
    create_student_from_teacher_config
)
from model_surgery import ModelSurgeon, LayerIdentifier
from visualize_efr_moe import (
    visualize_energy_field,
    visualize_batch_patterns,
    plot_training_curves
)


class SimpleTransformerBlock(nn.Module):
    """简单的Transformer Block（用于测试）"""
    def __init__(self, d_model: int = 512, d_ff: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, num_heads=8, dropout=dropout, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        # Self-attention
        attn_out, _ = self.attention(self.norm1(x), self.norm1(x), self.norm1(x))
        x = x + attn_out

        # FFN
        x = x + self.mlp(self.norm2(x))

        return x


class SimpleTransformer(nn.Module):
    """简单的Transformer模型"""
    def __init__(
        self,
        vocab_size: int = 10000,
        d_model: int = 512,
        d_ff: int = 2048,
        num_layers: int = 6,
        max_seq_len: int = 512,
        dropout: float = 0.1
    ):
        super().__init__()
        self.d_model = d_model

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = nn.Parameter(torch.randn(1, max_seq_len, d_model) * 0.02)

        self.layers = nn.ModuleList([
            SimpleTransformerBlock(d_model, d_ff, dropout)
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(d_model)
        self.output = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        """
        Args:
            x: (batch_size, seq_len) - token IDs
        """
        seq_len = x.size(1)

        # Embedding + positional encoding
        x = self.embedding(x) * math.sqrt(self.d_model)
        x = x + self.pos_encoding[:, :seq_len, :]

        # Transformer layers
        for layer in self.layers:
            x = layer(x)

        x = self.norm(x)
        logits = self.output(x)

        return logits


def create_synthetic_dataloader(
    num_samples: int = 1000,
    seq_len: int = 128,
    vocab_size: int = 10000,
    batch_size: int = 32
):
    """创建合成数据加载器"""
    # 生成随机token IDs
    data = torch.randint(0, vocab_size, (num_samples, seq_len))

    dataset = TensorDataset(data)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    return dataloader


def main():
    """主训练流程"""
    print("="*80)
    print("EFR-MoE Distillation Example")
    print("="*80)

    # ========== 配置 ==========
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nDevice: {device}")

    # 模型配置
    d_model = 512
    d_ff = 2048
    num_layers = 4

    # 蒸馏配置
    num_experts = 16
    top_k_peaks = 3
    num_epochs = 5
    learning_rate = 1e-3

    # 数据配置
    num_train_samples = 800
    num_val_samples = 200
    batch_size = 16

    # 输出目录
    output_dir = './distillation_output'
    os.makedirs(output_dir, exist_ok=True)

    # ========== 1. 创建Teacher模型 ==========
    print("\n" + "="*80)
    print("Step 1: Creating Teacher Model")
    print("="*80)

    teacher_model = SimpleTransformer(
        d_model=d_model,
        d_ff=d_ff,
        num_layers=num_layers
    )
    teacher_model.to(device)
    teacher_model.eval()

    print(f"✓ Teacher model created")
    print(f"  Total parameters: {sum(p.numel() for p in teacher_model.parameters()):,}")

    # 识别FFN层
    ffn_layers = LayerIdentifier.find_ffn_layers(teacher_model)
    print(f"\nFound {len(ffn_layers)} FFN layers:")
    for name, _ in ffn_layers:
        print(f"  - {name}")

    # 选择要蒸馏的层
    target_layer_name = 'layers.0.mlp'
    print(f"\n→ Target layer for distillation: {target_layer_name}")

    # ========== 2. 提取Teacher层的输入输出 ==========
    print("\n" + "="*80)
    print("Step 2: Extracting Teacher Layer I/O")
    print("="*80)

    # 创建数据加载器
    train_dataloader = create_synthetic_dataloader(
        num_samples=num_train_samples,
        batch_size=batch_size
    )
    val_dataloader = create_synthetic_dataloader(
        num_samples=num_val_samples,
        batch_size=batch_size
    )

    # 提取层输入输出
    extractor = TeacherLayerExtractor(teacher_model, target_layer_name)

    print("\nExtracting training data...")
    train_dataset = extractor.extract(
        train_dataloader,
        max_samples=num_train_samples,
        device=device
    )

    print("\nExtracting validation data...")
    val_dataset = extractor.extract(
        val_dataloader,
        max_samples=num_val_samples,
        device=device
    )

    # 创建数据加载器
    train_distill_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )
    val_distill_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    # ========== 3. 创建Student EFR-MoE层 ==========
    print("\n" + "="*80)
    print("Step 3: Creating Student EFR-MoE Layer")
    print("="*80)

    student_layer = EFRMoE(
        d_model=d_model,
        d_ff=d_ff,
        num_experts=num_experts,
        top_k_peaks=top_k_peaks,
        # 平滑参数
        smooth_sigma=1.0,
        smooth_kernel_size=5,
        # 峰检测参数
        peak_alpha=10.0,
        peak_temperature=1.0,
        # 曲率参数
        r_min=0.5,
        r_max=3.0,
        curvature_beta=1.0,
        curvature_tau=1.0,
        # 峰路由参数
        gate_temperature=1.0,
        # 峰注意力参数
        peak_attention_heads=4,
        # 峰聚合参数
        aggregation_temperature=1.0,
        dropout=0.1
    )

    print(f"✓ Student EFR-MoE created")
    print(f"  d_model: {d_model}")
    print(f"  d_ff: {d_ff}")
    print(f"  num_experts: {num_experts}")
    print(f"  top_k_peaks: {top_k_peaks}")
    print(f"  Total parameters: {sum(p.numel() for p in student_layer.parameters()):,}")

    # ========== 4. 蒸馏训练 ==========
    print("\n" + "="*80)
    print("Step 4: Distillation Training")
    print("="*80)

    # 创建优化器和损失函数
    optimizer = optim.AdamW(student_layer.parameters(), lr=learning_rate, weight_decay=0.01)
    distill_criterion = DistillationLoss(
        lambda_expert=0.01,
        lambda_peak=0.01
    )

    # 创建训练器
    trainer = DistillationTrainer(
        student_layer=student_layer,
        distill_criterion=distill_criterion,
        optimizer=optimizer,
        device=device,
        log_interval=5
    )

    # 训练
    history = trainer.train(
        train_dataloader=train_distill_loader,
        val_dataloader=val_distill_loader,
        num_epochs=num_epochs,
        save_dir=output_dir
    )

    # 绘制训练曲线
    plot_training_curves(
        history,
        save_path=os.path.join(output_dir, 'training_curves.png')
    )

    # ========== 5. 可视化Student层的行为 ==========
    print("\n" + "="*80)
    print("Step 5: Visualizing Student Layer Behavior")
    print("="*80)

    # 获取一个batch进行可视化
    sample_inputs, _ = next(iter(val_distill_loader))
    sample_inputs = sample_inputs.to(device)

    # Flatten序列维度（如果存在）
    if sample_inputs.dim() == 3:
        batch_size, seq_len, d_model_dim = sample_inputs.shape
        sample_inputs_flat = sample_inputs.view(-1, d_model_dim)
        # 只取前几个token可视化
        sample_inputs_vis = sample_inputs_flat[:8]
    else:
        sample_inputs_vis = sample_inputs[:8]

    # 可视化单个样本
    visualize_energy_field(
        student_layer,
        sample_inputs_vis,
        sample_idx=0,
        save_path=os.path.join(output_dir, 'energy_field_sample.png'),
        title='Student EFR-MoE Energy Field'
    )

    # 可视化batch模式
    visualize_batch_patterns(
        student_layer,
        sample_inputs_vis,
        save_path=os.path.join(output_dir, 'batch_patterns.png')
    )

    # ========== 6. 替换Teacher模型中的层 ==========
    print("\n" + "="*80)
    print("Step 6: Replacing Teacher Layer with Student")
    print("="*80)

    surgeon = ModelSurgeon(teacher_model)

    # 替换层
    surgeon.replace_layer(target_layer_name, student_layer)

    # 保存替换后的模型
    surgeon.save_replaced_model(
        os.path.join(output_dir, 'replaced_model'),
        config={
            'num_experts': num_experts,
            'top_k_peaks': top_k_peaks,
            'd_model': d_model,
            'd_ff': d_ff
        }
    )

    # ========== 7. 评估替换后的性能 ==========
    print("\n" + "="*80)
    print("Step 7: Evaluating Replaced Model")
    print("="*80)

    teacher_model.eval()

    # 测试前向传播
    test_input = torch.randint(0, 10000, (4, 128)).to(device)  # (batch, seq_len)

    with torch.no_grad():
        output = teacher_model(test_input)

    print(f"✓ Forward pass successful")
    print(f"  Input shape: {test_input.shape}")
    print(f"  Output shape: {output.shape}")

    # 获取student层的统计信息
    with torch.no_grad():
        # 需要获取中间层的输入
        # 这里简化处理，直接用随机输入
        random_input = torch.randn(16, d_model).to(device)
        _, debug = student_layer(random_input, return_debug_info=True)

    print(f"\nStudent layer statistics:")
    print(f"  Average active peaks: {debug['num_active_peaks']:.2f}")
    print(f"  Peak indices (first sample): {debug['peak_indices'][0].cpu().tolist()}")

    # ========== 完成 ==========
    print("\n" + "="*80)
    print("Distillation Complete!")
    print("="*80)
    print(f"\nOutput files saved to: {output_dir}/")
    print("  - best_model.pt (best checkpoint)")
    print("  - training_curves.png")
    print("  - energy_field_sample.png")
    print("  - batch_patterns.png")
    print("  - replaced_model/ (replaced model directory)")

    print("\n✓ You can now use the replaced model as a drop-in replacement!")


if __name__ == "__main__":
    main()
