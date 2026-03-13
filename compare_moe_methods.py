"""
对比传统Top-K MoE与Energy Field MoE

比较维度：
1. 激活expert数量的灵活性
2. 训练稳定性
3. Expert专业化程度
4. 推理速度
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
import time

from energy_field_moe import EnergyField1DMoE
from example_train import create_synthetic_dataset


class TraditionalTopKMoE(nn.Module):
    """
    传统的Top-K MoE实现
    """
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_experts: int = 8,
        k: int = 2,
        expert_hidden_dim: int = 512
    ):
        super().__init__()
        self.num_experts = num_experts
        self.k = k

        # Router
        self.router = nn.Linear(input_dim, num_experts)

        # Experts
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, expert_hidden_dim),
                nn.GELU(),
                nn.Linear(expert_hidden_dim, output_dim)
            )
            for _ in range(num_experts)
        ])

    def forward(self, x, return_debug_info=False):
        batch_size = x.shape[0]

        # Router输出
        router_logits = self.router(x)  # (batch, num_experts)
        router_probs = F.softmax(router_logits, dim=-1)

        # Top-K选择
        top_k_probs, top_k_indices = torch.topk(router_probs, self.k, dim=-1)

        # 归一化top-k权重
        top_k_weights = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)

        # 计算输出
        outputs = []
        expert_masks = []
        expert_weights_list = []

        for i in range(batch_size):
            # 选中的experts
            selected_experts = top_k_indices[i]
            weights = top_k_weights[i]

            # 计算加权输出
            output = torch.zeros(self.experts[0][0].out_features, device=x.device)
            for j, expert_idx in enumerate(selected_experts):
                expert_output = self.experts[expert_idx](x[i:i+1])
                output += weights[j] * expert_output.squeeze(0)

            outputs.append(output)

            # Debug info
            if return_debug_info:
                mask = torch.zeros(self.num_experts, dtype=torch.bool, device=x.device)
                mask[selected_experts] = True
                expert_masks.append(mask)

                expert_weights = torch.zeros(self.num_experts, device=x.device)
                expert_weights[selected_experts] = weights
                expert_weights_list.append(expert_weights)

        output = torch.stack(outputs, dim=0)

        if return_debug_info:
            return output, {
                'expert_masks': expert_masks,
                'expert_weights': expert_weights_list,
                'num_activated_experts': [self.k] * batch_size
            }

        return output


class LoadBalancedTopKMoE(TraditionalTopKMoE):
    """
    带Load Balancing损失的Top-K MoE
    """
    def __init__(self, *args, load_balance_weight=0.01, **kwargs):
        super().__init__(*args, **kwargs)
        self.load_balance_weight = load_balance_weight

    def compute_load_balance_loss(self, router_probs):
        """
        计算load balance损失，鼓励均匀使用experts
        """
        # 计算每个expert的平均使用概率
        expert_usage = router_probs.mean(dim=0)  # (num_experts,)

        # 目标是均匀分布
        target_usage = torch.ones_like(expert_usage) / self.num_experts

        # 使用KL散度
        loss = F.kl_div(
            expert_usage.log(),
            target_usage,
            reduction='batchmean'
        )

        return self.load_balance_weight * loss

    def forward(self, x, return_debug_info=False, return_aux_loss=False):
        batch_size = x.shape[0]

        # Router
        router_logits = self.router(x)
        router_probs = F.softmax(router_logits, dim=-1)

        # Load balance损失
        aux_loss = self.compute_load_balance_loss(router_probs)

        # Top-K
        top_k_probs, top_k_indices = torch.topk(router_probs, self.k, dim=-1)
        top_k_weights = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)

        # 输出
        outputs = []
        expert_masks = []
        expert_weights_list = []

        for i in range(batch_size):
            selected_experts = top_k_indices[i]
            weights = top_k_weights[i]

            output = torch.zeros(self.experts[0][0].out_features, device=x.device)
            for j, expert_idx in enumerate(selected_experts):
                expert_output = self.experts[expert_idx](x[i:i+1])
                output += weights[j] * expert_output.squeeze(0)

            outputs.append(output)

            if return_debug_info:
                mask = torch.zeros(self.num_experts, dtype=torch.bool, device=x.device)
                mask[selected_experts] = True
                expert_masks.append(mask)

                expert_weights = torch.zeros(self.num_experts, device=x.device)
                expert_weights[selected_experts] = weights
                expert_weights_list.append(expert_weights)

        output = torch.stack(outputs, dim=0)

        if return_aux_loss:
            if return_debug_info:
                return output, {
                    'expert_masks': expert_masks,
                    'expert_weights': expert_weights_list,
                    'num_activated_experts': [self.k] * batch_size
                }, aux_loss
            return output, aux_loss

        if return_debug_info:
            return output, {
                'expert_masks': expert_masks,
                'expert_weights': expert_weights_list,
                'num_activated_experts': [self.k] * batch_size
            }

        return output


def compare_activation_flexibility():
    """
    比较激活expert数量的灵活性
    """
    print("\n=== Comparison 1: Activation Flexibility ===")

    input_dim = 64
    num_experts = 8

    # 创建模型
    topk_moe = TraditionalTopKMoE(input_dim, input_dim, num_experts, k=2)
    ef_moe = EnergyField1DMoE(input_dim, input_dim, num_experts)

    # 测试数据：不同复杂度的样本
    simple_x = torch.randn(10, input_dim) * 0.1  # 低方差 -> 简单
    complex_x = torch.randn(10, input_dim) * 2.0  # 高方差 -> 复杂

    topk_moe.eval()
    ef_moe.eval()

    with torch.no_grad():
        # Top-K MoE
        _, topk_simple_debug = topk_moe(simple_x, return_debug_info=True)
        _, topk_complex_debug = topk_moe(complex_x, return_debug_info=True)

        # EF-MoE
        _, ef_simple_debug = ef_moe(simple_x, return_debug_info=True)
        _, ef_complex_debug = ef_moe(complex_x, return_debug_info=True)

    # 统计
    print("\nTop-K MoE:")
    print(f"  Simple samples: {np.mean(topk_simple_debug['num_activated_experts']):.2f} experts (std: 0.00)")
    print(f"  Complex samples: {np.mean(topk_complex_debug['num_activated_experts']):.2f} experts (std: 0.00)")

    ef_simple_acts = ef_simple_debug['num_activated_experts']
    ef_complex_acts = ef_complex_debug['num_activated_experts']

    print("\nEnergy Field MoE:")
    print(f"  Simple samples: {np.mean(ef_simple_acts):.2f} experts (std: {np.std(ef_simple_acts):.2f})")
    print(f"  Complex samples: {np.mean(ef_complex_acts):.2f} experts (std: {np.std(ef_complex_acts):.2f})")

    # 可视化
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Top-K
    axes[0].bar(['Simple', 'Complex'],
                [np.mean(topk_simple_debug['num_activated_experts']),
                 np.mean(topk_complex_debug['num_activated_experts'])],
                color=['steelblue', 'coral'], edgecolor='black')
    axes[0].set_ylabel('Num Activated Experts')
    axes[0].set_title('Top-K MoE (Fixed K=2)')
    axes[0].set_ylim(0, num_experts)
    axes[0].axhline(2, color='red', linestyle='--', label='K=2')
    axes[0].legend()

    # EF-MoE
    positions = [0, 1]
    axes[1].bar(positions,
                [np.mean(ef_simple_acts), np.mean(ef_complex_acts)],
                yerr=[np.std(ef_simple_acts), np.std(ef_complex_acts)],
                color=['steelblue', 'coral'], edgecolor='black', capsize=5)
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels(['Simple', 'Complex'])
    axes[1].set_ylabel('Num Activated Experts')
    axes[1].set_title('Energy Field MoE (Adaptive)')
    axes[1].set_ylim(0, num_experts)

    plt.tight_layout()
    plt.savefig('comparison_activation_flexibility.png', dpi=300, bbox_inches='tight')
    print("\nSaved comparison_activation_flexibility.png")
    plt.close()


def compare_training_stability():
    """
    比较训练稳定性
    """
    print("\n=== Comparison 2: Training Stability ===")

    input_dim = 64
    hidden_dim = 128
    num_classes = 4
    num_experts = 8
    num_epochs = 20
    batch_size = 32

    # 创建数据集
    X_train, y_train = create_synthetic_dataset(800, input_dim, num_classes)
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # 创建模型
    class SimpleModel(nn.Module):
        def __init__(self, moe_layer):
            super().__init__()
            self.encoder = nn.Linear(input_dim, hidden_dim)
            self.moe = moe_layer
            self.classifier = nn.Linear(hidden_dim, num_classes)

        def forward(self, x, return_aux_loss=False):
            h = self.encoder(x)
            if return_aux_loss and hasattr(self.moe, 'forward') and 'return_aux_loss' in self.moe.forward.__code__.co_varnames:
                moe_out, aux_loss = self.moe(h, return_aux_loss=True)
                logits = self.classifier(moe_out)
                return logits, aux_loss
            else:
                moe_out = self.moe(h)
                logits = self.classifier(moe_out)
                return logits

    # 三个模型：Top-K, Load-Balanced Top-K, EF-MoE
    models = {
        'Top-K MoE': SimpleModel(TraditionalTopKMoE(hidden_dim, hidden_dim, num_experts, k=2)),
        'Load-Balanced Top-K': SimpleModel(LoadBalancedTopKMoE(hidden_dim, hidden_dim, num_experts, k=2)),
        'Energy Field MoE': SimpleModel(EnergyField1DMoE(hidden_dim, hidden_dim, num_experts))
    }

    results = {}

    for name, model in models.items():
        print(f"\nTraining {name}...")

        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()

        losses = []

        for epoch in range(num_epochs):
            model.train()
            epoch_losses = []

            for X, y in train_loader:
                optimizer.zero_grad()

                if name == 'Load-Balanced Top-K':
                    logits, aux_loss = model(X, return_aux_loss=True)
                    loss = criterion(logits, y) + aux_loss
                else:
                    logits = model(X)
                    loss = criterion(logits, y)

                loss.backward()
                optimizer.step()

                epoch_losses.append(loss.item())

            losses.append(np.mean(epoch_losses))

        results[name] = losses

    # 可视化
    plt.figure(figsize=(10, 6))
    for name, losses in results.items():
        plt.plot(losses, label=name, linewidth=2)

    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Training Loss', fontsize=12)
    plt.title('Training Stability Comparison', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('comparison_training_stability.png', dpi=300, bbox_inches='tight')
    print("\nSaved comparison_training_stability.png")
    plt.close()

    # 计算loss方差（稳定性指标）
    print("\nLoss Variance (lower = more stable):")
    for name, losses in results.items():
        variance = np.var(losses)
        print(f"  {name}: {variance:.6f}")


def compare_inference_speed():
    """
    比较推理速度
    """
    print("\n=== Comparison 3: Inference Speed ===")

    input_dim = 128
    num_experts = 8
    batch_size = 32
    num_iterations = 100

    models = {
        'Top-K MoE': TraditionalTopKMoE(input_dim, input_dim, num_experts, k=2),
        'Energy Field MoE': EnergyField1DMoE(input_dim, input_dim, num_experts)
    }

    x = torch.randn(batch_size, input_dim)

    results = {}

    for name, model in models.items():
        model.eval()

        # Warmup
        with torch.no_grad():
            for _ in range(10):
                _ = model(x)

        # Timing
        start_time = time.time()
        with torch.no_grad():
            for _ in range(num_iterations):
                _ = model(x)
        end_time = time.time()

        avg_time = (end_time - start_time) / num_iterations * 1000  # ms
        results[name] = avg_time

    print("\nAverage inference time per batch:")
    for name, avg_time in results.items():
        print(f"  {name}: {avg_time:.4f} ms")

    # 可视化
    plt.figure(figsize=(8, 5))
    bars = plt.bar(results.keys(), results.values(), color=['steelblue', 'coral'], edgecolor='black')
    plt.ylabel('Time (ms)', fontsize=12)
    plt.title('Inference Speed Comparison', fontsize=14, fontweight='bold')
    plt.xticks(rotation=15, ha='right')

    for bar, val in zip(bars, results.values()):
        plt.text(bar.get_x() + bar.get_width()/2, val + 0.1,
                f'{val:.2f}ms', ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig('comparison_inference_speed.png', dpi=300, bbox_inches='tight')
    print("\nSaved comparison_inference_speed.png")
    plt.close()

    print(f"\nSpeedup: {results['Energy Field MoE'] / results['Top-K MoE']:.2f}x slower")
    print("(EF-MoE has overhead from interpolation and peak detection)")


def main():
    print("=" * 60)
    print("Comparing MoE Methods: Top-K vs Energy Field")
    print("=" * 60)

    compare_activation_flexibility()
    compare_training_stability()
    compare_inference_speed()

    print("\n" + "=" * 60)
    print("Comparison complete! Check the generated PNG files.")
    print("=" * 60)


if __name__ == "__main__":
    main()
