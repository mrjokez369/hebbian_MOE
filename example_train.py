"""
能量场MoE训练示例

演示如何训练和使用Energy Field MoE，包括：
1. 在简单分类任务上训练
2. 可视化训练过程中的能量场变化
3. 分析expert专业化
4. 与传统MoE对比
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from energy_field_moe import EnergyField1DMoE, EnergyField2DMoE
from visualize_energy_field import (
    visualize_1d_energy_field,
    visualize_batch_energy_patterns,
    visualize_2d_energy_field
)


class SimpleClassificationModel(nn.Module):
    """
    使用Energy Field MoE的分类模型
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_classes: int,
        num_experts: int = 8,
        use_2d: bool = False
    ):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # Energy Field MoE层
        if use_2d:
            grid_size = int(np.sqrt(num_experts))
            self.moe = EnergyField2DMoE(
                input_dim=hidden_dim,
                output_dim=hidden_dim,
                grid_size=(grid_size, grid_size)
            )
        else:
            self.moe = EnergyField1DMoE(
                input_dim=hidden_dim,
                output_dim=hidden_dim,
                num_experts=num_experts
            )

        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, return_moe_debug=False):
        h = self.encoder(x)

        if return_moe_debug:
            moe_out, debug = self.moe(h, return_debug_info=True)
            logits = self.classifier(moe_out)
            return logits, debug
        else:
            moe_out = self.moe(h)
            logits = self.classifier(moe_out)
            return logits


def create_synthetic_dataset(
    num_samples: int = 1000,
    input_dim: int = 64,
    num_classes: int = 4
):
    """
    创建合成数据集，不同类别有不同的分布特征
    """
    samples_per_class = num_samples // num_classes
    X_list = []
    y_list = []

    for class_id in range(num_classes):
        # 每个类别有不同的均值和方差
        mean = np.random.randn(input_dim) * 2
        cov = np.eye(input_dim) * (0.5 + class_id * 0.3)

        X_class = np.random.multivariate_normal(mean, cov, samples_per_class)
        y_class = np.full(samples_per_class, class_id)

        X_list.append(X_class)
        y_list.append(y_class)

    X = np.vstack(X_list).astype(np.float32)
    y = np.hstack(y_list).astype(np.int64)

    # 随机打乱
    indices = np.random.permutation(num_samples)
    X, y = X[indices], y[indices]

    return torch.from_numpy(X), torch.from_numpy(y)


def train_epoch(model, dataloader, criterion, optimizer, device):
    """训练一个epoch"""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for X, y in dataloader:
        X, y = X.to(device), y.to(device)

        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)

    avg_loss = total_loss / len(dataloader)
    accuracy = correct / total
    return avg_loss, accuracy


def evaluate(model, dataloader, criterion, device):
    """评估模型"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)

            logits = model(X)
            loss = criterion(logits, y)

            total_loss += loss.item()
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)

    avg_loss = total_loss / len(dataloader)
    accuracy = correct / total
    return avg_loss, accuracy


def analyze_expert_activation_during_training(
    model: SimpleClassificationModel,
    dataloader: DataLoader,
    device: torch.device,
    save_prefix: str = "training"
):
    """
    分析训练过程中expert的激活模式
    """
    model.eval()
    all_activations = []
    all_labels = []

    with torch.no_grad():
        for X, y in dataloader:
            X = X.to(device)
            _, debug = model(X, return_moe_debug=True)

            # 记录激活的expert数量
            num_activated = [len(mask[mask]) for mask in debug['expert_masks']]
            all_activations.extend(num_activated)
            all_labels.extend(y.numpy())

    # 统计每个类别激活的平均expert数量
    all_activations = np.array(all_activations)
    all_labels = np.array(all_labels)

    num_classes = len(np.unique(all_labels))
    avg_activations_per_class = []

    for class_id in range(num_classes):
        mask = all_labels == class_id
        avg_act = all_activations[mask].mean()
        avg_activations_per_class.append(avg_act)

    # 可视化
    plt.figure(figsize=(8, 5))
    plt.bar(range(num_classes), avg_activations_per_class, color='steelblue', edgecolor='black')
    plt.xlabel('Class ID', fontsize=12)
    plt.ylabel('Avg Number of Activated Experts', fontsize=12)
    plt.title('Average Expert Activation by Class', fontsize=14, fontweight='bold')
    plt.xticks(range(num_classes))
    plt.grid(True, alpha=0.3, axis='y')

    for i, v in enumerate(avg_activations_per_class):
        plt.text(i, v + 0.05, f'{v:.2f}', ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig(f'{save_prefix}_activation_by_class.png', dpi=300, bbox_inches='tight')
    print(f"Saved to {save_prefix}_activation_by_class.png")
    plt.close()

    print(f"\nAverage activated experts per class: {avg_activations_per_class}")


def main():
    # 设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 超参数
    input_dim = 64
    hidden_dim = 128
    num_classes = 4
    num_experts = 8
    batch_size = 32
    num_epochs = 20
    learning_rate = 0.001

    # 创建数据集
    print("\nCreating synthetic dataset...")
    X_train, y_train = create_synthetic_dataset(num_samples=1000, input_dim=input_dim, num_classes=num_classes)
    X_test, y_test = create_synthetic_dataset(num_samples=200, input_dim=input_dim, num_classes=num_classes)

    train_dataset = TensorDataset(X_train, y_train)
    test_dataset = TensorDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 创建模型
    print("\nInitializing Energy Field MoE model...")
    model = SimpleClassificationModel(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_classes=num_classes,
        num_experts=num_experts,
        use_2d=False
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # 训练
    print("\nStarting training...")
    train_losses, train_accs = [], []
    test_losses, test_accs = [], []

    for epoch in range(num_epochs):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)

        train_losses.append(train_loss)
        train_accs.append(train_acc)
        test_losses.append(test_loss)
        test_accs.append(test_acc)

        print(f"Epoch [{epoch+1}/{num_epochs}] "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
              f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}")

        # 每5个epoch可视化一次
        if (epoch + 1) % 5 == 0:
            # 获取一个batch进行可视化
            X_vis, y_vis = next(iter(test_loader))
            X_vis = X_vis.to(device)

            model.eval()
            with torch.no_grad():
                h_vis = model.encoder(X_vis)

                # 可视化能量场
                visualize_batch_energy_patterns(
                    model.moe,
                    h_vis[:4],  # 只可视化前4个样本
                    labels=[f'Class {y}' for y in y_vis[:4].numpy()],
                    save_path=f'epoch_{epoch+1}_batch_patterns.png'
                )

    # 绘制训练曲线
    print("\nPlotting training curves...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(train_losses, label='Train Loss', linewidth=2)
    ax1.plot(test_losses, label='Test Loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Test Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(train_accs, label='Train Accuracy', linewidth=2)
    ax2.plot(test_accs, label='Test Accuracy', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Training and Test Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=300, bbox_inches='tight')
    print("Saved training curves to training_curves.png")
    plt.close()

    # 分析expert激活模式
    print("\nAnalyzing expert activation patterns...")
    analyze_expert_activation_during_training(model, test_loader, device, save_prefix='final')

    # 可视化最终的能量场分布
    print("\nVisualizing final energy field distributions...")
    X_sample, y_sample = next(iter(test_loader))
    X_sample = X_sample.to(device)

    model.eval()
    with torch.no_grad():
        h_sample = model.encoder(X_sample)

        for i in range(min(4, len(X_sample))):
            visualize_1d_energy_field(
                model.moe,
                h_sample,
                sample_idx=i,
                save_path=f'final_energy_field_sample_{i}_class_{y_sample[i].item()}.png',
                title=f'Final Energy Field - Class {y_sample[i].item()}'
            )

    print("\nTraining completed! Check the generated visualization files.")


if __name__ == "__main__":
    main()
