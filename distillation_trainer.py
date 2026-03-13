"""
层级蒸馏训练框架

用于将dense FFN或传统MoE层蒸馏为EFR-MoE层
支持直接替换模型中的指定层
"""

import json
import os
from typing import Dict, Any, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ---------------------------------------------------------------------------
# Diagnostic plots
# ---------------------------------------------------------------------------

def _save_diagnostic_plots(save_dir: str, expert_stats: Dict, layer_tag: str):
    """
    保存两张诊断图到 save_dir：
      1. expert_usage.png  - 每个 expert 的激活频率柱状图（红色=死亡 expert）
      2. k_distribution.png - 每个 token 激活 expert 数量的分布图（仅自适应 K 方法）
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [Warning] matplotlib not available, skipping diagnostic plots")
        return

    expert_usage_freq = expert_stats.get("expert_usage_freq", [])
    if expert_usage_freq:
        n = len(expert_usage_freq)
        uniform = 1.0 / max(n, 1)
        colors = ["orange" if f < 0.01 else "steelblue" for f in expert_usage_freq]
        dead = sum(1 for f in expert_usage_freq if f < 0.01)

        fig, ax = plt.subplots(figsize=(max(8, n // 4), 4))
        ax.bar(range(n), expert_usage_freq, color=colors)
        ax.axhline(uniform, color="red", linestyle="--",
                   label=f"Uniform baseline (1/{n}={uniform:.3f})")
        ax.set_xlabel("Expert ID")
        ax.set_ylabel("Activation Frequency")
        ax.set_title(
            f"Expert Activation Frequency  [{layer_tag}]\n"
            f"Dead experts (freq<1%): {dead}  (red bars)"
        )
        ax.legend()
        path = os.path.join(save_dir, "expert_usage.png")
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        print(f"  Expert usage plot  → {path}")

    k_distribution = expert_stats.get("k_distribution", {})
    avg_k_routed = expert_stats.get("avg_k_routed", None)
    if k_distribution:
        ks = sorted(k_distribution.keys())
        counts = [k_distribution[k] for k in ks]
        total = sum(counts)
        fracs = [c / max(total, 1) for c in counts]
        mean_k = avg_k_routed if avg_k_routed is not None else (
            sum(k * c for k, c in zip(ks, counts)) / max(total, 1)
        )

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar([str(k) for k in ks], fracs, color="mediumseagreen")
        ax.set_xlabel("Routed Experts per Token (k)")
        ax.set_ylabel("Fraction of Tokens")
        ax.set_title(
            f"Adaptive-K Distribution  [{layer_tag}]\n"
            f"k range: {min(ks)}-{max(ks)},  mean: {mean_k:.2f}"
        )
        path = os.path.join(save_dir, "k_distribution.png")
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        print(f"  K-distribution plot → {path}")


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class LayerOutputDataset(Dataset):
    """
    存储teacher层输入输出对的数据集

    通过hook收集teacher层的输入输出
    """

    def __init__(self, inputs: List[torch.Tensor], outputs: List[torch.Tensor]):
        self.inputs = inputs
        self.outputs = outputs

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, idx: int):
        return self.inputs[idx], self.outputs[idx]


# ---------------------------------------------------------------------------
# Teacher extractor
# ---------------------------------------------------------------------------

class TeacherLayerExtractor:
    """
    从teacher模型中提取指定层的输入输出

    使用forward hook机制
    """

    def __init__(self, model: nn.Module, layer_name: str):
        self.model = model
        self.layer_name = layer_name
        self.inputs: List[torch.Tensor] = []
        self.outputs: List[torch.Tensor] = []
        self._hook_handle = None

    def _get_layer_by_name(self, name: str) -> nn.Module:
        """根据名称获取层"""
        parts = name.split(".")
        module = self.model
        for part in parts:
            if part.isdigit():
                module = module[int(part)]
            else:
                module = getattr(module, part)
        return module

    def _hook_fn(self, module, input, output):
        """Hook函数，记录输入输出"""
        # input is a tuple; input[0] is (batch, seq_len, d_model)
        x_in = input[0].detach().cpu()
        if isinstance(output, tuple):
            x_out = output[0].detach().cpu()
        else:
            x_out = output.detach().cpu()

        # Store per-sample tensors
        for i in range(x_in.size(0)):
            self.inputs.append(x_in[i])   # (seq_len, d_model)
            self.outputs.append(x_out[i]) # (seq_len, d_model)

    def register_hook(self):
        """注册hook"""
        layer = self._get_layer_by_name(self.layer_name)
        self._hook_handle = layer.register_forward_hook(self._hook_fn)

    def remove_hook(self):
        """移除hook"""
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

    def extract(
        self,
        dataloader: DataLoader,
        max_samples: int,
        device: str,
    ) -> "LayerOutputDataset":
        """
        提取层的输入输出对

        Args:
            dataloader: 数据加载器
            max_samples: 最多提取的样本数
            device: 设备
        Returns:
            dataset: LayerOutputDataset
        """
        self.inputs = []
        self.outputs = []
        self.register_hook()

        n_batches = 0
        print(f"Extracting layer I/O: {self.layer_name}")

        with torch.no_grad():
            for batch in dataloader:
                if len(self.inputs) >= max_samples:
                    break
                batch = {k: v.to(device) for k, v in batch.items()}
                self.model(**batch)
                n_batches += 1

        self.remove_hook()

        self.inputs = self.inputs[:max_samples]
        self.outputs = self.outputs[:max_samples]

        print(f"Extracted {n_batches} batches, ~{len(self.inputs)} samples")
        return LayerOutputDataset(self.inputs, self.outputs)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class DistillationTrainer:
    """
    蒸馏训练器

    训练student EFR-MoE层以匹配teacher层的输出
    """

    def __init__(
        self,
        student_layer: nn.Module,
        distill_criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: str = "cuda",
        log_interval: int = 50,
        max_grad_norm: float = 1.0,
        scheduler=None,
    ):
        self.student_layer = student_layer.to(device)
        self.distill_criterion = distill_criterion
        self.optimizer = optimizer
        self.device = device
        self.log_interval = log_interval
        self.max_grad_norm = max_grad_norm
        self.scheduler = scheduler

    def train_epoch(self, dataloader: DataLoader, epoch: int) -> Dict[str, float]:
        """训练一个epoch"""
        self.student_layer.train()

        total_loss = 0.0
        total_distill = 0.0
        n_batches = 0

        print(f"Epoch {epoch}")

        for batch_idx, (x_in, x_out) in enumerate(dataloader):
            # x_in, x_out: (batch, seq_len, d_model) → flatten to (T, d_model)
            x_in = x_in.to(self.device).float().view(-1, x_in.shape[-1])
            x_out = x_out.to(self.device).float().view(-1, x_out.shape[-1])

            self.optimizer.zero_grad()

            # Forward through student
            result = self.student_layer(x_in, return_debug_info=True)
            if isinstance(result, tuple):
                student_out, debug_info = result
            else:
                student_out, debug_info = result, {}

            # Extract optional loss terms from debug_info
            peak_weights = debug_info.get("peak_weights", None)
            aggregation_weights = debug_info.get("aggregation_weights", None)

            loss, loss_dict = self.distill_criterion(
                student_out, x_out, peak_weights, aggregation_weights
            )

            loss.backward()
            if self.max_grad_norm > 0:
                nn.utils.clip_grad_norm_(self.student_layer.parameters(), self.max_grad_norm)
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()

            total_loss += loss_dict.get("total", loss.item())
            total_distill += loss_dict.get("distill", loss.item())
            n_batches += 1

            if (batch_idx + 1) % self.log_interval == 0:
                print(
                    f"  [{batch_idx+1}/{len(dataloader)}] "
                    f"loss={total_loss/n_batches:.6f} "
                    f"distill={total_distill/n_batches:.6f}"
                )

        return {
            "train_loss": total_loss / max(n_batches, 1),
            "train_distill": total_distill / max(n_batches, 1),
        }

    def evaluate(self, dataloader: DataLoader) -> Dict[str, Any]:
        """Evaluating"""
        self.student_layer.eval()

        total_loss = 0.0
        total_distill = 0.0
        n_batches = 0

        expert_usage_count: Optional[torch.Tensor] = None
        k_distribution: Dict[int, int] = {}
        avg_k_sum = 0.0
        avg_k_tokens = 0

        with torch.no_grad():
            for x_in, x_out in dataloader:
                x_in = x_in.to(self.device).float().view(-1, x_in.shape[-1])
                x_out = x_out.to(self.device).float().view(-1, x_out.shape[-1])

                result = self.student_layer(x_in, return_debug_info=True)
                if isinstance(result, tuple):
                    student_out, debug_info = result
                else:
                    student_out, debug_info = result, {}

                peak_weights = debug_info.get("peak_weights", None)
                aggregation_weights = debug_info.get("aggregation_weights", None)

                loss, loss_dict = self.distill_criterion(
                    student_out, x_out, peak_weights, aggregation_weights
                )

                total_loss += loss_dict.get("total", loss.item())
                total_distill += loss_dict.get("distill", loss.item())
                n_batches += 1

                # Track expert mask (bool tensor: T x num_experts)
                if "expert_mask" in debug_info:
                    mask = debug_info["expert_mask"].float().cpu()  # (T, E)
                    counts = mask.sum(dim=0)  # (E,)
                    if expert_usage_count is None:
                        expert_usage_count = counts
                    else:
                        expert_usage_count = expert_usage_count + counts

                # Track k per token
                if "k_per_token" in debug_info:
                    k_vals = debug_info["k_per_token"].cpu().flatten()
                    for kv in k_vals.tolist():
                        k = int(kv)
                        k_distribution[k] = k_distribution.get(k, 0) + 1
                        avg_k_sum += k
                        avg_k_tokens += 1

                # Fallback: infer avg active experts from expert_mask
                if "num_active_experts" in debug_info:
                    pass  # captured from k_per_token already

        # Compute expert stats
        if expert_usage_count is not None:
            total_acts = expert_usage_count.sum().item()
            expert_usage_freq = (expert_usage_count / max(total_acts, 1)).tolist()
            num_never_used = int((expert_usage_count == 0).sum().item())
            avg_active_experts = expert_usage_count.mean().item()
            expert_usage_count_list = [int(c) for c in expert_usage_count.tolist()]
        else:
            num_experts = getattr(self.student_layer, "num_experts", 0)
            expert_usage_freq = [0.0] * num_experts
            expert_usage_count_list = [0] * num_experts
            num_never_used = num_experts
            avg_active_experts = 0.0

        avg_k_routed = avg_k_sum / max(avg_k_tokens, 1)

        return {
            "val_loss": total_loss / max(n_batches, 1),
            "val_distill": total_distill / max(n_batches, 1),
            "avg_active_experts": avg_active_experts,
            "expert_usage_freq": expert_usage_freq,
            "expert_usage_count": expert_usage_count_list,
            "num_never_used": num_never_used,
            "k_distribution": k_distribution,
            "avg_k_routed": avg_k_routed,
        }

    def train(
        self,
        train_dataloader: DataLoader,
        val_dataloader: DataLoader,
        num_epochs: int,
        save_dir: str,
        patience: int = 5,
        min_delta: float = 1e-4,
    ) -> Dict[str, List]:
        """
        完整训练流程

        Args:
            patience: 连续多少个 epoch val_loss 无明显改善则停止
            min_delta: val_loss 相对改善的最小比例（相对变化 < min_delta 视为无改善）

        Returns:
            history: 训练历史
       """
        os.makedirs(save_dir, exist_ok=True)

        history: Dict[str, List] = {
            "train_loss": [],
            "train_distill": [],
            "val_loss": [],
            "val_distill": [],
            "avg_active_experts": [],
        }

        best_val_loss = float("inf")
        no_improve_count = 0
        _non_scalar = {"expert_usage_freq", "expert_usage_count", "k_distribution"}

        for epoch in range(1, num_epochs + 1):
            print("=" * 60)

            # --- Train ---
            train_metrics = self.train_epoch(train_dataloader, epoch)

            print("\nTraining Results:")
            for k, v in train_metrics.items():
                print(f"  {k}: {v:.6f}")

            # --- Validate ---
            val_metrics = self.evaluate(val_dataloader)

            print("\nValidation Results:")
            for k, v in val_metrics.items():
                if k in _non_scalar:
                    continue
                if isinstance(v, (int, float)):
                    print(f"  {k}: {v:.6f}")

            freq = val_metrics.get("expert_usage_freq", [])
            if freq:
                print(f"  expert_usage_freq: [{', '.join(f'{x:.3f}' for x in freq)}]")

            active_pct = sum(1 for f in freq if f > 0.01)
            nnu = val_metrics.get("num_never_used", 0)
            print(f"  experts_active(>1%): {active_pct}, never_used: {nnu}")

            # --- Record history ---
            history["train_loss"].append(train_metrics["train_loss"])
            history["train_distill"].append(train_metrics["train_distill"])
            history["val_loss"].append(val_metrics["val_loss"])
            history["val_distill"].append(val_metrics["val_distill"])
            history["avg_active_experts"].append(val_metrics.get("avg_active_experts", 0.0))

            val_loss = val_metrics["val_distill"]

            # --- Early stopping ---
            if val_loss < best_val_loss * (1 - min_delta):
                best_val_loss = val_loss
                no_improve_count = 0
                ckpt_path = os.path.join(save_dir, "best_model.pt")
                self.save_checkpoint(ckpt_path, epoch, val_metrics)
                print(f"\nSaved best model (val_loss: {val_loss:.6f})")
            else:
                no_improve_count += 1
                print(
                    f"\nNo improvement for {no_improve_count} epochs "
                    f"(best_val_loss: {best_val_loss:.6f})"
                )
                if no_improve_count >= patience:
                    print(
                        f"Early stopping at epoch {epoch} "
                        f"(no improvement for {patience} epochs)"
                    )
                    break

        # --- Save expert stats ---
        expert_stats = {
            "expert_usage_freq": val_metrics.get("expert_usage_freq", []),
            "expert_usage_count": val_metrics.get("expert_usage_count", []),
            "k_distribution": {str(k): v for k, v in val_metrics.get("k_distribution", {}).items()},
            "avg_k_routed": val_metrics.get("avg_k_routed", 0.0),
        }
        stats_path = os.path.join(save_dir, "expert_stats.json")
        with open(stats_path, "w") as f:
            json.dump(expert_stats, f, indent=2)
        print(f"\nExpert stats saved → {stats_path}")

        # --- Expert collapse check ---
        counts = val_metrics.get("expert_usage_count", [])
        if counts:
            total = sum(counts)
            mean_count = total / max(len(counts), 1)
            dead = sum(1 for c in counts if c == 0)
            low = sum(1 for c in counts if 0 < c < 0.1 * mean_count)
            print("\n[Expert Collapse Check]")
            print(f"  Total experts       : {len(counts)}")
            print(f"  Dead (0 activations): {dead}")
            print(f"  Low  (<10% of mean) : {low}")
            print(f"  Per-expert counts   : {counts}")

        # --- Adaptive-K summary ---
        k_dist = val_metrics.get("k_distribution", {})
        avg_k = val_metrics.get("avg_k_routed", 0.0)
        if k_dist:
            print("\n[Adaptive-K Summary]")
            print(f"  avg_k_routed : {avg_k:.3f}")
            print("  k distribution (k → token count) :")
            for k, cnt in sorted(k_dist.items()):
                print(f"    k={k} tokens")

        _save_diagnostic_plots(save_dir, expert_stats, save_dir.replace("/", "_"))

        return history

    def save_checkpoint(self, path: str, epoch: int, metrics: Dict, save_optimizer: bool = False):
        """保存检查点（默认不存 optimizer，节省约 50% 空间）"""
        ckpt = {
            "epoch": epoch,
            "model_state_dict": self.student_layer.state_dict(),
            "metrics": {k: v for k, v in metrics.items() if not isinstance(v, (list, dict))},
        }
        if save_optimizer:
            ckpt["optimizer_state_dict"] = self.optimizer.state_dict()
        torch.save(ckpt, path)

    def load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.student_layer.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        return ckpt.get("metrics", {})


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def create_student_from_teacher_config(
    teacher_layer: nn.Module,
    num_experts: int = 16,
    top_k_peaks: int = 3,
):
    """
    根据teacher层的配置创建student EFR-MoE层

    自动推断d_model和d_ff
    """
    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
    from efr_moe import EFRMoE

    # Try to infer d_model and d_ff from teacher layer weights
    d_model = None
    d_ff = None

    for name, param in teacher_layer.named_parameters():
        if param.dim() == 2:
            if "gate" in name or "up" in name:
                d_model = param.shape[1]
                d_ff = param.shape[0]
                break
            elif "down" in name:
                d_ff = param.shape[1]
                d_model = param.shape[0]
                break

    if d_model is None or d_ff is None:
        raise ValueError(
            "Cannot infer d_model and d_ff from teacher layer. Please specify manually."
        )

    print(f"Inferred config from teacher layer:")
    print(f"  d_model: {d_model}")
    print(f"  d_ff: {d_ff}")

    return EFRMoE(
        d_model=d_model,
        d_ff=d_ff,
        num_experts=num_experts,
        top_k_peaks=top_k_peaks,
    )


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Testing Distillation Trainer...")

    d_model = 64
    d_ff = 256
    n = 100

    inputs = [torch.randn(32, d_model) for _ in range(n)]
    outputs = [torch.randn(32, d_model) for _ in range(n)]

    from torch.utils.data import DataLoader
    from efr_moe import EFRMoE, DistillationLoss

    ds = LayerOutputDataset(inputs, outputs)
    loader = DataLoader(ds, batch_size=8, shuffle=True)

    student = EFRMoE(d_model=d_model, d_ff=d_ff, num_experts=8, top_k_peaks=2)
    criterion = DistillationLoss()
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)

    trainer = DistillationTrainer(student, criterion, optimizer, device="cpu")
    history = trainer.train(loader, loader, num_epochs=3, save_dir="./test_checkpoints")

    print("\nTraining history:")
    for i, tl in enumerate(history["train_loss"]):
        print(f"  Train loss: {tl:.6f}")

    print("\nDistillation Trainer test completed!")
