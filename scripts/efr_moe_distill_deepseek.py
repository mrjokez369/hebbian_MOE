#!/usr/bin/env python3
"""
Multi-layer EFR-MoE distillation for DeepSeek dense model + C4.

This script:
1) Loads a local DeepSeek model
2) Streams C4.en, tokenizes, and caches to a reusable TensorDataset
3) For each target layer: extracts I/O, trains an EFR-MoE student, saves checkpoint
4) Skips the first/last K layers (kept as dense) per MoE placement research
"""

import argparse
import gc
import math
import os
import sys
from typing import Dict, Any, Iterator, List

# 将项目根目录加入模块搜索路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from torch.utils.data import DataLoader, TensorDataset, IterableDataset
from torch.optim.lr_scheduler import LambdaLR
from transformers import AutoModel, AutoTokenizer
from datasets import load_dataset

from distillation_trainer import TeacherLayerExtractor, DistillationTrainer
from efr_moe import create_moe, MOE_TYPES, DistillationLoss


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

class C4StreamDataset(IterableDataset):
    def __init__(
        self,
        tokenizer,
        split: str,
        seq_len: int,
        max_samples: int,
        cache_dir: str,
    ):
        self.tokenizer = tokenizer
        self.split = split
        self.seq_len = seq_len
        self.max_samples = max_samples
        self.cache_dir = cache_dir

    def _iter_texts(self) -> Iterator[str]:
        ds = load_dataset(
            "allenai/c4",
            "en",
            split=self.split,
            streaming=True,
            cache_dir=self.cache_dir,
        )
        count = 0
        for item in ds:
            text = item.get("text")
            if not text:
                continue
            yield text
            count += 1
            if self.max_samples is not None and count >= self.max_samples:
                break

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        for text in self._iter_texts():
            tokens = self.tokenizer(
                text,
                truncation=True,
                padding="max_length",
                max_length=self.seq_len,
                return_tensors="pt",
            )
            yield {
                "input_ids": tokens["input_ids"].squeeze(0),
                "attention_mask": tokens["attention_mask"].squeeze(0),
            }


def collate_batch(batch: Any) -> Dict[str, torch.Tensor]:
    input_ids = torch.stack([x["input_ids"] for x in batch], dim=0)
    attention_mask = torch.stack([x["attention_mask"] for x in batch], dim=0)
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def cache_c4_data(
    tokenizer,
    split: str,
    seq_len: int,
    max_samples: int,
    batch_size: int,
    cache_dir: str,
) -> TensorDataset:
    """Stream C4 data once and cache as a TensorDataset (reusable across layers)."""
    stream_ds = C4StreamDataset(tokenizer, split, seq_len, max_samples, cache_dir)
    loader = DataLoader(stream_ds, batch_size=batch_size, collate_fn=collate_batch)

    all_input_ids = []
    all_attention_mask = []
    collected = 0

    for batch in loader:
        all_input_ids.append(batch["input_ids"])
        all_attention_mask.append(batch["attention_mask"])
        collected += batch["input_ids"].size(0)
        if collected >= max_samples:
            break

    input_ids = torch.cat(all_input_ids, dim=0)[:max_samples]
    attention_mask = torch.cat(all_attention_mask, dim=0)[:max_samples]

    print(f"  Cached {input_ids.size(0)} samples from C4 ({split})")
    return TensorDataset(input_ids, attention_mask)


def cached_dataset_to_dict_loader(
    dataset: TensorDataset, batch_size: int, shuffle: bool = False
) -> DataLoader:
    """Wrap a TensorDataset into a DataLoader that yields dicts (for model(**batch))."""
    def _collate(batch):
        ids = torch.stack([b[0] for b in batch], dim=0)
        mask = torch.stack([b[1] for b in batch], dim=0)
        return {"input_ids": ids, "attention_mask": mask}

    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=_collate)


# ---------------------------------------------------------------------------
# Layer targeting
# ---------------------------------------------------------------------------

def resolve_target_layers(
    model, skip_first: int, skip_last: int, layer_name: str = None
) -> List[str]:
    """Determine which layers to distill."""
    if layer_name:
        # 单层模式（向后兼容）
        return [layer_name]

    # 从模型 config 推断层数
    cfg = getattr(model, "config", None)
    num_layers = None
    if cfg is not None:
        num_layers = getattr(cfg, "num_hidden_layers", None) or getattr(cfg, "n_layer", None)

    if num_layers is None:
        # fallback: 遍历 model.layers
        layers_module = getattr(model, "layers", None)
        if layers_module is not None:
            num_layers = len(layers_module)

    if num_layers is None:
        raise ValueError("Cannot determine number of layers from model. Use --layer_name.")

    start = skip_first
    end = num_layers - skip_last  # exclusive

    if start >= end:
        raise ValueError(
            f"No layers to distill: num_layers={num_layers}, "
            f"skip_first={skip_first}, skip_last={skip_last}"
        )

    target_layers = [f"layers.{i}.mlp" for i in range(start, end)]
    return target_layers


# ---------------------------------------------------------------------------
# Per-layer distillation
# ---------------------------------------------------------------------------

def distill_one_layer(
    teacher,
    layer_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    args,
    device: str,
    d_model: int,
    d_ff: int,
):
    """Extract I/O, train student, save checkpoint for one layer."""

    layer_tag = layer_name.replace(".", "_")
    layer_save_dir = os.path.join(args.save_dir, layer_tag)
    os.makedirs(layer_save_dir, exist_ok=True)

    # --- Extract I/O ---
    extractor = TeacherLayerExtractor(teacher, layer_name)
    train_pairs = extractor.extract(
        train_loader, max_samples=args.train_samples, device=device
    )
    val_pairs = extractor.extract(
        val_loader, max_samples=args.val_samples, device=device
    )

    # --- Create student ---
    expert_d_ff = args.expert_d_ff if args.expert_d_ff is not None else d_ff // 8
    student = create_moe(
        moe_type=args.moe_type,
        d_model=d_model,
        d_ff=d_ff,
        num_experts=args.num_experts,
        top_k_peaks=args.top_k_peaks,
        expert_d_ff=expert_d_ff,
        max_active_experts=args.max_active_experts,
        num_shared_experts=args.num_shared_experts,
    )
    print(f"  MoE type: {args.moe_type}")
    print(f"  Expert d_ff: {expert_d_ff} (dense d_ff: {d_ff}, ratio: 1/{d_ff // expert_d_ff})")
    total_params = sum(p.numel() for p in student.parameters())
    print(f"  Student params: {total_params:,}")

    # --- Setup training ---
    train_distill_loader = DataLoader(
        train_pairs, batch_size=args.batch_size, shuffle=True
    )
    val_distill_loader = DataLoader(
        val_pairs, batch_size=args.batch_size, shuffle=False
    )

    total_steps = len(train_distill_loader) * args.max_epochs
    warmup_steps = int(total_steps * args.warmup_ratio)

    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.01)

    def warmup_cosine_schedule(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = LambdaLR(optimizer, lr_lambda=warmup_cosine_schedule)
    criterion = DistillationLoss(lambda_expert=0.01, lambda_peak=0.01, lambda_cosine=args.lambda_cosine)

    trainer = DistillationTrainer(
        student_layer=student,
        distill_criterion=criterion,
        optimizer=optimizer,
        device=device,
        max_grad_norm=args.max_grad_norm,
        scheduler=scheduler,
    )

    print(f"  Training: lr={args.lr}, grad_clip={args.max_grad_norm}, "
          f"warmup={warmup_steps}/{total_steps} steps")

    # --- Train ---
    history = trainer.train(
        train_dataloader=train_distill_loader,
        val_dataloader=val_distill_loader,
        num_epochs=args.max_epochs,
        save_dir=layer_save_dir,
        patience=args.patience,
        min_delta=args.min_delta,
    )

    actual_epochs = len(history["train_loss"])
    final_train = history["train_distill"][-1] if history["train_distill"] else float("nan")
    final_val = history["val_distill"][-1] if history["val_distill"] else float("nan")

    print(f"\n  Layer finished after {actual_epochs}/{args.max_epochs} epochs")

    # --- Cleanup ---
    del student, optimizer, scheduler, trainer
    del train_pairs, val_pairs, train_distill_loader, val_distill_loader
    if device == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    return final_train, final_val, actual_epochs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-layer MoE distillation (supports efr_moe / topk / expert_choice)"
    )

    # Model & data
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--cache_dir", type=str, required=True)
    parser.add_argument("--seq_len", type=int, default=128)
    parser.add_argument("--train_samples", type=int, default=2048)
    parser.add_argument("--val_samples", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=8)

    # Layer targeting
    parser.add_argument("--layer_idx", type=int, default=None,
                        help="Single layer index to distill (for SLURM array jobs)")
    parser.add_argument("--layer_name", type=str, default=None,
                        help="Single layer to distill (overrides skip_first/skip_last)")
    parser.add_argument("--skip_first", type=int, default=3,
                        help="Number of initial layers to keep dense")
    parser.add_argument("--skip_last", type=int, default=2,
                        help="Number of final layers to keep dense")

    # Training
    parser.add_argument("--max_epochs", type=int, default=30,
                        help="Maximum epochs per layer (early stopping may end sooner)")
    parser.add_argument("--patience", type=int, default=3,
                        help="Early stopping patience (epochs without improvement)")
    parser.add_argument("--min_delta", type=float, default=1e-3,
                        help="Minimum relative improvement ratio for early stopping")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--lambda_cosine", type=float, default=1.0,
                        help="Weight for cosine similarity loss (direction alignment)")

    # MoE mechanism selection（对比实验核心参数）
    parser.add_argument("--moe_type", type=str, default="efr_moe",
                        choices=MOE_TYPES,
                        help=(
                            "MoE routing mechanism: "
                            "'efr_moe' = EFR-MoE (energy-field routing, proposed), "
                            "'topk' = standard Top-K MoE (Mixtral style), "
                            "'expert_choice' = Expert Choice MoE (Zhou et al., 2022)"
                        ))
    parser.add_argument("--num_experts", type=int, default=16)
    parser.add_argument("--top_k_peaks", type=int, default=3,
                        help="EFR-MoE only: max peaks to detect")
    parser.add_argument("--expert_d_ff", type=int, default=None,
                        help="Each expert's intermediate dim (default: d_ff // 8)")
    parser.add_argument("--max_active_experts", type=int, default=8,
                        help="Activation budget: TopK k / EFR max_active / ExpertChoice capacity")
    parser.add_argument("--num_shared_experts", type=int, default=0,
                        help="EFR-MoE only: number of always-activated shared experts (0=disabled)")

    # Misc
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save_dir", type=str, default="./moe_checkpoints",
                        help="Root checkpoint dir; moe_type subdir is appended automatically")

    args = parser.parse_args()

    # 将 moe_type 嵌入实际存储路径，避免不同机制的 checkpoint 相互覆盖
    # 例：--save_dir ./moe_checkpoints --moe_type topk
    #   → 实际保存到 ./moe_checkpoints/topk/
    args.save_dir = os.path.join(args.save_dir, args.moe_type)
    os.makedirs(args.save_dir, exist_ok=True)

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    # ==========  Load teacher  ==========
    print(f"Loading tokenizer from {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    print(f"Loading teacher model from {args.model_path}")
    teacher = AutoModel.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device)
    teacher.eval()

    # Infer d_model / d_ff from config
    cfg = teacher.config
    d_model = getattr(cfg, "hidden_size", None) or getattr(cfg, "n_embd", None)
    d_ff = getattr(cfg, "intermediate_size", None) or getattr(cfg, "n_inner", None)
    if d_model is None or d_ff is None:
        raise ValueError("Cannot infer d_model/d_ff from teacher config.")
    print(f"  d_model={d_model}, d_ff={d_ff}")

    # ==========  Resolve target layers  ==========
    if args.layer_idx is not None:
        # 单层模式（用于 SLURM array 并行）
        target_layers = [f"layers.{args.layer_idx}.mlp"]
        print(f"\nSingle-layer mode: {target_layers[0]}")
    else:
        target_layers = resolve_target_layers(
            teacher, args.skip_first, args.skip_last, args.layer_name
        )
        print(f"\nTarget layers ({len(target_layers)}):")
        for name in target_layers:
            print(f"  - {name}")

    # ==========  Cache tokenized data (one-time)  ==========
    print("\nCaching C4 training data...")
    train_cached = cache_c4_data(
        tokenizer, "train", args.seq_len, args.train_samples, args.batch_size, args.cache_dir
    )
    print("Caching C4 validation data...")
    val_cached = cache_c4_data(
        tokenizer, "validation", args.seq_len, args.val_samples, args.batch_size, args.cache_dir
    )

    # Wrap as dict-yielding loaders (reusable for every layer)
    train_loader = cached_dataset_to_dict_loader(train_cached, args.batch_size, shuffle=False)
    val_loader = cached_dataset_to_dict_loader(val_cached, args.batch_size, shuffle=False)

    # ==========  Distill each layer  ==========
    results = {}

    for idx, layer_name in enumerate(target_layers, 1):
        print(f"\n{'='*70}")
        print(f"[{idx}/{len(target_layers)}] Distilling: {layer_name}")
        print(f"{'='*70}")

        train_loss, val_loss, actual_epochs = distill_one_layer(
            teacher=teacher,
            layer_name=layer_name,
            train_loader=train_loader,
            val_loader=val_loader,
            args=args,
            device=device,
            d_model=d_model,
            d_ff=d_ff,
        )
        results[layer_name] = {
            "train_distill": train_loss,
            "val_distill": val_loss,
            "epochs": actual_epochs,
        }

    # ==========  Summary  ==========
    print(f"\n{'='*70}")
    print("DISTILLATION SUMMARY")
    print(f"{'='*70}")
    print(f"{'Layer':<25} {'Train MSE':>12} {'Val MSE':>12} {'Epochs':>8}")
    print("-" * 60)
    for name, metrics in results.items():
        print(f"{name:<25} {metrics['train_distill']:>12.6f} "
              f"{metrics['val_distill']:>12.6f} {metrics['epochs']:>8}")
    print("-" * 60)
    print(f"MoE type: {args.moe_type}")
    print(f"Checkpoints saved to: {args.save_dir}/")
    print("Done.")


if __name__ == "__main__":
    main()
