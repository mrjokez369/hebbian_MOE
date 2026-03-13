#!/usr/bin/env python3
"""
Stage B: 模型组装 + 联合微调 + Expert 激活分析

1) 加载原始 DeepSeek-7B (teacher / base)
2) 用 Stage A 的 checkpoints 替换目标层 MLP → EFR-MoE
3) 联合微调：KL 散度蒸馏，冻结非 MoE 参数
4) 评估时记录详细的 Expert 激活信息
"""

import argparse
import gc
import json
import math
import os
import sys
from collections import defaultdict
from typing import Dict, List, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

from efr_moe import EFRMoE, EFRMoEWrapper
from model_surgery import ModelSurgeon


# ---------------------------------------------------------------------------
# Data helpers (reuse Stage A pattern)
# ---------------------------------------------------------------------------

def cache_c4_data(tokenizer, split, seq_len, max_samples, batch_size, cache_dir):
    """Stream C4 data and cache as TensorDataset."""
    from torch.utils.data import IterableDataset

    class _Stream(IterableDataset):
        def __iter__(self):
            ds = load_dataset("allenai/c4", "en", split=split,
                              streaming=True, cache_dir=cache_dir)
            count = 0
            for item in ds:
                text = item.get("text")
                if not text:
                    continue
                tokens = tokenizer(text, truncation=True, padding="max_length",
                                   max_length=seq_len, return_tensors="pt")
                yield tokens["input_ids"].squeeze(0), tokens["attention_mask"].squeeze(0)
                count += 1
                if count >= max_samples:
                    break

    loader = DataLoader(_Stream(), batch_size=batch_size)
    all_ids, all_mask = [], []
    collected = 0
    for ids, mask in loader:
        all_ids.append(ids)
        all_mask.append(mask)
        collected += ids.size(0)
        if collected >= max_samples:
            break

    ids_t = torch.cat(all_ids)[:max_samples]
    mask_t = torch.cat(all_mask)[:max_samples]
    print(f"  Cached {ids_t.size(0)} samples from C4 ({split})")
    return TensorDataset(ids_t, mask_t)


def make_loader(dataset, batch_size, shuffle=False):
    def _collate(batch):
        ids = torch.stack([b[0] for b in batch])
        mask = torch.stack([b[1] for b in batch])
        return {"input_ids": ids, "attention_mask": mask}
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=_collate)


# ---------------------------------------------------------------------------
# Model assembly
# ---------------------------------------------------------------------------

def assemble_model(
    base_model_path: str,
    checkpoint_dir: str,
    skip_first: int,
    skip_last: int,
    num_experts: int,
    top_k_peaks: int,
    device: str,
    expert_d_ff: int = None,
    max_active_experts: int = 8,
):
    """
    加载 base model，用 Stage A checkpoints 替换目标层 MLP → EFRMoEWrapper
    返回 (model, replaced_layer_names)
    """
    print(f"Loading base model from {base_model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        trust_remote_code=True,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    )

    cfg = model.config
    d_model = cfg.hidden_size
    d_ff = cfg.intermediate_size
    num_layers = cfg.num_hidden_layers
    print(f"  d_model={d_model}, d_ff={d_ff}, num_layers={num_layers}")

    # AutoModelForCausalLM 多一层 model. 前缀
    # 检查是否有 model.layers 属性来确定前缀
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        layer_prefix = "model.layers"
    elif hasattr(model, "layers"):
        layer_prefix = "layers"
    else:
        raise ValueError("Cannot determine layer prefix")

    surgeon = ModelSurgeon(model)
    replaced = []

    for i in range(skip_first, num_layers - skip_last):
        layer_name = f"{layer_prefix}.{i}.mlp"
        ckpt_dir = os.path.join(checkpoint_dir, f"layers_{i}_mlp")
        ckpt_path = os.path.join(ckpt_dir, "best_model.pt")

        if not os.path.exists(ckpt_path):
            print(f"  WARNING: checkpoint not found: {ckpt_path}, skipping layer {i}")
            continue

        # 创建 EFR-MoE 并加载权重
        _expert_d_ff = expert_d_ff if expert_d_ff is not None else d_ff // 8
        efr_moe = EFRMoE(
            d_model=d_model, d_ff=d_ff,
            num_experts=num_experts, top_k_peaks=top_k_peaks,
            expert_d_ff=_expert_d_ff,
            max_active_experts=max_active_experts,
        )
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        efr_moe.load_state_dict(ckpt["model_state_dict"])

        # 包装为模型兼容接口
        wrapper = EFRMoEWrapper(efr_moe)

        surgeon.replace_layer(layer_name, wrapper)
        replaced.append(layer_name)

    print(f"\nAssembled {len(replaced)}/{num_layers - skip_first - skip_last} layers")
    return model, replaced


# ---------------------------------------------------------------------------
# Joint fine-tuning (Stage B training)
# ---------------------------------------------------------------------------

def freeze_non_moe_params(model, moe_layer_names: List[str]):
    """冻结除 MoE 层外的所有参数"""
    # 先冻结全部
    for param in model.parameters():
        param.requires_grad = False

    # 解冻 MoE 层
    trainable_count = 0
    for name in moe_layer_names:
        parts = name.split(".")
        module = model
        for p in parts:
            module = module[int(p)] if p.isdigit() else getattr(module, p)
        for param in module.parameters():
            param.requires_grad = True
            trainable_count += param.numel()

    total = sum(p.numel() for p in model.parameters())
    print(f"  Trainable: {trainable_count:,} / {total:,} "
          f"({100 * trainable_count / total:.1f}%)")


def joint_finetune(
    student, teacher, train_loader, val_loader,
    moe_layer_names, args, device,
):
    """Stage B: KL 散度联合微调"""
    freeze_non_moe_params(student, moe_layer_names)

    student.to(device)
    teacher.to(device)
    teacher.eval()

    # 只优化 MoE 参数
    trainable_params = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.stage_b_lr, weight_decay=0.01)

    total_steps = len(train_loader) * args.stage_b_epochs
    warmup_steps = int(total_steps * 0.1)

    def lr_schedule(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = LambdaLR(optimizer, lr_lambda=lr_schedule)
    T = args.kl_temperature

    best_val_loss = float("inf")
    os.makedirs(args.stage_b_save_dir, exist_ok=True)

    for epoch in range(1, args.stage_b_epochs + 1):
        # --- Train ---
        student.train()
        epoch_loss = 0.0
        n_batches = 0

        for batch in tqdm(train_loader, desc=f"Stage B Epoch {epoch}/{args.stage_b_epochs}"):
            batch = {k: v.to(device) for k, v in batch.items()}

            with torch.no_grad():
                teacher_out = teacher(**batch)
                teacher_logits = teacher_out.logits.float()

            student_out = student(**batch)
            student_logits = student_out.logits.float()

            # KL(student || teacher) with temperature
            loss = F.kl_div(
                F.log_softmax(student_logits / T, dim=-1),
                F.softmax(teacher_logits / T, dim=-1),
                reduction="batchmean",
            ) * (T * T)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_train = epoch_loss / n_batches
        print(f"  Train KL loss: {avg_train:.6f}")

        # --- Validate ---
        student.eval()
        val_loss = 0.0
        n_val = 0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating"):
                batch = {k: v.to(device) for k, v in batch.items()}
                teacher_logits = teacher(**batch).logits.float()
                student_logits = student(**batch).logits.float()
                loss = F.kl_div(
                    F.log_softmax(student_logits / T, dim=-1),
                    F.softmax(teacher_logits / T, dim=-1),
                    reduction="batchmean",
                ) * (T * T)
                val_loss += loss.item()
                n_val += 1

        avg_val = val_loss / n_val
        print(f"  Val KL loss:   {avg_val:.6f}")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(student.state_dict(),
                       os.path.join(args.stage_b_save_dir, "stage_b_best.pt"))
            print(f"  Saved best (val_loss: {best_val_loss:.6f})")

    # 恢复 best
    student.load_state_dict(
        torch.load(os.path.join(args.stage_b_save_dir, "stage_b_best.pt"),
                   map_location=device, weights_only=False)
    )
    return student


# ---------------------------------------------------------------------------
# Activation analysis
# ---------------------------------------------------------------------------

class ActivationRecorder:
    """
    收集所有 EFRMoEWrapper 层在评估时的 Expert 激活统计
    """
    def __init__(self, model, moe_layer_names: List[str]):
        self.moe_layer_names = moe_layer_names
        self.wrappers: Dict[str, EFRMoEWrapper] = {}

        for name in moe_layer_names:
            parts = name.split(".")
            module = model
            for p in parts:
                module = module[int(p)] if p.isdigit() else getattr(module, p)
            assert isinstance(module, EFRMoEWrapper), \
                f"{name} is {type(module)}, expected EFRMoEWrapper"
            self.wrappers[name] = module

        # 累积统计
        self.stats: Dict[str, dict] = {
            name: {
                "expert_usage_count": None,   # (num_experts,) 各 expert 被激活次数
                "peak_radius_sum": 0.0,
                "peak_curvature_sum": 0.0,
                "experts_per_peak_sum": 0.0,
                "num_peaks_total": 0,
                "sample_count": 0,
            }
            for name in moe_layer_names
        }

    def enable(self):
        for w in self.wrappers.values():
            w.enable_recording()

    def disable(self):
        for w in self.wrappers.values():
            w.disable_recording()

    def collect(self):
        """每个 forward batch 之后调用，收集本次激活信息"""
        for name, wrapper in self.wrappers.items():
            dbg = wrapper.last_debug_info
            if dbg is None:
                continue

            s = self.stats[name]
            batch_size = dbg["peak_indices"].size(0)
            num_experts = dbg["peak_weights"].size(-1)

            # Expert 使用频率：weight > 0.01 的 expert 计为激活
            # peak_weights: (batch, num_peaks, num_experts)
            active_mask = (dbg["peak_weights"] > 0.01).any(dim=1)  # (batch, num_experts)
            usage = active_mask.float().sum(dim=0).cpu()  # (num_experts,)
            if s["expert_usage_count"] is None:
                s["expert_usage_count"] = torch.zeros(num_experts)
            s["expert_usage_count"] += usage

            # 峰半径、曲率、每峰 expert 数
            s["peak_radius_sum"] += dbg["peak_radii"].mean().item() * batch_size
            s["peak_curvature_sum"] += dbg["peak_curvatures"].mean().item() * batch_size
            s["experts_per_peak_sum"] += dbg["experts_per_peak"].mean().item() * batch_size
            s["num_peaks_total"] += dbg["peak_indices"].numel()
            s["sample_count"] += batch_size

    def summarize(self) -> Dict[str, dict]:
        """返回所有层的汇总统计"""
        summary = {}
        for name, s in self.stats.items():
            n = max(s["sample_count"], 1)
            layer_summary = {
                "avg_peak_radius": s["peak_radius_sum"] / n,
                "avg_peak_curvature": s["peak_curvature_sum"] / n,
                "avg_experts_per_peak": s["experts_per_peak_sum"] / n,
                "total_samples": s["sample_count"],
            }
            if s["expert_usage_count"] is not None:
                usage = s["expert_usage_count"]
                total = usage.sum().item()
                layer_summary["expert_usage_freq"] = (usage / max(total, 1)).tolist()
                layer_summary["expert_usage_count"] = usage.int().tolist()
            summary[name] = layer_summary
        return summary


def evaluate_with_activation_analysis(
    model, val_loader, recorder: ActivationRecorder, device: str,
) -> Dict:
    """评估模型并记录 Expert 激活信息"""
    model.eval()
    recorder.enable()

    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Eval + activation analysis"):
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch["input_ids"].clone()

            outputs = model(**batch, labels=labels)
            total_loss += outputs.loss.item()
            n_batches += 1

            recorder.collect()

    recorder.disable()

    avg_loss = total_loss / max(n_batches, 1)
    perplexity = math.exp(min(avg_loss, 20))

    activation_summary = recorder.summarize()

    return {
        "val_loss": avg_loss,
        "perplexity": perplexity,
        "activation_analysis": activation_summary,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Stage B: assembly + joint fine-tuning")

    # Model & checkpoints
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to base DeepSeek-LLM-7B model")
    parser.add_argument("--checkpoint_dir", type=str, default="./efr_moe_checkpoints",
                        help="Stage A checkpoint directory")
    parser.add_argument("--cache_dir", type=str, required=True)

    # Layer config
    parser.add_argument("--skip_first", type=int, default=3)
    parser.add_argument("--skip_last", type=int, default=2)
    parser.add_argument("--num_experts", type=int, default=16)
    parser.add_argument("--top_k_peaks", type=int, default=3)
    parser.add_argument("--expert_d_ff", type=int, default=None,
                        help="Each expert's intermediate dim (default: d_ff // 8)")
    parser.add_argument("--max_active_experts", type=int, default=8,
                        help="Max total experts activated per token across all peaks")

    # Data
    parser.add_argument("--seq_len", type=int, default=128)
    parser.add_argument("--train_samples", type=int, default=10000)
    parser.add_argument("--val_samples", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=4)

    # Stage B training
    parser.add_argument("--stage_b_epochs", type=int, default=3)
    parser.add_argument("--stage_b_lr", type=float, default=1e-5)
    parser.add_argument("--kl_temperature", type=float, default=2.0)
    parser.add_argument("--stage_b_save_dir", type=str, default="./stage_b_checkpoints")

    # Mode
    parser.add_argument("--skip_finetune", action="store_true",
                        help="Skip fine-tuning, only do assembly + activation analysis")

    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output_json", type=str, default="./stage_b_results.json",
                        help="Path to save activation analysis results")

    args = parser.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    # ==========  1. Assemble model  ==========
    print("=" * 70)
    print("Stage B Step 1: Model Assembly")
    print("=" * 70)

    student, moe_layer_names = assemble_model(
        base_model_path=args.model_path,
        checkpoint_dir=args.checkpoint_dir,
        skip_first=args.skip_first,
        skip_last=args.skip_last,
        num_experts=args.num_experts,
        top_k_peaks=args.top_k_peaks,
        device=device,
        expert_d_ff=args.expert_d_ff,
        max_active_experts=args.max_active_experts,
    )

    if not moe_layer_names:
        print("ERROR: No layers were assembled. Check checkpoint_dir.")
        return

    # ==========  2. Cache data  ==========
    print("\n" + "=" * 70)
    print("Stage B Step 2: Caching data")
    print("=" * 70)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    print("Caching training data...")
    train_ds = cache_c4_data(
        tokenizer, "train", args.seq_len, args.train_samples,
        args.batch_size, args.cache_dir,
    )
    print("Caching validation data...")
    val_ds = cache_c4_data(
        tokenizer, "validation", args.seq_len, args.val_samples,
        args.batch_size, args.cache_dir,
    )

    train_loader = make_loader(train_ds, args.batch_size, shuffle=True)
    val_loader = make_loader(val_ds, args.batch_size, shuffle=False)

    # ==========  3. Joint fine-tuning  ==========
    if not args.skip_finetune:
        print("\n" + "=" * 70)
        print("Stage B Step 3: Joint Fine-Tuning (KL Divergence)")
        print("=" * 70)

        print("Loading teacher for KL distillation...")
        teacher = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            trust_remote_code=True,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        )

        student = joint_finetune(
            student, teacher, train_loader, val_loader,
            moe_layer_names, args, device,
        )

        # 释放 teacher
        del teacher
        if device == "cuda":
            torch.cuda.empty_cache()
        gc.collect()
    else:
        print("\n  Skipping fine-tuning (--skip_finetune)")
        student.to(device)

    # ==========  4. Activation analysis  ==========
    print("\n" + "=" * 70)
    print("Stage B Step 4: Activation Analysis")
    print("=" * 70)

    recorder = ActivationRecorder(student, moe_layer_names)
    results = evaluate_with_activation_analysis(
        student, val_loader, recorder, device
    )

    # 打印摘要
    print(f"\n  Val Loss:   {results['val_loss']:.4f}")
    print(f"  Perplexity: {results['perplexity']:.2f}")

    print(f"\n{'Layer':<30} {'Avg Radius':>12} {'Avg Curvature':>14} "
          f"{'Experts/Peak':>14}")
    print("-" * 72)
    for name, info in results["activation_analysis"].items():
        # 简化层名用于打印
        short = name.split(".")[-2] if "." in name else name
        print(f"{name:<30} {info['avg_peak_radius']:>12.4f} "
              f"{info['avg_peak_curvature']:>14.4f} "
              f"{info['avg_experts_per_peak']:>14.2f}")

    # Expert usage per layer
    print(f"\nExpert Usage Frequency (per layer):")
    for name, info in results["activation_analysis"].items():
        freq = info.get("expert_usage_freq", [])
        if freq:
            top3 = sorted(enumerate(freq), key=lambda x: -x[1])[:3]
            top3_str = ", ".join(f"E{i}:{f:.2%}" for i, f in top3)
            print(f"  {name}: top3=[{top3_str}]")

    # 保存完整结果
    os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nFull results saved to {args.output_json}")

    # ==========  5. Save assembled model  ==========
    save_dir = os.path.join(args.stage_b_save_dir, "assembled_model")
    os.makedirs(save_dir, exist_ok=True)
    torch.save(student.state_dict(), os.path.join(save_dir, "pytorch_model.pt"))

    assembly_config = {
        "base_model": args.model_path,
        "replaced_layers": moe_layer_names,
        "num_experts": args.num_experts,
        "top_k_peaks": args.top_k_peaks,
        "expert_d_ff": args.expert_d_ff,
        "max_active_experts": args.max_active_experts,
        "skip_first": args.skip_first,
        "skip_last": args.skip_last,
        "stage_b_finetuned": not args.skip_finetune,
    }
    with open(os.path.join(save_dir, "assembly_config.json"), "w") as f:
        json.dump(assembly_config, f, indent=2)

    print(f"\nAssembled model saved to {save_dir}/")
    print("Stage B complete.")


if __name__ == "__main__":
    main()
