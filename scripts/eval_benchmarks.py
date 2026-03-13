#!/usr/bin/env python3
"""
Benchmark 评估脚本

使用 lm-evaluation-harness 评估组装后的 EFR-MoE 模型，
同时评估原始 teacher 作为基线对比。

依赖: pip install lm-eval

用法:
  # 评估 EFR-MoE 模型
  python scripts/eval_benchmarks.py --model_path ./stage_b_checkpoints/assembled_model

  # 同时评估 teacher 基线
  python scripts/eval_benchmarks.py --model_path ./stage_b_checkpoints/assembled_model --baseline_path ./model/deepseek-llm-7b-base

  # 只评估特定 benchmark
  python scripts/eval_benchmarks.py --model_path ... --tasks mmlu,hellaswag
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from efr_moe import EFRMoE, EFRMoEWrapper


# ---------------------------------------------------------------------------
# Model loading (handles custom EFR-MoE layers)
# ---------------------------------------------------------------------------

def load_efr_moe_model(model_path: str, assembly_config_path: str, device: str = "cuda"):
    """
    加载组装后的 EFR-MoE 模型

    Steps:
    1. 从 base model 创建模型结构
    2. 替换目标层为 EFRMoEWrapper
    3. 加载 Stage B fine-tuned weights
    """
    # 读取组装配置
    with open(assembly_config_path) as f:
        config = json.load(f)

    base_model_path = config["base_model"]
    replaced_layers = config["replaced_layers"]
    num_experts = config["num_experts"]
    top_k_peaks = config["top_k_peaks"]
    expert_d_ff = config.get("expert_d_ff", None)
    max_active_experts = config.get("max_active_experts", 8)

    print(f"Loading base model structure from {base_model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        trust_remote_code=True,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    )

    cfg = model.config
    d_model = cfg.hidden_size
    d_ff = cfg.intermediate_size
    _expert_d_ff = expert_d_ff if expert_d_ff is not None else d_ff // 8

    # 替换目标层为 EFRMoEWrapper（先创建空结构）
    from model_surgery import ModelSurgeon
    surgeon = ModelSurgeon(model)

    for layer_name in replaced_layers:
        efr_moe = EFRMoE(
            d_model=d_model, d_ff=d_ff,
            num_experts=num_experts, top_k_peaks=top_k_peaks,
            expert_d_ff=_expert_d_ff,
            max_active_experts=max_active_experts,
        )
        wrapper = EFRMoEWrapper(efr_moe)
        surgeon.set_layer_by_name(layer_name, wrapper)

    # 加载 Stage B 权重
    weights_path = os.path.join(model_path, "pytorch_model.pt")
    print(f"Loading weights from {weights_path}")
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state_dict, strict=True)

    model.eval()
    print(f"Model loaded: {len(replaced_layers)} EFR-MoE layers")
    return model


def run_lm_eval(model_path, tasks, output_dir, is_efr_moe=False, assembly_config=None,
                batch_size="auto", device="cuda"):
    """
    运行 lm-evaluation-harness

    对于标准 HuggingFace 模型，直接用 hf backend。
    对于自定义 EFR-MoE 模型，用 Python API 加载后评估。
    """
    try:
        import lm_eval
        from lm_eval.models.huggingface import HFLM
    except ImportError:
        print("ERROR: lm-eval not installed. Run: pip install lm-eval")
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)

    if is_efr_moe and assembly_config:
        # 自定义模型：通过 Python API 加载
        print(f"\nLoading EFR-MoE model for evaluation...")
        model = load_efr_moe_model(model_path, assembly_config, device)
        tokenizer = AutoTokenizer.from_pretrained(
            json.load(open(assembly_config))["base_model"],
            trust_remote_code=True,
        )

        lm = HFLM(
            pretrained=model,
            tokenizer=tokenizer,
            batch_size=batch_size if batch_size != "auto" else 8,
            device=device,
        )
    else:
        # 标准 HuggingFace 模型
        print(f"\nLoading standard HF model: {model_path}")
        lm = HFLM(
            pretrained=model_path,
            trust_remote_code=True,
            batch_size=batch_size if batch_size != "auto" else 8,
            dtype="float16" if device == "cuda" else "float32",
            device=device,
        )

    # 运行评估
    task_list = [t.strip() for t in tasks.split(",")]
    print(f"\nRunning benchmarks: {task_list}")

    results = lm_eval.simple_evaluate(
        model=lm,
        tasks=task_list,
        batch_size=batch_size if batch_size != "auto" else None,
    )

    return results


def print_results_table(results, label=""):
    """格式化打印评估结果"""
    if label:
        print(f"\n{'='*60}")
        print(f"  {label}")
        print(f"{'='*60}")

    if "results" not in results:
        print("  No results found.")
        return

    print(f"  {'Task':<25} {'Metric':<20} {'Score':>10}")
    print(f"  {'-'*55}")

    for task_name, task_results in results["results"].items():
        for metric, value in task_results.items():
            if metric.startswith("alias"):
                continue
            if isinstance(value, (int, float)):
                print(f"  {task_name:<25} {metric:<20} {value:>10.4f}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark evaluation for EFR-MoE")

    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to assembled EFR-MoE model directory")
    parser.add_argument("--baseline_path", type=str, default=None,
                        help="Path to baseline (teacher) model for comparison")
    parser.add_argument("--tasks", type=str,
                        default="mmlu,hellaswag,arc_challenge,winogrande,gsm8k",
                        help="Comma-separated benchmark tasks")
    parser.add_argument("--batch_size", type=str, default="8")
    parser.add_argument("--output_dir", type=str, default="./evaluation_results")
    parser.add_argument("--device", type=str, default="cuda")

    args = parser.parse_args()

    # 检测是否为 EFR-MoE 模型
    assembly_config = os.path.join(args.model_path, "assembly_config.json")
    is_efr_moe = os.path.exists(assembly_config)

    # ========== 评估 EFR-MoE 模型 ==========
    print("=" * 60)
    print("Evaluating EFR-MoE model")
    print("=" * 60)

    efr_results = run_lm_eval(
        model_path=args.model_path,
        tasks=args.tasks,
        output_dir=args.output_dir,
        is_efr_moe=is_efr_moe,
        assembly_config=assembly_config if is_efr_moe else None,
        batch_size=args.batch_size,
        device=args.device,
    )

    print_results_table(efr_results, label="EFR-MoE Results")

    # 保存结果
    efr_output = os.path.join(args.output_dir, "efr_moe_results.json")
    with open(efr_output, "w") as f:
        json.dump(efr_results.get("results", {}), f, indent=2, default=str)
    print(f"\nSaved to {efr_output}")

    # ========== 评估 Baseline（可选）==========
    baseline_results = None
    if args.baseline_path:
        print("\n" + "=" * 60)
        print("Evaluating Baseline (Teacher) model")
        print("=" * 60)

        baseline_results = run_lm_eval(
            model_path=args.baseline_path,
            tasks=args.tasks,
            output_dir=args.output_dir,
            is_efr_moe=False,
            batch_size=args.batch_size,
            device=args.device,
        )

        print_results_table(baseline_results, label="Baseline Results")

        baseline_output = os.path.join(args.output_dir, "baseline_results.json")
        with open(baseline_output, "w") as f:
            json.dump(baseline_results.get("results", {}), f, indent=2, default=str)
        print(f"\nSaved to {baseline_output}")

    # ========== 对比表 ==========
    if baseline_results:
        print("\n" + "=" * 60)
        print("  Comparison: EFR-MoE vs Baseline")
        print("=" * 60)
        print(f"  {'Task':<25} {'Baseline':>10} {'EFR-MoE':>10} {'Delta':>10} {'Retain%':>10}")
        print(f"  {'-'*65}")

        efr_r = efr_results.get("results", {})
        bas_r = baseline_results.get("results", {})

        for task in efr_r:
            if task not in bas_r:
                continue
            # 取主要 accuracy 指标
            for metric in ["acc,none", "acc_norm,none", "exact_match,strict-match"]:
                if metric in efr_r[task] and metric in bas_r[task]:
                    e = efr_r[task][metric]
                    b = bas_r[task][metric]
                    if isinstance(e, (int, float)) and isinstance(b, (int, float)) and b > 0:
                        delta = e - b
                        retain = 100 * e / b
                        print(f"  {task:<25} {b:>10.4f} {e:>10.4f} "
                              f"{delta:>+10.4f} {retain:>9.1f}%")
                    break

    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()
