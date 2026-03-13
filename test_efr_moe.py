"""
快速测试脚本

验证所有EFR-MoE组件是否正常工作
"""

import torch
import torch.nn as nn
import sys

def test_component(name, test_func):
    """测试组件包装器"""
    print(f"\n{'='*60}")
    print(f"Testing {name}...")
    print('='*60)
    try:
        test_func()
        print(f"✓ {name} test PASSED")
        return True
    except Exception as e:
        print(f"✗ {name} test FAILED")
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_efr_moe():
    """测试核心EFR-MoE模块"""
    from efr_moe import EFRMoE, DistillationLoss

    # 创建模型
    model = EFRMoE(
        d_model=256,
        d_ff=1024,
        num_experts=8,
        top_k_peaks=2
    )

    # 测试forward
    x = torch.randn(4, 256)
    output, debug = model(x, return_debug_info=True)

    assert output.shape == x.shape, f"Output shape mismatch: {output.shape} vs {x.shape}"
    assert 'energy_field' in debug, "Missing energy_field in debug info"
    assert 'peak_indices' in debug, "Missing peak_indices in debug info"

    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Avg active peaks: {debug['num_active_peaks']:.2f}")

    # 测试蒸馏损失
    criterion = DistillationLoss()
    teacher_output = torch.randn_like(output)
    loss, loss_dict = criterion(
        output, teacher_output,
        debug['peak_weights'],
        debug['aggregation_weights']
    )

    assert loss.item() > 0, "Loss should be positive"
    print(f"  Distillation loss: {loss.item():.4f}")


def test_gaussian_smoother():
    """测试高斯平滑器"""
    from efr_moe import GaussianSmoother

    smoother = GaussianSmoother(sigma=1.0, kernel_size=5)

    u = torch.randn(4, 16)  # (batch, num_experts)
    u_smooth = smoother(u)

    assert u_smooth.shape == u.shape, "Shape mismatch after smoothing"

    # 检查平滑效果：方差应该减小
    var_before = u.var(dim=1).mean()
    var_after = u_smooth.var(dim=1).mean()

    print(f"  Variance before: {var_before:.4f}")
    print(f"  Variance after: {var_after:.4f}")
    print(f"  Smoothing effect: {(var_before - var_after) / var_before * 100:.1f}% reduction")


def test_peak_detector():
    """测试峰检测器"""
    from efr_moe import PeakDetector

    detector = PeakDetector(alpha=10.0, T_p=1.0, top_k_peaks=3)

    # 创建一个有明显峰的能量场
    u_smooth = torch.zeros(4, 16)
    u_smooth[0, 5] = 2.0   # 峰1
    u_smooth[0, 10] = 1.5  # 峰2
    u_smooth[1, 3] = 1.0   # 另一个样本的峰

    peak_indices, peak_scores, pi = detector(u_smooth)

    assert peak_indices.shape == (4, 3), f"Peak indices shape mismatch: {peak_indices.shape}"
    assert peak_scores.shape == (4, 3), f"Peak scores shape mismatch: {peak_scores.shape}"

    print(f"  Peak indices (sample 0): {peak_indices[0].tolist()}")
    print(f"  Peak scores (sample 0): {peak_scores[0].tolist()}")


def test_curvature_estimator():
    """测试曲率估计器"""
    from efr_moe import CurvatureEstimator

    estimator = CurvatureEstimator(r_min=0.5, r_max=3.0)

    # 尖峰：高曲率
    u_sharp = torch.zeros(1, 16)
    u_sharp[0, 8] = 2.0
    u_sharp[0, 7] = 0.5
    u_sharp[0, 9] = 0.5

    # 平峰：低曲率
    u_flat = torch.zeros(1, 16)
    u_flat[0, 6:11] = 1.0

    radius_sharp = estimator(u_sharp)
    radius_flat = estimator(u_flat)

    print(f"  Sharp peak radius at pos 8: {radius_sharp[0, 8]:.3f}")
    print(f"  Flat peak radius at pos 8: {radius_flat[0, 8]:.3f}")
    print(f"  Radius ratio (flat/sharp): {radius_flat[0, 8] / radius_sharp[0, 8]:.2f}")

    # 平峰半径应该大于尖峰
    assert radius_flat[0, 8] > radius_sharp[0, 8], "Flat peak should have larger radius"


def test_peak_attention():
    """测试峰级注意力"""
    from efr_moe import PeakLevelAttention

    attention = PeakLevelAttention(d_model=256, num_heads=4)

    peak_tokens = torch.randn(4, 3, 256)  # (batch, num_peaks, d_model)
    attended = attention(peak_tokens)

    assert attended.shape == peak_tokens.shape, "Attention output shape mismatch"

    print(f"  Input shape: {peak_tokens.shape}")
    print(f"  Output shape: {attended.shape}")

    # 检查是否有实际变化
    diff = (attended - peak_tokens).abs().mean()
    print(f"  Mean absolute difference: {diff:.4f}")


def test_distillation_trainer():
    """测试蒸馏训练器"""
    from efr_moe import EFRMoE, DistillationLoss
    from distillation_trainer import LayerOutputDataset, DistillationTrainer
    import torch.optim as optim
    from torch.utils.data import DataLoader

    # 创建模拟数据
    inputs = [torch.randn(8, 256) for _ in range(20)]
    outputs = [torch.randn(8, 256) for _ in range(20)]

    dataset = LayerOutputDataset(inputs, outputs)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True)

    # 创建student和trainer
    student = EFRMoE(d_model=256, d_ff=1024, num_experts=8, top_k_peaks=2)
    criterion = DistillationLoss(lambda_expert=0.01, lambda_peak=0.01)
    optimizer = optim.Adam(student.parameters(), lr=1e-3)

    trainer = DistillationTrainer(
        student_layer=student,
        distill_criterion=criterion,
        optimizer=optimizer,
        device='cpu'
    )

    # 训练一个epoch
    losses = trainer.train_epoch(dataloader, epoch=1)

    print(f"  Epoch losses: {losses}")

    assert 'total' in losses, "Missing total loss"
    assert losses['total'] > 0, "Loss should be positive"


def test_model_surgery():
    """测试模型手术工具"""
    from model_surgery import ModelSurgeon, LayerIdentifier
    from efr_moe import EFRMoE

    # 创建简单模型
    class SimpleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Sequential(
                nn.Linear(256, 1024),
                nn.GELU(),
                nn.Linear(1024, 256)
            )

        def forward(self, x):
            return self.mlp(x)

    model = SimpleModel()

    # 识别FFN层
    ffn_layers = LayerIdentifier.find_ffn_layers(model)
    print(f"  Found {len(ffn_layers)} FFN layers")

    # 创建surgeon
    surgeon = ModelSurgeon(model)

    # 创建EFR-MoE替换层
    efr_moe = EFRMoE(d_model=256, d_ff=1024, num_experts=8, top_k_peaks=2)

    # 替换
    surgeon.replace_layer('mlp', efr_moe)

    # 测试forward
    x = torch.randn(4, 256)
    output = model(x)

    assert output.shape == x.shape, "Output shape mismatch after replacement"
    print(f"  Replaced layer forward pass successful")


def test_visualization():
    """测试可视化工具"""
    from efr_moe import EFRMoE
    from visualize_efr_moe import visualize_energy_field
    import os

    model = EFRMoE(d_model=256, d_ff=1024, num_experts=16, top_k_peaks=3)
    x = torch.randn(4, 256)

    # 测试可视化（保存到临时文件）
    temp_file = 'test_visualization.png'

    visualize_energy_field(
        model, x, sample_idx=0,
        save_path=temp_file,
        title='Test Visualization'
    )

    assert os.path.exists(temp_file), "Visualization file not created"

    # 清理
    os.remove(temp_file)

    print(f"  Visualization generated and saved successfully")


def main():
    """运行所有测试"""
    print("\n" + "="*60)
    print("EFR-MoE Component Tests")
    print("="*60)

    tests = [
        ("Core EFR-MoE Module", test_efr_moe),
        ("Gaussian Smoother", test_gaussian_smoother),
        ("Peak Detector", test_peak_detector),
        ("Curvature Estimator", test_curvature_estimator),
        ("Peak-Level Attention", test_peak_attention),
        ("Distillation Trainer", test_distillation_trainer),
        ("Model Surgery", test_model_surgery),
        ("Visualization", test_visualization),
    ]

    results = []
    for name, test_func in tests:
        results.append(test_component(name, test_func))

    # 总结
    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)

    passed = sum(results)
    total = len(results)

    for i, (name, _) in enumerate(tests):
        status = "✓ PASS" if results[i] else "✗ FAIL"
        print(f"{status} - {name}")

    print("\n" + "-"*60)
    print(f"Total: {passed}/{total} tests passed")

    if passed == total:
        print("\n🎉 All tests passed! EFR-MoE is ready to use.")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Please check the errors above.")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
