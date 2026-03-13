"""
模型层级替换工具

用于加载预训练模型（如DeepSeek）并替换指定层为训练好的EFR-MoE层
"""

import torch
import torch.nn as nn
from typing import Optional, List, Dict, Union, Tuple
import os
import json

from efr_moe import EFRMoE


class ModelSurgeon:
    """
    模型手术工具：替换模型中的指定层
    """
    def __init__(self, model: nn.Module):
        self.model = model
        self.layer_mapping = {}  # 记录原始层名 -> EFR-MoE层

    def get_layer_by_name(self, name: str) -> nn.Module:
        """根据名称获取层"""
        parts = name.split('.')
        module = self.model

        for part in parts:
            if part.isdigit():
                module = module[int(part)]
            else:
                module = getattr(module, part)

        return module

    def set_layer_by_name(self, name: str, new_layer: nn.Module):
        """根据名称设置层"""
        parts = name.split('.')
        module = self.model

        # 导航到父模块
        for part in parts[:-1]:
            if part.isdigit():
                module = module[int(part)]
            else:
                module = getattr(module, part)

        # 设置新层
        final_part = parts[-1]
        if final_part.isdigit():
            module[int(final_part)] = new_layer
        else:
            setattr(module, final_part, new_layer)

    def replace_layer(
        self,
        layer_name: str,
        new_layer: nn.Module,
        freeze_other_layers: bool = False
    ):
        """
        替换指定层

        Args:
            layer_name: 层的名称（如'model.layers.0.mlp'）
            new_layer: 新的层（EFR-MoE）
            freeze_other_layers: 是否冻结其他层
        """
        # 记录原始层
        original_layer = self.get_layer_by_name(layer_name)
        self.layer_mapping[layer_name] = {
            'original': original_layer,
            'new': new_layer
        }

        # 替换
        self.set_layer_by_name(layer_name, new_layer)

        print(f"✓ Replaced {layer_name}")
        print(f"  Original: {original_layer.__class__.__name__}")
        print(f"  New: {new_layer.__class__.__name__}")

        # 可选：冻结其他层
        if freeze_other_layers:
            self.freeze_except(layer_name)

    def replace_multiple_layers(
        self,
        layer_names: List[str],
        new_layers: List[nn.Module],
        freeze_other_layers: bool = False
    ):
        """批量替换多个层"""
        assert len(layer_names) == len(new_layers)

        for name, layer in zip(layer_names, new_layers):
            self.replace_layer(name, layer, freeze_other_layers=False)

        if freeze_other_layers:
            self.freeze_except(layer_names)

    def freeze_except(self, layer_names: Union[str, List[str]]):
        """冻结除指定层外的所有参数"""
        if isinstance(layer_names, str):
            layer_names = [layer_names]

        # 冻结所有参数
        for param in self.model.parameters():
            param.requires_grad = False

        # 解冻指定层
        for name in layer_names:
            layer = self.get_layer_by_name(name)
            for param in layer.parameters():
                param.requires_grad = True

        print(f"✓ Froze all parameters except: {layer_names}")

    def unfreeze_all(self):
        """解冻所有参数"""
        for param in self.model.parameters():
            param.requires_grad = True

    def save_replaced_model(
        self,
        save_dir: str,
        config: Optional[Dict] = None
    ):
        """
        保存替换后的模型

        Args:
            save_dir: 保存目录
            config: 额外的配置信息
        """
        os.makedirs(save_dir, exist_ok=True)

        # 保存模型权重
        model_path = os.path.join(save_dir, 'pytorch_model.pt')
        torch.save(self.model.state_dict(), model_path)
        print(f"✓ Saved model to {model_path}")

        # 保存配置
        config_dict = {
            'replaced_layers': list(self.layer_mapping.keys()),
            'custom_config': config or {}
        }

        config_path = os.path.join(save_dir, 'replacement_config.json')
        with open(config_path, 'w') as f:
            json.dump(config_dict, f, indent=2)
        print(f"✓ Saved config to {config_path}")

    def load_replaced_model(
        self,
        load_dir: str,
        strict: bool = True
    ):
        """
        加载替换后的模型

        Args:
            load_dir: 加载目录
            strict: 是否严格匹配权重
        """
        model_path = os.path.join(load_dir, 'pytorch_model.pt')

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found at {model_path}")

        state_dict = torch.load(model_path, map_location='cpu', weights_only=True)
        self.model.load_state_dict(state_dict, strict=strict)

        print(f"✓ Loaded model from {model_path}")

        # 加载配置
        config_path = os.path.join(load_dir, 'replacement_config.json')
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = json.load(f)
            print(f"✓ Loaded config from {config_path}")
            print(f"  Replaced layers: {config['replaced_layers']}")

            return config

        return None


class LayerIdentifier:
    """
    层识别工具：自动识别模型中的FFN/MLP层
    """
    @staticmethod
    def find_ffn_layers(
        model: nn.Module,
        name_patterns: Optional[List[str]] = None
    ) -> List[Tuple[str, nn.Module]]:
        """
        查找模型中的FFN/MLP层

        Args:
            model: 模型
            name_patterns: 名称模式列表（如['mlp', 'ffn', 'feed_forward']）
        Returns:
            layers: [(layer_name, layer_module), ...]
        """
        if name_patterns is None:
            name_patterns = ['mlp', 'ffn', 'feed_forward', 'fc']

        ffn_layers = []

        for name, module in model.named_modules():
            # 检查名称是否包含FFN相关关键词
            name_lower = name.lower()
            if any(pattern in name_lower for pattern in name_patterns):
                # 确保是一个模块而非单个Linear层
                if isinstance(module, nn.Module) and not isinstance(module, nn.Linear):
                    ffn_layers.append((name, module))

        return ffn_layers

    @staticmethod
    def find_moe_layers(model: nn.Module) -> List[Tuple[str, nn.Module]]:
        """查找模型中的MoE层"""
        moe_layers = []

        for name, module in model.named_modules():
            name_lower = name.lower()
            # 常见的MoE层名称
            if 'moe' in name_lower or 'expert' in name_lower:
                if isinstance(module, nn.Module) and not isinstance(module, nn.Linear):
                    moe_layers.append((name, module))

        return moe_layers

    @staticmethod
    def print_model_structure(
        model: nn.Module,
        max_depth: int = 3,
        show_params: bool = True
    ):
        """
        打印模型结构，帮助识别层

        Args:
            model: 模型
            max_depth: 最大显示深度
            show_params: 是否显示参数数量
        """
        print("Model Structure:")
        print("=" * 80)

        for name, module in model.named_modules():
            depth = name.count('.')
            if depth > max_depth:
                continue

            indent = "  " * depth
            module_type = module.__class__.__name__

            info = f"{indent}({name}): {module_type}"

            if show_params:
                num_params = sum(p.numel() for p in module.parameters() if p.requires_grad)
                if num_params > 0:
                    info += f" [{num_params:,} params]"

            print(info)

        print("=" * 80)


def load_huggingface_model(
    model_name: str,
    device: str = 'cpu',
    **kwargs
):
    """
    加载HuggingFace模型

    Args:
        model_name: 模型名称（如'deepseek-ai/deepseek-moe-16b-base'）
        device: 设备
        **kwargs: 传递给from_pretrained的额外参数
    Returns:
        model, tokenizer
    """
    try:
        from transformers import AutoModel, AutoTokenizer
    except ImportError:
        raise ImportError("Please install transformers: pip install transformers")

    print(f"Loading model: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
    model = AutoModel.from_pretrained(model_name, **kwargs)

    model.to(device)

    print(f"✓ Model loaded successfully")
    print(f"  Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    return model, tokenizer


if __name__ == "__main__":
    print("Testing Model Surgery Tools...")

    # 创建一个简单的测试模型
    class SimpleTransformerBlock(nn.Module):
        def __init__(self, d_model, d_ff):
            super().__init__()
            self.attention = nn.MultiheadAttention(d_model, num_heads=8, batch_first=True)
            self.mlp = nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.GELU(),
                nn.Linear(d_ff, d_model)
            )
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)

        def forward(self, x):
            x = x + self.attention(self.norm1(x), self.norm1(x), self.norm1(x))[0]
            x = x + self.mlp(self.norm2(x))
            return x

    class SimpleTransformer(nn.Module):
        def __init__(self, num_layers=4, d_model=512, d_ff=2048):
            super().__init__()
            self.layers = nn.ModuleList([
                SimpleTransformerBlock(d_model, d_ff)
                for _ in range(num_layers)
            ])

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    # 创建模型
    model = SimpleTransformer(num_layers=4, d_model=512, d_ff=2048)

    # 使用LayerIdentifier查找FFN层
    print("\n--- Finding FFN Layers ---")
    ffn_layers = LayerIdentifier.find_ffn_layers(model)

    print(f"Found {len(ffn_layers)} FFN layers:")
    for name, layer in ffn_layers:
        print(f"  - {name}: {layer.__class__.__name__}")

    # 使用ModelSurgeon替换一层
    print("\n--- Replacing Layer ---")
    surgeon = ModelSurgeon(model)

    # 创建EFR-MoE层
    efr_moe = EFRMoE(
        d_model=512,
        d_ff=2048,
        num_experts=8,
        top_k_peaks=2
    )

    # 替换第一个MLP层
    layer_to_replace = 'layers.0.mlp'
    surgeon.replace_layer(layer_to_replace, efr_moe)

    # 测试前向传播
    print("\n--- Testing Forward Pass ---")
    x = torch.randn(2, 10, 512)  # (batch, seq, d_model)

    with torch.no_grad():
        output = model(x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")

    # 保存模型
    print("\n--- Saving Replaced Model ---")
    surgeon.save_replaced_model('./test_replaced_model')

    print("\n✓ Model Surgery test completed!")
