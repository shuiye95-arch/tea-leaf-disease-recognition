import torch
import os
import json
from datetime import datetime


def save_model(model, optimizer, scheduler, epoch, metrics, filepath, extra=None):
    """保存模型和训练状态（含优化器状态，用于断点续训；体积约为纯权重的 3 倍）"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict() if optimizer else None,
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'metrics': metrics,
        'arch_config': getattr(model, 'arch_config', None),
        'timestamp': datetime.now().isoformat()
    }
    if extra:
        checkpoint.update(extra)

    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    torch.save(checkpoint, filepath)
    print(f"模型已保存: {filepath}")


def _torch_load(filepath, map_location='cpu'):
    try:
        return torch.load(filepath, map_location=map_location, weights_only=False)
    except TypeError:  # 旧版 PyTorch 没有 weights_only 参数
        return torch.load(filepath, map_location=map_location)


def load_trained_model(filepath, config=None, device='cpu'):
    """加载训练好的模型用于评估/可视化/界面推理。

    - 不会联网下载 ImageNet 权重（pretrained=False）
    - 根据 checkpoint 里保存的 arch_config 重建结构；旧 checkpoint 没有该字段时使用 config 的默认值
    - 兼容：完整 checkpoint（含 model_state_dict）、纯 state_dict、FP16 权重文件
    返回 (model, checkpoint_dict)
    """
    from models.resnet50_modified import ModifiedResNet50

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"模型文件不存在: {filepath}")

    ckpt = _torch_load(filepath, map_location='cpu')
    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        state = ckpt['model_state_dict']
    else:
        state, ckpt = ckpt, {}

    arch = dict(ckpt.get('arch_config') or {})
    if not arch:
        arch = dict(
            num_classes=getattr(config, 'num_classes', 6),
            dropout_rate=getattr(config, 'dropout_rate', 0.5),
            use_attention=getattr(config, 'use_triple_attention', True),
            head='mlp',
        )

    model = ModifiedResNet50(pretrained=False, **arch)
    state = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in state.items()}
    model.load_state_dict(state)
    model._denormals_zeroed = zero_denormals(model)
    model.to(device).eval()
    return model, ckpt


@torch.no_grad()
def zero_denormals(model, eps=1e-30):
    """把绝对值 < eps 的极小权重置零，返回置零的个数。

    训练中权重衰减会把部分“死”通道的权重压到 1e-38 量级的非正规浮点数（denormal），
    这些数对结果没有任何影响，但 CPU 处理非正规浮点数极慢，会让推理变慢约 3 倍。
    """
    n = 0
    for t in list(model.parameters()) + list(model.buffers()):
        if t.is_floating_point():
            mask = (t.abs() < eps) & (t != 0)
            k = int(mask.sum())
            if k:
                t[mask] = 0
                n += k
    return n


def load_model(model, filepath, optimizer=None, scheduler=None):
    """加载模型和训练状态"""
    checkpoint = _torch_load(filepath, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer and checkpoint.get('optimizer_state_dict'):
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    if scheduler and checkpoint.get('scheduler_state_dict'):
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    print(f"模型已加载: {filepath}")
    print(f"训练轮次: {checkpoint['epoch']}")
    print(f"验证准确率: {checkpoint['metrics'].get('val_acc', 'N/A')}%")

    return checkpoint['epoch'], checkpoint['metrics']


def save_training_history(history, filepath):
    """保存训练历史"""
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"训练历史已保存: {filepath}")


def load_training_history(filepath):
    """加载训练历史"""
    with open(filepath, 'r') as f:
        history = json.load(f)
    print(f"训练历史已加载: {filepath}")
    return history


def count_parameters(model):
    """计算模型参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_summary(model, input_size=(3, 224, 224)):
    """打印模型摘要"""
    print(f"模型参数量: {count_parameters(model):,}")
    print(f"模型结构:")
    print(model)
