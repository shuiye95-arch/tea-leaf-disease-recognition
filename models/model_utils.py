import torch
import os
import json
from datetime import datetime


def save_model(model, optimizer, scheduler, epoch, metrics, filepath):
    """保存模型和训练状态"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'metrics': metrics,
        'timestamp': datetime.now().isoformat()
    }

    torch.save(checkpoint, filepath)
    print(f"模型已保存: {filepath}")


def load_model(model, filepath, optimizer=None, scheduler=None):
    """加载模型和训练状态"""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"模型文件不存在: {filepath}")

    checkpoint = torch.load(filepath, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    if scheduler and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    print(f"模型已加载: {filepath}")
    print(f"训练轮次: {checkpoint['epoch']}")
    print(f"验证准确率: {checkpoint['metrics'].get('val_acc', 'N/A')}%")

    return checkpoint['epoch'], checkpoint['metrics']


def save_training_history(history, filepath):
    """保存训练历史"""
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