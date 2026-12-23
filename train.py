import os
import sys
import json
import time
import random
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, ReduceLROnPlateau
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.resnet50_modified import ModifiedResNet50, MODEL_VARIANTS
from models.model_utils import save_model, save_training_history, load_trained_model, count_parameters
from train_config import TrainConfig
from utils.data_loader import TeaDiseaseDataset, get_data_transforms
from utils.metrics import predict, compute_metrics


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class EarlyStopping:
    """早停机制：验证集损失连续 patience 轮没有下降超过 min_delta 时停止"""

    def __init__(self, patience=10, min_delta=0, verbose=True):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, val_loss):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.verbose:
                print(f'早停计数: {self.counter}/{self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0


def mixup_batch(inputs, targets, alpha):
    """MixUp：x = lam*x_i + (1-lam)*x_j，损失也按 lam 加权"""
    lam = float(np.random.beta(alpha, alpha))
    index = torch.randperm(inputs.size(0), device=inputs.device)
    mixed = lam * inputs + (1 - lam) * inputs[index]
    return mixed, targets, targets[index], lam


class Trainer:
    def __init__(self, config, output_dir='.', variant='full'):
        self.config = config
        self.device = torch.device(config.device)
        self.output_dir = output_dir
        self.variant = variant
        os.makedirs(output_dir, exist_ok=True)
        self.best_model_path = os.path.join(output_dir, 'best_model.pth')

        set_seed(config.seed)

        arch = MODEL_VARIANTS[variant]
        self.model = ModifiedResNet50(
            num_classes=config.num_classes,
            dropout_rate=config.dropout_rate,
            use_attention=arch['use_attention'],
            head=arch['head'],
            pretrained=config.pretrained,
        ).to(self.device)

        # 数据加载
        self.train_loader, self.val_loader, self.test_loader = self._prepare_data()

        # 优化器和损失函数
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = self._get_optimizer()
        self.scheduler = self._get_scheduler()

        # NVIDIA 显卡上使用混合精度，训练快约一倍、显存更省
        self.use_amp = self.device.type == 'cuda'
        try:
            self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)
        except (AttributeError, TypeError):
            self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)

        self.history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': [],
            'learning_rate': []
        }

        self.early_stopping = EarlyStopping(
            patience=config.early_stopping_patience,
            min_delta=config.min_delta
        )

        print(f"训练器初始化完成 | 模型变体: {variant} {arch} | 设备: {self.device} | 混合精度: {self.use_amp}")
        print(f"模型参数量: {count_parameters(self.model):,}")

    def _autocast(self):
        if self.use_amp:
            return torch.autocast(device_type='cuda', dtype=torch.float16)
        return torch.autocast(device_type='cpu', enabled=False)

    def _prepare_data(self):
        """准备数据加载器"""
        train_transform, val_transform = get_data_transforms()
        root = self.config.data_dir

        datasets = {
            'train': TeaDiseaseDataset(os.path.join(root, 'train'), self.config.class_names, transform=train_transform),
            'val': TeaDiseaseDataset(os.path.join(root, 'val'), self.config.class_names, transform=val_transform),
            'test': TeaDiseaseDataset(os.path.join(root, 'test'), self.config.class_names, transform=val_transform),
        }
        if len(datasets['train']) == 0:
            raise RuntimeError(f"训练集为空：请先运行数据划分（python data_aug.py）。目录: {root}")

        kw = dict(batch_size=self.config.batch_size, num_workers=self.config.num_workers,
                  pin_memory=self.device.type == 'cuda',
                  persistent_workers=self.config.num_workers > 0)
        g = torch.Generator()
        g.manual_seed(self.config.seed)
        # drop_last：避免最后一个 batch 只有 1 张图时 BatchNorm1d 报错
        drop_last = len(datasets['train']) > self.config.batch_size
        return (DataLoader(datasets['train'], shuffle=True, drop_last=drop_last, generator=g, **kw),
                DataLoader(datasets['val'], shuffle=False, **kw),
                DataLoader(datasets['test'], shuffle=False, **kw))

    def _get_optimizer(self):
        """获取优化器"""
        if self.config.optimizer.lower() == 'adam':
            return optim.Adam(
                self.model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay
            )
        elif self.config.optimizer.lower() == 'sgd':
            return optim.SGD(
                self.model.parameters(),
                lr=self.config.learning_rate,
                momentum=self.config.momentum,
                weight_decay=self.config.weight_decay
            )
        else:
            raise ValueError(f"不支持的优化器: {self.config.optimizer}")

    def _get_scheduler(self):
        """获取学习率调度器"""
        if self.config.scheduler.lower() == 'cosine':
            return CosineAnnealingLR(self.optimizer, T_max=self.config.num_epochs)
        elif self.config.scheduler.lower() == 'step':
            return StepLR(self.optimizer, step_size=self.config.step_size, gamma=self.config.gamma)
        elif self.config.scheduler.lower() == 'plateau':
            return ReduceLROnPlateau(self.optimizer, mode='min', patience=5, factor=0.5)
        else:
            return None

    def train_epoch(self):
        """训练一个epoch。使用 MixUp 时，训练准确率按混合系数加权计算，仅供参考。"""
        self.model.train()
        running_loss = 0.0
        correct = 0.0
        total = 0

        pbar = tqdm(self.train_loader, desc='训练')
        for inputs, targets in pbar:
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            use_mix = self.config.use_mixup and random.random() < self.config.mixup_prob
            self.optimizer.zero_grad(set_to_none=True)
            with self._autocast():
                if use_mix:
                    inputs, t_a, t_b, lam = mixup_batch(inputs, targets, self.config.mixup_alpha)
                    outputs = self.model(inputs)
                    loss = lam * self.criterion(outputs, t_a) + (1 - lam) * self.criterion(outputs, t_b)
                else:
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, targets)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            running_loss += loss.item()
            predicted = outputs.argmax(1)
            total += targets.size(0)
            if use_mix:
                correct += (lam * predicted.eq(t_a).sum() + (1 - lam) * predicted.eq(t_b).sum()).item()
            else:
                correct += predicted.eq(targets).sum().item()

            pbar.set_postfix({'Loss': f'{loss.item():.4f}', 'Acc': f'{100. * correct / total:.2f}%'})

        return running_loss / len(self.train_loader), 100. * correct / total

    @torch.no_grad()
    def validate(self):
        """验证模型"""
        self.model.eval()
        val_loss = 0.0
        correct = 0
        total = 0

        for inputs, targets in self.val_loader:
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            with self._autocast():
                outputs = self.model(inputs)
                loss = self.criterion(outputs.float(), targets)

            val_loss += loss.item()
            total += targets.size(0)
            correct += outputs.argmax(1).eq(targets).sum().item()

        return val_loss / len(self.val_loader), 100. * correct / total

    def train(self):
        """完整训练过程"""
        print("开始训练...")
        best_val_acc, best_val_loss, best_epoch = 0.0, float('inf'), -1
        start_time = time.time()

        for epoch in range(self.config.num_epochs):
            print(f'\nEpoch {epoch + 1}/{self.config.num_epochs}')
            print('-' * 50)

            train_loss, train_acc = self.train_epoch()
            val_loss, val_acc = self.validate()

            current_lr = self.optimizer.param_groups[0]['lr']  # 本轮实际使用的学习率
            if self.scheduler:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rate'].append(current_lr)

            print(f'训练损失: {train_loss:.4f}, 训练准确率: {train_acc:.2f}%')
            print(f'验证损失: {val_loss:.4f}, 验证准确率: {val_acc:.2f}%')
            print(f'学习率: {current_lr:.6f}')

            # 按验证准确率选最佳模型；准确率相同时取验证损失更低的
            if val_acc > best_val_acc or (val_acc == best_val_acc and val_loss < best_val_loss):
                best_val_acc, best_val_loss, best_epoch = val_acc, val_loss, epoch
                metrics = {'val_acc': val_acc, 'val_loss': val_loss,
                           'train_acc': train_acc, 'train_loss': train_loss, 'epoch': epoch}
                save_model(self.model, self.optimizer, self.scheduler, epoch, metrics, self.best_model_path,
                           extra={'variant': self.variant, 'seed': self.config.seed})

            self.early_stopping(val_loss)
            if self.early_stopping.early_stop:
                print("早停触发!")
                break

        save_training_history(self.history, os.path.join(self.output_dir, 'training_history.json'))

        training_time = time.time() - start_time
        print(f'\n训练完成! 总训练时间: {training_time / 60:.1f} 分钟')
        print(f'最佳验证准确率: {best_val_acc:.2f}% (第 {best_epoch + 1} 轮)')

        test_metrics = self.test_best_model()
        summary = {
            'variant': self.variant, 'arch': MODEL_VARIANTS[self.variant], 'seed': self.config.seed,
            'params': count_parameters(self.model),
            'best_epoch': best_epoch + 1, 'epochs_run': len(self.history['val_acc']),
            'num_epochs': self.config.num_epochs,
            'data_dir': os.path.normpath(self.config.data_dir),
            'best_val_acc': best_val_acc, 'training_minutes': training_time / 60,
            'use_mixup': self.config.use_mixup,
            'test': test_metrics,
        }
        with open(os.path.join(self.output_dir, 'run_summary.json'), 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        return summary

    def test_best_model(self):
        """训练结束后，用最佳 checkpoint 在测试集上评估一次（测试集只在这里用）"""
        model, _ = load_trained_model(self.best_model_path, self.config, self.device)
        labels, preds, _ = predict(model, self.test_loader, self.device)
        m = compute_metrics(labels, preds, self.config.class_names)
        print(f"测试集: 准确率 {m['accuracy'] * 100:.2f}% | Macro-F1 {m['macro_f1'] * 100:.2f}% | 样本 {m['num_samples']}")
        return m


def main(argv=None):
    ap = argparse.ArgumentParser(description='训练茶叶病害分类模型')
    ap.add_argument('--variant', default='full', choices=list(MODEL_VARIANTS))
    ap.add_argument('--output-dir', default='.', help='best_model.pth 等文件的保存目录')
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--no-mixup', action='store_true')
    ap.add_argument('--data-dir', default=None, help='数据目录（默认 data/processed）')
    args = ap.parse_args(argv)

    config = TrainConfig()
    if args.epochs:
        config.num_epochs = args.epochs
    if args.seed is not None:
        config.seed = args.seed
    if args.no_mixup:
        config.use_mixup = False
    if args.data_dir:
        config.data_dir = args.data_dir

    trainer = Trainer(config, output_dir=args.output_dir, variant=args.variant)
    summary = trainer.train()
    print(f"\n🎉 训练完成! 最佳验证准确率: {summary['best_val_acc']:.2f}% | "
          f"测试准确率: {summary['test']['accuracy'] * 100:.2f}%")
    return summary


if __name__ == "__main__":
    main()
