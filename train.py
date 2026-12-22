import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, ReduceLROnPlateau
import time
import os
import sys
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.resnet50_modified import ModifiedResNet50
from models.model_utils import save_model, save_training_history
from train_config import TrainConfig
from utils.data_loader import TeaDiseaseDataset, get_data_transforms


class EarlyStopping:
    """早停机制"""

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


class Trainer:
    def __init__(self, config):
        self.config = config
        self.device = torch.device(config.device)

        # 初始化模型
        self.model = ModifiedResNet50(
            num_classes=config.num_classes,
            dropout_rate=config.dropout_rate,
            use_attention=config.use_triple_attention
        ).to(self.device)

        # 数据加载
        self.train_loader, self.val_loader, self.test_loader = self._prepare_data()

        # 优化器和损失函数
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = self._get_optimizer()
        self.scheduler = self._get_scheduler()

        # 训练记录
        self.history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': [],
            'learning_rate': []
        }

        # 早停
        self.early_stopping = EarlyStopping(
            patience=config.early_stopping_patience,
            min_delta=config.min_delta
        )

        print(f"训练器初始化完成")
        print(f"模型参数量: {sum(p.numel() for p in self.model.parameters()):,}")

    def _prepare_data(self):
        """准备数据加载器"""
        train_transform, val_transform = get_data_transforms()

        train_dataset = TeaDiseaseDataset(
            os.path.join(self.config.data_dir, 'train'),
            self.config.class_names,
            transform=train_transform
        )
        val_dataset = TeaDiseaseDataset(
            os.path.join(self.config.data_dir, 'val'),
            self.config.class_names,
            transform=val_transform
        )
        test_dataset = TeaDiseaseDataset(
            os.path.join(self.config.data_dir, 'test'),
            self.config.class_names,
            transform=val_transform
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers
        )

        return train_loader, val_loader, test_loader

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
        """训练一个epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc='训练')
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs, targets = inputs.to(self.device), targets.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{100. * correct / total:.2f}%'
            })

        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total

        return epoch_loss, epoch_acc

    def validate(self):
        """验证模型"""
        self.model.eval()
        val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for inputs, targets in self.val_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)

                val_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()

        val_loss /= len(self.val_loader)
        val_acc = 100. * correct / total

        return val_loss, val_acc

    def train(self):
        """完整训练过程"""
        print("开始训练...")
        best_val_acc = 0.0
        start_time = time.time()

        for epoch in range(self.config.num_epochs):
            print(f'\nEpoch {epoch + 1}/{self.config.num_epochs}')
            print('-' * 50)

            # 训练
            train_loss, train_acc = self.train_epoch()

            # 验证
            val_loss, val_acc = self.validate()

            # 学习率调度
            if self.scheduler:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            # 记录历史
            current_lr = self.optimizer.param_groups[0]['lr']
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rate'].append(current_lr)

            print(f'训练损失: {train_loss:.4f}, 训练准确率: {train_acc:.2f}%')
            print(f'验证损失: {val_loss:.4f}, 验证准确率: {val_acc:.2f}%')
            print(f'学习率: {current_lr:.6f}')

            # 保存最佳模型
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                metrics = {
                    'val_acc': val_acc,
                    'val_loss': val_loss,
                    'train_acc': train_acc,
                    'train_loss': train_loss,
                    'epoch': epoch
                }
                save_model(
                    self.model, self.optimizer, self.scheduler,
                    epoch, metrics, 'best_model.pth'
                )

            # 早停检查
            self.early_stopping(val_loss)
            if self.early_stopping.early_stop:
                print("早停触发!")
                break

        # 保存训练历史
        save_training_history(self.history, 'training_history.json')

        training_time = time.time() - start_time
        print(f'\n训练完成!')
        print(f'总训练时间: {training_time:.2f}秒')
        print(f'最佳验证准确率: {best_val_acc:.2f}%')

        return best_val_acc


def main():
    """主训练函数"""
    config = TrainConfig()
    trainer = Trainer(config)
    best_acc = trainer.train()

    print(f"\n🎉 训练完成! 最佳验证准确率: {best_acc:.2f}%")


if __name__ == "__main__":
    main()