import torch
from dataclasses import dataclass
from typing import Optional, List
import os


@dataclass
class TrainConfig:
    """训练配置参数 - 基于开题报告要求"""

    # === 数据配置 ===
    data_dir: str = "data/processed"
    raw_data_dir: str = "data/raw"
    annotated_dir: str = "data/annotated"

    # 数据集划分比例 (开题报告要求: 7:1.5:1.5)
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    # 图像处理
    image_size: tuple = (224, 224)
    batch_size: int = 32  # 开题报告要求: BatchSize=32
    num_workers: int = -1  # -1 表示自动：有 CUDA 时用 4 个进程读数据，否则 0（Mac/MPS 建议 0）
    seed: int = 42

    # 类别名称 (根据你的文件夹名称)
    class_names: tuple = (
        'Healthy leaf',
        'Tea aglae leaf spot',
        'Tea bud blight',
        'Tea cercospora scab',
        'Tea grey blight',
        'Tea leaf blight'
    )

    num_classes: int = len(class_names)

    # === 模型配置 ===
    # 基础模型 (开题报告要求: ResNet-50)
    base_model: str = "resnet50"
    pretrained: bool = True

    # 改进配置 (开题报告要求)
    dropout_rate: float = 0.5  # 在全连接层前加入Dropout层(比例0.5)
    use_triple_attention: bool = True  # 三重注意力机制
    modified_fc: bool = True  # 修改全连接层输出为6类

    # === 训练配置 ===
    # 优化器 (开题报告要求: Adam优化器)
    optimizer: str = "adam"
    learning_rate: float = 0.001  # 开题报告要求: 学习率0.001
    weight_decay: float = 1e-4
    momentum: float = 0.9

    # 训练参数 (开题报告要求: epoch=50)
    num_epochs: int = 50
    early_stopping_patience: int = 15  # 开题报告要求: 连续15个Epoch验证集损失不下降则停止
    min_delta: float = 0.001

    # 学习率调度 (开题报告要求: CosineAnnealing学习率)
    scheduler: str = "cosine"
    t_max: int = 50  # CosineAnnealing的T_max

    # === 数据增强配置 (开题报告要求) ===
    data_augmentation: bool = True
    augmentation_methods: List[str] = None
    use_mixup: bool = True      # 开题报告要求的 MixUp
    mixup_alpha: float = 0.2    # Beta(alpha, alpha) 采样混合系数
    mixup_prob: float = 0.5     # 每个 batch 以该概率做 MixUp

    # === 模型结构变体（消融实验用，见 models/resnet50_modified.py 的 MODEL_VARIANTS）===
    head: str = "mlp"
    verbose: bool = True        # 创建配置时是否打印配置信息

    def __post_init__(self):
        # 设置数据增强方法 (开题报告要求: 翻转、旋转、色彩抖动、随机裁剪、MixUp)
        if self.augmentation_methods is None:
            self.augmentation_methods = [
                'flip', 'rotation', 'color_jitter', 'random_crop', 'mixup'
            ]

        # 设备配置：NVIDIA 显卡 > Apple MPS > CPU
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
        if self.num_workers < 0:
            self.num_workers = 4 if self.device.type == "cuda" else 0

        # 创建必要的目录
        self._create_directories()

        if self.verbose:
            self._print_config()

    def _create_directories(self):
        """创建必要的目录"""
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.raw_data_dir, exist_ok=True)
        os.makedirs(self.annotated_dir, exist_ok=True)
        os.makedirs("models/saved", exist_ok=True)
        os.makedirs("training/checkpoints", exist_ok=True)
        os.makedirs("evaluation/results", exist_ok=True)

    def _print_config(self):
        """打印配置信息"""
        print("=" * 60)
        print("训练配置信息")
        print("=" * 60)
        print(f"📁 数据目录: {self.data_dir}")
        print(f"📊 类别数量: {self.num_classes}")
        print(f"📋 类别名称: {self.class_names}")
        print(f"🖼️  图像尺寸: {self.image_size}")
        print(f"📦 批次大小: {self.batch_size}")
        print(f"⚙️  设备: {self.device}")
        print()
        print(f"🧠 模型配置:")
        print(f"  - 基础模型: {self.base_model}")
        print(f"  - 使用预训练: {self.pretrained}")
        print(f"  - Dropout率: {self.dropout_rate}")
        print(f"  - 三重注意力: {self.use_triple_attention}")
        print()
        print(f"🚀 训练配置:")
        print(f"  - 优化器: {self.optimizer}")
        print(f"  - 学习率: {self.learning_rate}")
        print(f"  - 训练轮次: {self.num_epochs}")
        print(f"  - 早停耐心值: {self.early_stopping_patience}")
        print(f"  - 学习率调度: {self.scheduler}")
        print()
        print(f"🔄 数据增强:")
        print(f"  - 启用增强: {self.data_augmentation}")
        print(f"  - 增强方法: {self.augmentation_methods}")
        print(f"  - MixUp: {self.use_mixup} (alpha={self.mixup_alpha}, p={self.mixup_prob})")
        print("=" * 60)

    def to_dict(self):
        """将配置转换为字典"""
        return {
            'data_config': {
                'data_dir': self.data_dir,
                'image_size': self.image_size,
                'batch_size': self.batch_size,
                'num_classes': self.num_classes,
                'class_names': self.class_names,
            },
            'model_config': {
                'base_model': self.base_model,
                'pretrained': self.pretrained,
                'dropout_rate': self.dropout_rate,
                'use_triple_attention': self.use_triple_attention,
            },
            'training_config': {
                'optimizer': self.optimizer,
                'learning_rate': self.learning_rate,
                'num_epochs': self.num_epochs,
                'early_stopping_patience': self.early_stopping_patience,
                'scheduler': self.scheduler,
            },
            'augmentation_config': {
                'data_augmentation': self.data_augmentation,
                'augmentation_methods': self.augmentation_methods,
            }
        }

    def save_config(self, filepath="training_config.json"):
        """保存配置到文件"""
        import json
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        print(f"配置已保存: {filepath}")

    @classmethod
    def load_config(cls, filepath="training_config.json"):
        """从文件加载配置"""
        import json
        with open(filepath, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)

        # 从字典创建配置对象
        config = cls()

        # 更新数据配置
        data_config = config_dict.get('data_config', {})
        config.data_dir = data_config.get('data_dir', config.data_dir)
        config.image_size = tuple(data_config.get('image_size', config.image_size))
        config.batch_size = data_config.get('batch_size', config.batch_size)
        config.num_classes = data_config.get('num_classes', config.num_classes)
        config.class_names = tuple(data_config.get('class_names', config.class_names))

        # 更新模型配置
        model_config = config_dict.get('model_config', {})
        config.base_model = model_config.get('base_model', config.base_model)
        config.pretrained = model_config.get('pretrained', config.pretrained)
        config.dropout_rate = model_config.get('dropout_rate', config.dropout_rate)
        config.use_triple_attention = model_config.get('use_triple_attention', config.use_triple_attention)

        # 更新训练配置
        training_config = config_dict.get('training_config', {})
        config.optimizer = training_config.get('optimizer', config.optimizer)
        config.learning_rate = training_config.get('learning_rate', config.learning_rate)
        config.num_epochs = training_config.get('num_epochs', config.num_epochs)
        config.early_stopping_patience = training_config.get('early_stopping_patience', config.early_stopping_patience)
        config.scheduler = training_config.get('scheduler', config.scheduler)

        # 更新数据增强配置
        augmentation_config = config_dict.get('augmentation_config', {})
        config.data_augmentation = augmentation_config.get('data_augmentation', config.data_augmentation)
        config.augmentation_methods = augmentation_config.get('augmentation_methods', config.augmentation_methods)

        return config


# 创建基于开题报告的特定配置
class ThesisTrainConfig(TrainConfig):
    """基于开题报告要求的特定配置"""

    def __init__(self):
        super().__init__()

        # 严格按照开题报告设置参数
        self.batch_size = 32  # 开题报告: BatchSize=32
        self.learning_rate = 0.001  # 开题报告: 学习率0.001
        self.num_epochs = 50  # 开题报告: epoch=50
        self.early_stopping_patience = 15  # 开题报告: 连续15个Epoch停止
        self.dropout_rate = 0.5  # 开题报告: Dropout比例0.5

        # 数据集信息 (开题报告写的是 8792 张；data/raw 实际为 8787 张，
        # 且约每 3 张是同一片叶子的原图+增强版本，独立叶片约 3380 组，见 data/split_summary.json)
        self.dataset_info = {
            'total_images': 8787,
            'class_distribution': {
                'Healthy leaf': '未知',
                'Tea aglae leaf spot': 1730,  # 样本数量最多
                'Tea bud blight': '未知',
                'Tea cercospora scab': '未知',
                'Tea grey blight': 834,  # 样本数量最少
                'Tea leaf blight': '未知'
            },
            'train_val_test_split': [0.7, 0.15, 0.15]  # 7:1.5:1.5
        }


# 注：原来这里在 import 时就创建了两个配置实例（会打印两遍配置），
# 在 Windows 多进程读数据时每个子进程都会重复打印，已移除；需要时自行 TrainConfig() 即可。

if __name__ == "__main__":
    # 测试配置
    config = TrainConfig()
    config.save_config()

    print("\n基于开题报告的配置:")
    thesis_config = ThesisTrainConfig()