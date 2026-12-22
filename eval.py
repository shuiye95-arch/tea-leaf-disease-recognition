import torch
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import json
import os
import sys
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.resnet50_modified import ModifiedResNet50
from train_config import TrainConfig
from utils.data_loader import TeaDiseaseDataset, get_data_transforms
from torch.utils.data import DataLoader


class ModelEvaluator:
    def __init__(self, model_path, config):
        self.config = config
        self.device = torch.device(config.device)

        # 加载模型
        self.model = ModifiedResNet50(
            num_classes=config.num_classes,
            dropout_rate=config.dropout_rate,
            use_attention=config.use_triple_attention
        ).to(self.device)

        # 加载训练权重
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        print(f"模型加载完成: {model_path}")
        print(f"验证准确率: {checkpoint['metrics']['val_acc']:.2f}%")

    def evaluate(self, data_loader):
        """在给定数据上评估模型"""
        all_predictions = []
        all_labels = []
        all_probabilities = []

        with torch.no_grad():
            for inputs, labels in tqdm(data_loader, desc='评估中'):
                inputs = inputs.to(self.device)
                outputs = self.model(inputs)
                probabilities = torch.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs, 1)

                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.numpy())
                all_probabilities.extend(probabilities.cpu().numpy())

        # 计算指标
        accuracy = accuracy_score(all_labels, all_predictions)
        precision = precision_score(all_labels, all_predictions, average='weighted')
        recall = recall_score(all_labels, all_predictions, average='weighted')
        f1 = f1_score(all_labels, all_predictions, average='weighted')

        # 各类别指标
        class_precision = precision_score(all_labels, all_predictions, average=None)
        class_recall = recall_score(all_labels, all_predictions, average=None)
        class_f1 = f1_score(all_labels, all_predictions, average=None)

        results = {
            'overall': {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1
            },
            'per_class': {
                'precision': class_precision.tolist(),
                'recall': class_recall.tolist(),
                'f1_score': class_f1.tolist()
            },
            'predictions': all_predictions,
            'labels': all_labels,
            'probabilities': all_probabilities
        }

        return results

    def generate_report(self, results, save_path='evaluation_report.json'):
        """生成评估报告"""
        report = {
            'timestamp': np.datetime64('now').astype(str),
            'model_info': {
                'num_classes': self.config.num_classes,
                'class_names': self.config.class_names
            },
            'metrics': results['overall'],
            'per_class_metrics': {}
        }

        # 添加各类别指标
        for i, class_name in enumerate(self.config.class_names):
            report['per_class_metrics'][class_name] = {
                'precision': results['per_class']['precision'][i],
                'recall': results['per_class']['recall'][i],
                'f1_score': results['per_class']['f1_score'][i]
            }

        # 保存报告
        with open(save_path, 'w') as f:
            json.dump(report, f, indent=2)

        # 打印报告
        print("\n" + "=" * 60)
        print("模型评估报告")
        print("=" * 60)
        print(f"准确率 (Accuracy): {results['overall']['accuracy']:.4f}")
        print(f"精确率 (Precision): {results['overall']['precision']:.4f}")
        print(f"召回率 (Recall): {results['overall']['recall']:.4f}")
        print(f"F1分数: {results['overall']['f1_score']:.4f}")

        print("\n各类别指标:")
        for i, class_name in enumerate(self.config.class_names):
            print(f"  {class_name}:")
            print(f"    精确率: {results['per_class']['precision'][i]:.4f}")
            print(f"    召回率: {results['per_class']['recall'][i]:.4f}")
            print(f"    F1分数: {results['per_class']['f1_score'][i]:.4f}")

        print(f"\n评估报告已保存: {save_path}")
        return report


def main():
    """主评估函数"""
    config = TrainConfig()

    # 创建数据加载器 - 修复这里
    train_transform, val_transform = get_data_transforms()  # 只接收2个返回值
    test_dataset = TeaDiseaseDataset(
        os.path.join(config.data_dir, 'test'),
        config.class_names,
        transform=val_transform  # 使用验证集变换作为测试集变换
    )
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)

    # 评估模型
    evaluator = ModelEvaluator('best_model.pth', config)
    results = evaluator.evaluate(test_loader)
    report = evaluator.generate_report(results)

    print(f"\n✅ 评估完成! 测试集准确率: {results['overall']['accuracy']:.4f}")


if __name__ == "__main__":
    main()