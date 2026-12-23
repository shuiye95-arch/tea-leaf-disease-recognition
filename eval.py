import os
import sys
import json
import argparse
from datetime import datetime

import torch
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.model_utils import load_trained_model
from train_config import TrainConfig
from utils.data_loader import TeaDiseaseDataset, get_data_transforms
from utils.metrics import predict, compute_metrics


class ModelEvaluator:
    def __init__(self, model_path, config):
        self.config = config
        self.device = torch.device(config.device)
        self.model_path = model_path
        self.model, ckpt = load_trained_model(model_path, config, self.device)

        print(f"模型加载完成: {model_path}")
        print(f"模型结构: {self.model.arch_config}")
        if ckpt.get('metrics'):
            print(f"验证准确率: {ckpt['metrics']['val_acc']:.2f}% (第 {ckpt['metrics']['epoch'] + 1} 轮)")

    def evaluate(self, data_loader):
        labels, preds, probs = predict(self.model, data_loader, self.device)
        metrics = compute_metrics(labels, preds, self.config.class_names)
        return metrics, labels, preds, probs

    def generate_report(self, metrics, save_path='evaluation_report.json'):
        report = {
            'timestamp': datetime.now().isoformat(timespec='seconds'),
            'model_path': self.model_path,
            'arch_config': self.model.arch_config,
            'data_dir': self.config.data_dir,
            'metrics': {k: v for k, v in metrics.items() if k not in ('per_class', 'confusion_matrix')},
            'per_class_metrics': metrics['per_class'],
            'confusion_matrix': metrics['confusion_matrix'],
        }
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        print("\n" + "=" * 60)
        print("模型评估报告（测试集）")
        print("=" * 60)
        print(f"样本数: {metrics['num_samples']}")
        print(f"准确率 (Accuracy): {metrics['accuracy']:.4f}")
        print(f"Macro    精确率/召回率/F1: {metrics['macro_precision']:.4f} / "
              f"{metrics['macro_recall']:.4f} / {metrics['macro_f1']:.4f}")
        print(f"Weighted 精确率/召回率/F1: {metrics['weighted_precision']:.4f} / "
              f"{metrics['weighted_recall']:.4f} / {metrics['weighted_f1']:.4f}")
        print("\n各类别指标:")
        for c, m in metrics['per_class'].items():
            print(f"  {c:<22} P {m['precision']:.4f}  R {m['recall']:.4f}  F1 {m['f1_score']:.4f}  (n={m['support']})")
        print(f"\n评估报告已保存: {save_path}")
        return report


def main(argv=None):
    ap = argparse.ArgumentParser(description='在测试集上评估模型')
    ap.add_argument('--model', default='best_model.pth')
    ap.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    ap.add_argument('--out', default='evaluation_report.json')
    args = ap.parse_args(argv)

    config = TrainConfig(verbose=False)
    _, val_transform = get_data_transforms()
    dataset = TeaDiseaseDataset(os.path.join(config.data_dir, args.split), config.class_names, transform=val_transform)
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers)

    evaluator = ModelEvaluator(args.model, config)
    metrics, *_ = evaluator.evaluate(loader)
    evaluator.generate_report(metrics, args.out)
    print(f"\n✅ 评估完成! {args.split} 准确率: {metrics['accuracy']:.4f}")


if __name__ == "__main__":
    main()
