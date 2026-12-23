"""
消融实验（xiaorong duibi）

用完全相同的数据划分、训练设置（优化器、学习率、轮数、数据增强、MixUp、随机种子）分别训练：
  baseline        原始 ResNet-50（ImageNet 预训练），只把 fc 改成 6 类
  head_only       + 新分类头（Dropout 0.5 / BN / 两层全连接）
  attention_only  + 三重注意力（分类头保持原始 fc）
  full            + 三重注意力 + 新分类头（论文主模型）

每个变体都在同一个测试集上评估。结果保存在 ablation_results/ 下：
  <变体>_seed<种子>/best_model.pth, training_history.json, run_summary.json
  ablation_table.csv / ablation_table.md   汇总表（多个种子时给出 均值±标准差）

已完成的运行（存在 run_summary.json）会自动跳过，中途中断后重新运行即可续上。

用法示例：
  python xiaorongDUIBI.py                              # 4 个变体各训练 1 次（种子 42）
  python xiaorongDUIBI.py --seeds 42 43 44             # 每个变体 3 个种子，报告均值±标准差（更严谨）
  python xiaorongDUIBI.py --variants baseline full     # 只跑两个
  python xiaorongDUIBI.py --epochs 2                   # 先用 2 轮试跑，确认流程无误
"""
import os
import sys
import csv
import json
import argparse
import gc

import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from train import Trainer
from train_config import TrainConfig
from models.resnet50_modified import MODEL_VARIANTS

RESULT_DIR = 'ablation_results'
VARIANT_NAMES = {
    'baseline': 'ResNet-50（基线）',
    'head_only': '+ 改进分类头',
    'attention_only': '+ 三重注意力',
    'full': '+ 三重注意力 + 改进分类头（完整模型）',
}


DEFAULT_DATA_DIR = os.path.normpath('data/processed')


def run_one(variant, seed, epochs=None, use_mixup=True, data_dir=None):
    out_dir = os.path.join(RESULT_DIR, f'{variant}_seed{seed}')
    summary_path = os.path.join(out_dir, 'run_summary.json')

    config = TrainConfig(verbose=False)
    config.seed = seed
    config.use_mixup = use_mixup
    if epochs:
        config.num_epochs = epochs
    if data_dir:
        config.data_dir = data_dir

    if os.path.exists(summary_path):
        with open(summary_path, encoding='utf-8') as f:
            old = json.load(f)
        # 只有设置相同（轮数、MixUp）的结果才跳过；例如 --epochs 1 的试跑结果不会被当成正式结果
        same_data = os.path.normpath(old.get('data_dir', DEFAULT_DATA_DIR)) == os.path.normpath(config.data_dir)
        if old.get('num_epochs') == config.num_epochs and old.get('use_mixup') == config.use_mixup and same_data:
            print(f"⏭️  已完成，跳过: {out_dir}")
            return old
        print(f"🔁 {out_dir} 是用不同设置跑的（轮数 {old.get('num_epochs', old.get('epochs_run'))}），重新训练并覆盖")

    print("\n" + "=" * 70)
    print(f"消融实验: {variant} ({VARIANT_NAMES[variant]}) | seed={seed}")
    print("=" * 70)
    trainer = Trainer(config, output_dir=out_dir, variant=variant)
    summary = trainer.train()

    del trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def fmt(values, pct=True):
    v = np.array(values) * (100 if pct else 1)
    if len(v) == 1:
        return f"{v[0]:.2f}"
    return f"{v.mean():.2f} ± {v.std(ddof=1):.2f}"


def write_table(results, variants):
    rows = []
    for v in variants:
        runs = results.get(v, [])
        if not runs:
            continue
        rows.append({
            '模型': VARIANT_NAMES[v],
            '变体': v,
            '注意力': '✓' if MODEL_VARIANTS[v]['use_attention'] else '',
            '改进分类头': '✓' if MODEL_VARIANTS[v]['head'] == 'mlp' else '',
            '参数量(M)': f"{runs[0]['params'] / 1e6:.2f}",
            '运行次数': len(runs),
            '测试准确率(%)': fmt([r['test']['accuracy'] for r in runs]),
            'Macro-P(%)': fmt([r['test']['macro_precision'] for r in runs]),
            'Macro-R(%)': fmt([r['test']['macro_recall'] for r in runs]),
            'Macro-F1(%)': fmt([r['test']['macro_f1'] for r in runs]),
            '最佳验证准确率(%)': fmt([r['best_val_acc'] for r in runs], pct=False),
            '最佳轮次': ','.join(str(r['best_epoch']) for r in runs),
        })
    if not rows:
        return

    with open(os.path.join(RESULT_DIR, 'ablation_table.csv'), 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    keys = list(rows[0])
    lines = ['| ' + ' | '.join(keys) + ' |', '|' + '---|' * len(keys)]
    lines += ['| ' + ' | '.join(str(r[k]) for k in keys) + ' |' for r in rows]
    with open(os.path.join(RESULT_DIR, 'ablation_table.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')

    print("\n" + "=" * 70)
    print("消融实验结果（测试集）")
    print("=" * 70)
    print('\n'.join(lines))
    print(f"\n已保存: {RESULT_DIR}/ablation_table.csv, ablation_table.md")


def main(argv=None):
    ap = argparse.ArgumentParser(description='消融实验')
    ap.add_argument('--variants', nargs='+', default=list(MODEL_VARIANTS), choices=list(MODEL_VARIANTS))
    ap.add_argument('--seeds', nargs='+', type=int, default=[42])
    ap.add_argument('--epochs', type=int, default=None, help='默认使用 train_config.py 中的 num_epochs')
    ap.add_argument('--no-mixup', action='store_true')
    ap.add_argument('--data-dir', default=None, help='数据目录（默认 data/processed）')
    ap.add_argument('--result-dir', default='ablation_results', help='结果保存目录')
    args = ap.parse_args(argv)

    global RESULT_DIR
    RESULT_DIR = args.result_dir
    os.makedirs(RESULT_DIR, exist_ok=True)
    results = {}
    for seed in args.seeds:
        for v in args.variants:
            results.setdefault(v, []).append(run_one(v, seed, args.epochs, not args.no_mixup, args.data_dir))
            write_table(results, args.variants)  # 每跑完一个就更新一次汇总表


if __name__ == '__main__':
    main()
