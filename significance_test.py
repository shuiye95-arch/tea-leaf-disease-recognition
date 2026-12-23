"""
消融实验显著性检验（McNemar 配对检验）

对 ablation_results/ 里每个已训练好的模型，在同一个测试集上逐张图片预测，
然后与同一随机种子的基线模型做 McNemar 精确检验：
  b = 基线对、该模型错 的图片数
  c = 基线错、该模型对 的图片数
  p 值 < 0.05 才说明两者准确率差异显著。

输出：
  ablation_results/<运行名>/test_predictions.npy   每张测试图的预测类别（下次运行直接复用）
  ablation_results/significance_table.md / .csv  检验结果

用法：python significance_test.py
"""
import os
import sys
import csv
import glob
import math

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.model_utils import load_trained_model
from train_config import TrainConfig
from utils.data_loader import TeaDiseaseDataset, get_data_transforms
from utils.metrics import predict

RESULT_DIR = 'ablation_results'
BASELINE = 'baseline'


def mcnemar_exact(b, c):
    """双侧精确 McNemar 检验（基于二项分布），返回 p 值"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def main():
    config = TrainConfig(verbose=False)
    device = torch.device(config.device)
    _, val_tf = get_data_transforms()
    ds = TeaDiseaseDataset(os.path.join(config.data_dir, 'test'), config.class_names, transform=val_tf)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=config.num_workers)
    labels = np.array(ds.labels)

    runs = {}  # (variant, seed) -> preds
    for d in sorted(glob.glob(os.path.join(RESULT_DIR, '*_seed*'))):
        name = os.path.basename(d)
        variant, seed = name.rsplit('_seed', 1)
        model_path = os.path.join(d, 'best_model.pth')
        pred_path = os.path.join(d, 'test_predictions.npy')
        if not os.path.exists(model_path):
            continue
        if os.path.exists(pred_path) and os.path.getmtime(pred_path) > os.path.getmtime(model_path):
            preds = np.load(pred_path)
        else:
            print(f"预测中: {name}")
            model, _ = load_trained_model(model_path, config, device)
            y, preds, _ = predict(model, loader, device)
            assert np.array_equal(y, labels)
            np.save(pred_path, preds)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        runs[(variant, int(seed))] = preds

    rows = []
    for (variant, seed), preds in sorted(runs.items()):
        if variant == BASELINE or (BASELINE, seed) not in runs:
            continue
        base = runs[(BASELINE, seed)]
        base_ok, ok = base == labels, preds == labels
        b = int(np.sum(base_ok & ~ok))
        c = int(np.sum(~base_ok & ok))
        p = mcnemar_exact(b, c)
        rows.append({
            '对比': f'{variant} vs {BASELINE}', '种子': seed,
            '基线准确率(%)': round(base_ok.mean() * 100, 2), '该模型准确率(%)': round(ok.mean() * 100, 2),
            '差值(百分点)': round((ok.mean() - base_ok.mean()) * 100, 2),
            '基线对/该模型错 b': b, '基线错/该模型对 c': c,
            'p值': round(p, 4), '显著(p<0.05)': '是' if p < 0.05 else '否',
        })

    # 每个变体：把 3 个种子的预测做多数投票，再与基线的多数投票比较（单一总体结论）
    variants = sorted({v for v, _ in runs})
    seeds = sorted({s for _, s in runs})

    def vote(v):
        ps = [runs[(v, s)] for s in seeds if (v, s) in runs]
        if len(ps) < 2:
            return None
        stacked = np.stack(ps)
        return np.array([np.bincount(col, minlength=len(config.class_names)).argmax() for col in stacked.T])

    base_vote = vote(BASELINE)
    if base_vote is not None:
        for v in variants:
            if v == BASELINE:
                continue
            vv = vote(v)
            if vv is None:
                continue
            base_ok, ok = base_vote == labels, vv == labels
            b, c = int(np.sum(base_ok & ~ok)), int(np.sum(~base_ok & ok))
            p = mcnemar_exact(b, c)
            rows.append({
                '对比': f'{v} vs {BASELINE}', '种子': f'多数投票({len(seeds)}个种子)',
                '基线准确率(%)': round(base_ok.mean() * 100, 2), '该模型准确率(%)': round(ok.mean() * 100, 2),
                '差值(百分点)': round((ok.mean() - base_ok.mean()) * 100, 2),
                '基线对/该模型错 b': b, '基线错/该模型对 c': c,
                'p值': round(p, 4), '显著(p<0.05)': '是' if p < 0.05 else '否',
            })

    if not rows:
        print("没有可比较的结果（需要同一种子下既有 baseline 又有其他变体）")
        return

    keys = list(rows[0])
    with open(os.path.join(RESULT_DIR, 'significance_table.csv'), 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    lines = ['| ' + ' | '.join(keys) + ' |', '|' + '---|' * len(keys)]
    lines += ['| ' + ' | '.join(str(r[k]) for k in keys) + ' |' for r in rows]
    with open(os.path.join(RESULT_DIR, 'significance_table.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f"\n已保存: {RESULT_DIR}/significance_table.md / .csv")


if __name__ == '__main__':
    main()
