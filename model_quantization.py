"""
模型轻量化对比（如实测量版）

原脚本的问题：INT8 量化那一步实际上失败了（落入 except 分支），compressed_model.pth 只是去掉了
优化器状态的 FP32 权重。best_model.pth 里包含 Adam 的两份动量，所以体积约为权重的 3 倍，
339MB -> 114MB 的“压缩率 66%”只是删掉了训练状态，并不是量化带来的。

本脚本分别生成并在测试集上实测以下几种形式（大小、准确率、CPU 单张推理耗时）：
  1. 训练 checkpoint（best_model.pth，含优化器状态）
  2. FP32 纯权重        model_weights_fp32.pth
  3. FP16 纯权重        compressed_model.pth   ← 界面程序默认加载这个（加载时转回 FP32 计算）
  4. INT8 动态量化      model_int8_dynamic.pth  （PyTorch 动态量化只作用于 nn.Linear，卷积层不受影响）
结果写入 compression_report.json / compression_report.md。
"""
import os
import sys
import json
import time
import argparse

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.model_utils import load_trained_model
from train_config import TrainConfig
from utils.data_loader import TeaDiseaseDataset, get_data_transforms
from utils.metrics import predict, compute_metrics


def size_mb(path):
    return os.path.getsize(path) / (1024 * 1024)


@torch.no_grad()
def cpu_latency_ms(model, runs=30):
    model.eval()
    x = torch.randn(1, 3, 224, 224)
    for _ in range(5):
        model(x)
    t = time.perf_counter()
    for _ in range(runs):
        model(x)
    return (time.perf_counter() - t) / runs * 1000


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='best_model.pth')
    ap.add_argument('--max-test-images', type=int, default=0, help='0 表示用全部测试集')
    args = ap.parse_args(argv)

    if not os.path.exists(args.model):
        print(f"❌ 找不到 {args.model}，请先训练模型")
        return

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    config = TrainConfig(verbose=False)
    model, ckpt = load_trained_model(args.model, config, 'cpu')
    arch = model.arch_config
    print(f"已将 {getattr(model, '_denormals_zeroed', 0)} 个非正规浮点数（|w|<1e-30）置零："
          f"对预测结果无影响，但可避免 CPU 推理慢约 3 倍（见 models/model_utils.py 的 zero_denormals）")

    # 测试数据（CPU 上评估，以便与部署环境一致）
    _, val_tf = get_data_transforms()
    ds = TeaDiseaseDataset(os.path.join(config.data_dir, 'test'), config.class_names, transform=val_tf)
    if args.max_test_images and args.max_test_images < len(ds):
        step = len(ds) / args.max_test_images
        ds = Subset(ds, [int(i * step) for i in range(args.max_test_images)])
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)

    variants = []

    def evaluate(name, path, m, note):
        labels, preds, _ = predict(m, loader, 'cpu')
        met = compute_metrics(labels, preds, config.class_names)
        lat = cpu_latency_ms(m)
        row = {'形式': name, '文件': os.path.basename(path), '大小(MB)': round(size_mb(path), 1),
               '测试准确率(%)': round(met['accuracy'] * 100, 2), 'Macro-F1(%)': round(met['macro_f1'] * 100, 2),
               'CPU单张耗时(ms)': round(lat, 1), '说明': note}
        variants.append(row)
        print(f"  {name:<16} {row['大小(MB)']:>7} MB | 准确率 {row['测试准确率(%)']:.2f}% | "
              f"{row['CPU单张耗时(ms)']} ms/张")

    print(f"测试样本: {len(ds)} 张；开始评估（CPU）...")

    # 1. 原始训练 checkpoint
    evaluate('训练checkpoint', args.model, model, '含 Adam 优化器状态，仅用于继续训练')

    # 2. FP32 纯权重
    p32 = 'model_weights_fp32.pth'
    torch.save({'model_state_dict': model.state_dict(), 'arch_config': arch, 'format': 'fp32',
                'metrics': ckpt.get('metrics')}, p32)
    evaluate('FP32纯权重', p32, model, '去掉优化器状态，权重与训练 checkpoint 完全相同')

    # 3. FP16 纯权重（加载时转回 FP32）
    p16 = 'compressed_model.pth'
    half_state = {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}
    torch.save({'model_state_dict': half_state, 'arch_config': arch, 'format': 'fp16',
                'metrics': ckpt.get('metrics')}, p16)
    m16, _ = load_trained_model(p16, config, 'cpu')
    evaluate('FP16纯权重', p16, m16, '权重以半精度存储，体积减半（计算时转回 FP32，速度与 FP32 相同）；界面程序默认加载')

    # 4. INT8 动态量化（仅 Linear）
    p8 = 'model_int8_dynamic.pth'
    try:
        q = torch.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
        n_q = sum(1 for mod in q.modules() if 'quantized' in type(mod).__module__ and type(mod).__name__ == 'Linear')
        if n_q == 0:
            raise RuntimeError("没有任何层被量化")
        torch.save({'model_state_dict': q.state_dict(), 'arch_config': arch, 'format': 'int8_dynamic_linear'}, p8)
        evaluate('INT8动态量化', p8, q, f'仅 {n_q} 个全连接层量化为 INT8，卷积层仍为 FP32')
    except Exception as e:
        print(f"  ⚠️ INT8 动态量化失败: {e}")

    with open('compression_report.json', 'w', encoding='utf-8') as f:
        json.dump(variants, f, indent=2, ensure_ascii=False)
    keys = list(variants[0])
    lines = ['| ' + ' | '.join(keys) + ' |', '|' + '---|' * len(keys)]
    lines += ['| ' + ' | '.join(str(r[k]) for k in keys) + ' |' for r in variants]
    with open('compression_report.md', 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n' + '\n'.join(lines))
    print("\n✅ 已保存 compression_report.json / compression_report.md")


if __name__ == "__main__":
    main()
