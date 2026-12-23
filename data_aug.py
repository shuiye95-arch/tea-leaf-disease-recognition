"""
数据集划分（无泄漏版）

原始数据集 data/raw 里，同一片叶子通常有 3 张：原图 + 2 张增强版本（加噪、调亮度、翻转/旋转），
文件编号相邻（例如 _1011/_1012/_1013）。如果按单张图片随机划分，同一片叶子的不同版本会同时
出现在训练集和测试集里，测试准确率就会虚高。

本脚本的做法：
1. 删除旧的 data/processed/train|val|test（派生数据，可随时重建），避免多次运行叠加。
2. 按 MD5 去掉完全相同的文件；同一文件出现在多个类别时，直接剔除并报告。
3. 用“旋转/翻转不变的差值哈希（dHash）”找出近似重复图片，把它们并成一组（并查集）。
4. 以“组”为单位做分层划分（每个类别内按 7:1.5:1.5），同一组只会落在一个集合里。
5. 输出 data/split_manifest.csv（每张图属于哪个集合、哪个组）和 data/split_summary.json，
   （--mode image 时为按图片随机划分的对照组，输出到 data/processed_image_split，文件名带后缀）
   并在最后自动做一次泄漏检查。

只依赖 numpy 和 Pillow。
"""

import os
import re
import csv
import json
import shutil
import hashlib
import random
from collections import defaultdict, Counter

import numpy as np
from PIL import Image

IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp')
SPLITS = ('train', 'val', 'test')

# dHash 共 16*31 = 496 位。实测本数据集中：同一叶子的增强版本之间距离一般 < 50，
# 不相关图片之间距离几乎都 > 200。取 100 留有充足余量。
NEAR_DUP_THRESHOLD = 100


# ---------------------------------------------------------------------------
# 哈希工具
# ---------------------------------------------------------------------------
def file_md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def gray_thumbnail(path, size=32):
    im = Image.open(path)
    im.draft('L', (size * 2, size * 2))  # JPEG 快速解码
    im = im.convert('L').resize((size, size), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32)


def _dhash_bits(g):
    """g: (N,32,32) -> (N,496) 0/1 位串"""
    g = g.reshape(len(g), 16, 2, 32).mean(axis=2)  # 16x32
    return (g[:, :, 1:] > g[:, :, :-1]).reshape(len(g), -1).astype(np.float32)


def dihedral_min_distance(thumbs):
    """返回 (N,N) 距离矩阵：两图在 8 种旋转/翻转变换下 dHash 汉明距离的最小值。"""
    base = _dhash_bits(thumbs)
    dist = np.full((len(thumbs), len(thumbs)), np.inf, dtype=np.float32)
    for k in range(4):
        r = np.rot90(thumbs, k, axes=(1, 2))
        for v in (r, r[:, :, ::-1]):
            bits = _dhash_bits(np.ascontiguousarray(v))
            d = base @ (1 - bits).T + (1 - base) @ bits.T
            dist = np.minimum(dist, d)
    dist = np.minimum(dist, dist.T)
    np.fill_diagonal(dist, np.inf)
    return dist


def group_near_duplicates(paths, threshold=NEAR_DUP_THRESHOLD):
    """对同一类别内的图片做近似重复分组，返回每张图的组号（组内下标）。"""
    thumbs = np.stack([gray_thumbnail(p) for p in paths])
    dist = dihedral_min_distance(thumbs)

    parent = list(range(len(paths)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in np.argwhere(np.triu(dist <= threshold, 1)):
        parent[find(i)] = find(j)

    roots = [find(i) for i in range(len(paths))]
    remap = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return [remap[r] for r in roots], dist


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
class TeaDataAugmentation:
    """保留原类名以兼容 main.py。注意：在线数据增强在 utils/data_loader.py 里做，这里只负责划分。"""

    def __init__(self, seed=42, near_dup_threshold=NEAR_DUP_THRESHOLD, mode='group'):
        """mode='group'：按叶片分组划分（无泄漏，正式实验用）
        mode='image'：按单张图片随机分层划分（常见做法，会泄漏，仅用于对照实验）"""
        assert mode in ('group', 'image')
        self.seed = seed
        self.threshold = near_dup_threshold
        self.mode = mode

    def process_dataset(self, raw_data_dir, processed_dir, train_ratio=0.7, val_ratio=0.15):
        test_ratio = 1.0 - train_ratio - val_ratio
        rng = random.Random(self.seed)

        class_names = sorted(d for d in os.listdir(raw_data_dir)
                             if os.path.isdir(os.path.join(raw_data_dir, d)) and not d.startswith('.'))
        print(f"找到 {len(class_names)} 个类别: {class_names}")

        # 1) 收集 + MD5
        records = []  # dict(cls, name, path, md5)
        for c in class_names:
            cdir = os.path.join(raw_data_dir, c)
            for f in sorted(os.listdir(cdir)):
                if f.startswith('.') or not f.lower().endswith(IMG_EXTS):
                    continue
                p = os.path.join(cdir, f)
                records.append({'cls': c, 'name': f, 'path': p, 'md5': file_md5(p)})
        print(f"原始图片: {len(records)} 张")

        md5_classes = defaultdict(set)
        for r in records:
            md5_classes[r['md5']].add(r['cls'])
        conflict = {m for m, cs in md5_classes.items() if len(cs) > 1}
        if conflict:
            print(f"⚠️ {len(conflict)} 个文件内容同时出现在多个类别中（标签冲突），已全部剔除")
        # 保留原名文件，优先去掉 “xxx 2.jpg” 这类系统复制出来的副本
        records.sort(key=lambda r: (r['cls'], bool(re.search(r' \d+\.\w+$', r['name'])), r['name']))
        seen, kept, exact_dups = set(), [], 0
        for r in records:
            if r['md5'] in conflict:
                continue
            key = (r['cls'], r['md5'])
            if key in seen:
                exact_dups += 1
                continue
            seen.add(key)
            kept.append(r)
        print(f"完全相同的重复文件: {exact_dups} 张（已去除）")

        # 2) 近似重复分组 + 3) 分组分层划分
        by_class = defaultdict(list)
        for r in kept:
            by_class[r['cls']].append(r)

        summary = {'mode': self.mode, 'seed': self.seed, 'near_dup_threshold': self.threshold,
                   'ratios': [train_ratio, val_ratio, round(test_ratio, 4)],
                   'raw_images': len(records), 'exact_duplicates_removed': exact_dups,
                   'label_conflicts_removed': sum(1 for r in records if r['md5'] in conflict),
                   'classes': {}}

        print("近似重复分组中（每类几秒到几十秒）...")
        for c in class_names:
            items = by_class[c]
            gids, _ = group_near_duplicates([r['path'] for r in items], self.threshold)
            for r, g in zip(items, gids):
                r['group'] = f"{c}#{g}"
            if self.mode == 'image':
                # 对照实验：每张图自成一组 = 普通的按图片随机划分（group 列仍记录真实叶片组，便于分析）
                for k, r in enumerate(items):
                    r['leaf_group'], r['group'] = r['group'], f"{c}#img{k}"
            groups = defaultdict(list)
            for r in items:
                groups[r['group']].append(r)
            gkeys = sorted(groups)
            rng.shuffle(gkeys)

            n = len(items)
            target_test, target_val = round(n * test_ratio), round(n * val_ratio)
            cnt = Counter()
            for g in gkeys:
                if cnt['test'] < target_test:
                    split = 'test'
                elif cnt['val'] < target_val:
                    split = 'val'
                else:
                    split = 'train'
                for r in groups[g]:
                    r['split'] = split
                cnt[split] += len(groups[g])

            leaf_groups = Counter(r.get('leaf_group', r['group']) for r in items)
            sizes = Counter(leaf_groups.values())
            summary['classes'][c] = {'images': n, 'groups': len(leaf_groups),
                                     'group_sizes': {str(k): v for k, v in sorted(sizes.items())},
                                     **{s: cnt[s] for s in SPLITS}}
            print(f"  {c:<22} 图片 {n:5d} | 独立叶片组 {len(leaf_groups):5d} | "
                  f"train {cnt['train']:5d}  val {cnt['val']:4d}  test {cnt['test']:4d}")

        # 4) 清空并重建 processed
        for s in SPLITS:
            d = os.path.join(processed_dir, s)
            if os.path.exists(d):
                shutil.rmtree(d)
        print(f"已清空旧的 {processed_dir}/train|val|test")

        for r in kept:
            dest = os.path.join(processed_dir, r['split'], r['cls'])
            os.makedirs(dest, exist_ok=True)
            shutil.copy2(r['path'], os.path.join(dest, r['name']))

        data_root = os.path.dirname(os.path.normpath(processed_dir)) or '.'
        tag = os.path.basename(os.path.normpath(processed_dir))
        suffix = '' if tag == 'processed' else f'_{tag}'
        manifest_path = os.path.join(data_root, f'split_manifest{suffix}.csv')
        with open(manifest_path, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['split', 'class', 'filename', 'group', 'md5'])
            for r in sorted(kept, key=lambda r: (r['split'], r['cls'], r['name'])):
                w.writerow([r['split'], r['cls'], r['name'], r.get('leaf_group', r['group']), r['md5']])

        totals = Counter(r['split'] for r in kept)
        summary['totals'] = {s: totals[s] for s in SPLITS}
        summary['total_groups'] = sum(v['groups'] for v in summary['classes'].values())
        leak = verify_split(processed_dir, self.threshold)
        summary['leakage_check'] = leak
        with open(os.path.join(data_root, f'split_summary{suffix}.json'), 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print(f"\n训练集 {totals['train']} 张 | 验证集 {totals['val']} 张 | 测试集 {totals['test']} 张")
        print(f"独立叶片组共 {summary['total_groups']} 个")
        print(f"划分清单: {manifest_path}")

        ok = leak['clean']
        if self.mode == 'image':
            print("✅ 按图片随机划分完成（预期存在泄漏，仅用于对照实验，不要用于正式结果）")
        else:
            print("✅ 数据划分完成" if ok else "❌ 划分后仍检测到泄漏，请检查")
        return summary


def verify_split(processed_dir='data/processed', threshold=NEAR_DUP_THRESHOLD):
    """检查 train/val/test 之间是否存在完全相同或近似重复的图片。可单独运行。"""
    print("\n泄漏检查:")
    files = []  # (split, cls, path)
    for s in SPLITS:
        sdir = os.path.join(processed_dir, s)
        if not os.path.isdir(sdir):
            continue
        for c in sorted(os.listdir(sdir)):
            cdir = os.path.join(sdir, c)
            if not os.path.isdir(cdir):
                continue
            for f in sorted(os.listdir(cdir)):
                if f.lower().endswith(IMG_EXTS):
                    files.append((s, c, os.path.join(cdir, f)))

    md5_split = defaultdict(set)
    for s, c, p in files:
        md5_split[file_md5(p)].add(s)
    exact = sum(1 for v in md5_split.values() if len(v) > 1)
    print(f"  跨集合的完全相同文件: {exact}")

    near = 0
    test_with_train_dup = 0   # 测试集中，在训练集里能找到同一片叶子副本的图片数
    n_test = 0
    for c in sorted({c for _, c, _ in files}):
        sub = [(s, p) for s, cc, p in files if cc == c]
        thumbs = np.stack([gray_thumbnail(p) for _, p in sub])
        dist = dihedral_min_distance(thumbs)
        np.fill_diagonal(dist, np.inf)
        splits = np.array([s for s, _ in sub])
        close = dist <= threshold
        mask = close & (splits[:, None] != splits[None, :])
        near += int(np.triu(mask, 1).sum())
        is_test, is_train = splits == 'test', splits == 'train'
        n_test += int(is_test.sum())
        test_with_train_dup += int(close[np.ix_(is_test, is_train)].any(axis=1).sum())
    print(f"  跨集合的近似重复图片对: {near}")
    pct = 100.0 * test_with_train_dup / max(n_test, 1)
    print(f"  测试集中在训练集里有副本的图片: {test_with_train_dup}/{n_test} ({pct:.1f}%)")
    return {'clean': exact == 0 and near == 0, 'cross_split_identical_files': exact,
            'cross_split_near_duplicate_pairs': near, 'test_images': n_test,
            'test_images_with_copy_in_train': test_with_train_dup,
            'test_images_with_copy_in_train_pct': round(pct, 2)}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="数据划分（默认按叶片分组，无泄漏）")
    ap.add_argument('--raw', default='data/raw')
    ap.add_argument('--out', default=None,
                    help='输出目录；默认 group 模式为 data/processed，image 模式为 data/processed_image_split')
    ap.add_argument('--mode', default='group', choices=['group', 'image'],
                    help='group=按叶片分组（正式实验）；image=按图片随机划分（会泄漏，仅作对照实验）')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--threshold', type=int, default=NEAR_DUP_THRESHOLD)
    ap.add_argument('--verify-only', action='store_true', help='只检查现有 processed 目录是否有泄漏')
    args = ap.parse_args()
    out = args.out or ('data/processed' if args.mode == 'group' else 'data/processed_image_split')

    if args.verify_only:
        verify_split(out, args.threshold)
    else:
        TeaDataAugmentation(seed=args.seed, near_dup_threshold=args.threshold, mode=args.mode).process_dataset(args.raw, out)
