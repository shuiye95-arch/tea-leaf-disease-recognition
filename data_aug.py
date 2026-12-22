import os
import cv2
import numpy as np
from PIL import Image
import albumentations as A
import shutil
from sklearn.model_selection import train_test_split
import random


class TeaDataAugmentation:
    def __init__(self):
        self.augmentation_pipeline = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.RandomRotate90(p=0.5),
            A.RandomBrightnessContrast(p=0.3),
            A.HueSaturationValue(p=0.3),
        ])

    def process_dataset(self, raw_data_dir, processed_dir, train_ratio=0.7, val_ratio=0.15):
        """处理整个数据集：划分训练/验证/测试集"""

        # 创建输出目录
        splits = ['train', 'val', 'test']
        for split in splits:
            split_dir = os.path.join(processed_dir, split)
            os.makedirs(split_dir, exist_ok=True)

        # 只处理真正的类别目录（排除隐藏文件）
        class_names = [d for d in os.listdir(raw_data_dir)
                       if os.path.isdir(os.path.join(raw_data_dir, d)) and not d.startswith('.')]

        print(f"找到 {len(class_names)} 个有效类别: {class_names}")

        # 收集所有图片路径
        all_images = []
        all_labels = []

        for label, class_name in enumerate(class_names):
            class_dir = os.path.join(raw_data_dir, class_name)
            for img_name in os.listdir(class_dir):
                if not img_name.startswith('.') and img_name.lower().endswith(('.jpg', '.png', '.jpeg')):
                    all_images.append(os.path.join(class_dir, img_name))
                    all_labels.append(label)

        print(f"总共找到 {len(all_images)} 张图片")

        # 分层划分数据集
        X_temp, X_test, y_temp, y_test = train_test_split(
            all_images, all_labels,
            test_size=0.15,
            stratify=all_labels,
            random_state=42
        )

        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=0.176,  # 0.15 / 0.85 ≈ 0.176
            stratify=y_temp,
            random_state=42
        )

        print(f"训练集: {len(X_train)} 张图片")
        print(f"验证集: {len(X_val)} 张图片")
        print(f"测试集: {len(X_test)} 张图片")

        # 复制图片到相应目录
        self._copy_images(X_train, y_train, class_names, os.path.join(processed_dir, 'train'))
        self._copy_images(X_val, y_val, class_names, os.path.join(processed_dir, 'val'))
        self._copy_images(X_test, y_test, class_names, os.path.join(processed_dir, 'test'))

        print("数据预处理完成！")

    def _copy_images(self, image_paths, labels, class_names, output_dir):
        """复制图片到目标目录"""
        for img_path, label in zip(image_paths, labels):
            class_name = class_names[label]
            img_name = os.path.basename(img_path)
            dest_dir = os.path.join(output_dir, class_name)
            os.makedirs(dest_dir, exist_ok=True)
            dest_path = os.path.join(dest_dir, img_name)
            shutil.copy2(img_path, dest_path)


if __name__ == "__main__":
    aug = TeaDataAugmentation()
    aug.process_dataset(
        raw_data_dir="data/raw",
        processed_dir="data/processed"
    )