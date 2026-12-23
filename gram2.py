import torch
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import os
import sys
import random

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.model_utils import load_trained_model
from train_config import TrainConfig
from utils.data_loader import get_data_transforms


class OptimizedGradCAM:
    """优化版Grad-CAM，改进注意力可视化"""

    def __init__(self, model_path, config):
        self.config = config
        self.device = torch.device('cpu')

        # Load model（按 checkpoint 中保存的结构重建，不联网下载预训练权重）
        self.model, checkpoint = load_trained_model(model_path, config, self.device)

        # 目标层：注意力模块输出（分类前最后的特征图），以及 layer4 输出（注意力之前）作对比。
        # 原来用的是 layer4[-1].conv3（残差相加和注意力之前），不能反映注意力的作用。
        # 注意：本脚本对 CAM 做了较强的对比度增强（_enhance_cam_contrast），论文中使用这些图时请注明。
        self.target_layers = [self.model.gradcam_target_layer()]
        if self.model.use_attention:
            self.target_layers.append(self.model.backbone.layer4)
        self.target_layer_names = ['attention_layer4' if self.model.use_attention else 'layer4', 'layer4'][:len(self.target_layers)]

        _, self.val_transform = get_data_transforms()

        print("✅ Optimized Grad-CAM initialized")

    def generate_enhanced_cam(self, image_path, save_path=None):
        """生成增强版CAM"""
        try:
            # Load image
            image = Image.open(image_path).convert('RGB')
            original = np.array(image)
            image_name = os.path.basename(image_path)

            # Get true class from path
            true_class = "Unknown"
            for class_name in self.config.class_names:
                if class_name in image_path:
                    true_class = class_name
                    break

            # Preprocess
            input_tensor = self.val_transform(image).unsqueeze(0).to(self.device)

            # Get prediction
            with torch.no_grad():
                outputs = self.model(input_tensor)
                probs = F.softmax(outputs, dim=1)
                pred_class_idx = outputs.argmax(dim=1).item()
                confidence = probs[0, pred_class_idx].item()
                predicted_class = self.config.class_names[pred_class_idx]

            # 尝试多个层，选择最好的CAM
            best_cam = None
            best_layer_name = ""

            for i, target_layer in enumerate(self.target_layers):
                cam = self._generate_cam_for_layer(input_tensor, target_layer, pred_class_idx)
                if cam is not None:
                    # 选择激活更强的CAM
                    if best_cam is None or cam.max() > best_cam.max():
                        best_cam = cam
                        best_layer_name = self.target_layer_names[i]

            if best_cam is None:
                return None

            # 应用更强的对比度增强
            enhanced_cam = self._enhance_cam_contrast(best_cam)

            # 创建优化可视化
            self._create_optimized_panel(
                original, enhanced_cam, best_cam, true_class,
                predicted_class, confidence, image_name, best_layer_name, save_path
            )

            return {
                'true_class': true_class,
                'predicted_class': predicted_class,
                'confidence': confidence,
                'layer_used': best_layer_name,
                'original_cam_range': [float(best_cam.min()), float(best_cam.max())],
                'enhanced_cam_range': [float(enhanced_cam.min()), float(enhanced_cam.max())]
            }

        except Exception as e:
            print(f"❌ Error: {e}")
            return None

    def _generate_cam_for_layer(self, input_tensor, target_layer, target_class):
        """为特定层生成CAM"""
        gradients = []
        activations = []

        def forward_hook(module, input, output):
            activations.append(output.detach())

        def backward_hook(module, grad_input, grad_output):
            gradients.append(grad_output[0].detach())

        forward_handle = target_layer.register_forward_hook(forward_hook)
        backward_handle = target_layer.register_full_backward_hook(backward_hook)

        try:
            # Forward pass
            outputs = self.model(input_tensor)

            # Backward pass
            one_hot = torch.zeros_like(outputs)
            one_hot[0, target_class] = 1

            self.model.zero_grad()
            outputs.backward(gradient=one_hot, retain_graph=True)

            if activations and gradients:
                act = activations[0].cpu()
                grad = gradients[0].cpu()

                # 计算权重 - 使用全局平均池化
                weights = torch.mean(grad, dim=(2, 3), keepdim=True)

                # 生成CAM
                cam = torch.sum(weights * act, dim=1, keepdim=True)
                cam = F.relu(cam)
                cam = cam.squeeze().numpy()

                return cam

            return None

        finally:
            forward_handle.remove()
            backward_handle.remove()

    def _enhance_cam_contrast(self, cam):
        """增强CAM对比度"""
        if cam.max() <= cam.min():
            return cam

        # 方法1: 使用更窄的百分位数范围
        p_low, p_high = np.percentile(cam, [2, 98])  # 更窄的范围
        cam_clipped = np.clip(cam, p_low, p_high)
        cam_normalized = (cam_clipped - p_low) / (p_high - p_low + 1e-8)

        # 方法2: 使用更强的非线性增强
        cam_enhanced = 1 - np.exp(-8 * cam_normalized)  # 更强的指数增强

        # 方法3: 确保有足够的激活值
        if cam_enhanced.max() < 0.3:  # 如果增强后仍然很弱
            cam_enhanced = np.power(cam_normalized, 0.3)  # 使用幂次增强

        return cam_enhanced

    def _create_optimized_panel(self, original, enhanced_cam, original_cam,
                                true_class, predicted_class, confidence,
                                image_name, layer_name, save_path):
        """创建优化面板"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))

        # 设置全局字体大小
        plt.rcParams.update({
            'font.size': 14,
            'axes.titlesize': 16,
            'axes.labelsize': 14,
            'xtick.labelsize': 12,
            'ytick.labelsize': 12,
            'legend.fontsize': 12,
            'figure.titlesize': 16
        })

        # 1. Original Image
        axes[0, 0].imshow(original)
        axes[0, 0].set_title(f'Original Image\nTrue: {true_class}',
                             fontsize=18, fontweight='bold', color='green')
        axes[0, 0].axis('off')

        # 2. Enhanced Grad-CAM Overlay
        h, w = original.shape[:2]
        cam_resized = cv2.resize(enhanced_cam, (w, h))
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        superimposed = (heatmap_rgb * 0.5 + original * 0.5).astype(np.uint8)

        axes[0, 1].imshow(superimposed)
        color = 'green' if true_class == predicted_class else 'red'
        axes[0, 1].set_title(f'Enhanced Grad-CAM\nPred: {predicted_class}\nConf: {confidence:.3f}',
                             fontsize=18, fontweight='bold', color=color)
        axes[0, 1].axis('off')

        # 3. Original CAM (7x7)
        im3 = axes[0, 2].imshow(original_cam, cmap='jet')
        axes[0, 2].set_title(f'Original CAM (7x7)\nLayer: {layer_name}',
                             fontsize=18, fontweight='bold')
        axes[0, 2].axis('off')
        cbar3 = plt.colorbar(im3, ax=axes[0, 2], fraction=0.046, pad=0.04)
        cbar3.ax.tick_params(labelsize=12)

        # 4. Enhanced CAM (224x224)
        cam_224 = cv2.resize(enhanced_cam, (224, 224))
        im4 = axes[1, 0].imshow(cam_224, cmap='jet')
        axes[1, 0].set_title('Enhanced CAM (224x224)', fontsize=18, fontweight='bold')
        axes[1, 0].axis('off')
        cbar4 = plt.colorbar(im4, ax=axes[1, 0], fraction=0.046, pad=0.04)
        cbar4.ax.tick_params(labelsize=12)

        # 5. Heatmap Only
        heatmap_only = cv2.resize(enhanced_cam, (w, h))
        im5 = axes[1, 1].imshow(heatmap_only, cmap='jet')
        axes[1, 1].set_title('Heatmap Only', fontsize=18, fontweight='bold')
        axes[1, 1].axis('off')
        cbar5 = plt.colorbar(im5, ax=axes[1, 1], fraction=0.046, pad=0.04)
        cbar5.ax.tick_params(labelsize=12)

        # 6. Enhancement Analysis
        axes[1, 2].axis('off')

        # 计算增强效果
        orig_activation = np.sum(original_cam > 0.1) / original_cam.size
        enh_activation = np.sum(enhanced_cam > 0.1) / enhanced_cam.size
        enhancement_ratio = enh_activation / (orig_activation + 1e-8)

        analysis_text = (
            f"Enhancement Analysis:\n\n"
            f"Layer: {layer_name}\n"
            f"Original CAM Range:\n"
            f"  [{original_cam.min():.4f}, {original_cam.max():.4f}]\n"
            f"Enhanced CAM Range:\n"
            f"  [{enhanced_cam.min():.4f}, {enhanced_cam.max():.4f}]\n\n"
            f"Activation Statistics:\n"
            f"Original: {orig_activation:.3f}\n"
            f"Enhanced: {enh_activation:.3f}\n"
            f"Enhancement: {enhancement_ratio:.1f}x"
        )

        axes[1, 2].text(0.1, 0.5, analysis_text, fontsize=16,  # 修改：进一步增大分析文本字体大小到16
                        verticalalignment='center', fontweight='bold',
                        bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
            print(f"✅ Optimized visualization saved: {save_path}")

        plt.close(fig)

    def analyze_weak_attention_images(self, image_paths, output_dir='weak_attention_analysis'):
        """专门分析注意力弱的图像"""
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        weak_attention_results = []

        for i, image_path in enumerate(image_paths):
            print(f"Analyzing weak attention image {i + 1}/{len(image_paths)}")

            result = self.generate_enhanced_cam(image_path)
            if result:
                # 检查是否为弱注意力
                original_range = result['original_cam_range'][1] - result['original_cam_range'][0]
                if original_range < 0.1:  # 定义弱注意力的阈值
                    weak_attention_results.append(result)

                    # 保存到专门文件夹
                    base_name = os.path.basename(image_path).split('.')[0]
                    save_path = os.path.join(output_dir, f"{base_name}_enhanced.png")
                    self.generate_enhanced_cam(image_path, save_path)

        print(f"\n🔍 Found {len(weak_attention_results)} weak attention images")
        return weak_attention_results


def find_sample_images(config, samples_per_class=2):
    """查找样本图像"""
    test_dir = os.path.join(config.data_dir, 'test')
    found_images = []

    for class_name in config.class_names:
        class_dir = os.path.join(test_dir, class_name)
        if os.path.exists(class_dir):
            images = [os.path.join(class_dir, f) for f in os.listdir(class_dir)
                      if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            if images:
                found_images.extend(random.sample(images, min(samples_per_class, len(images))))

    return found_images


def main():
    """主函数 - 优化版Grad-CAM"""
    print("Optimized Grad-CAM Analysis")
    print("=" * 50)
    print("Focus: Improving attention visualization for weak CAMs")
    print("=" * 50)

    config = TrainConfig()
    model_path = 'best_model.pth'

    if not os.path.exists(model_path):
        print(f"Model file not found: {model_path}")
        return

    # Initialize optimized Grad-CAM
    optimizer = OptimizedGradCAM(model_path, config)

    # Find samples
    sample_images = find_sample_images(config, samples_per_class=2)

    if not sample_images:
        print("No test images found")
        return

    print(f"Found {len(sample_images)} sample images")

    # Process with enhanced CAM
    results = []
    for i, image_path in enumerate(sample_images):
        print(f"\nProcessing {i + 1}/{len(sample_images)}: {os.path.basename(image_path)}")

        base_name = os.path.basename(image_path).split('.')[0]
        save_path = f"optimized_{base_name}.png"

        result = optimizer.generate_enhanced_cam(image_path, save_path)
        if result:
            results.append(result)
            status = "✓" if result['true_class'] == result['predicted_class'] else "✗"
            enhancement = result['enhanced_cam_range'][1] / (result['original_cam_range'][1] + 1e-8)
            print(f"  {status} {result['true_class']} → {result['predicted_class']} "
                  f"(conf: {result['confidence']:.3f}) - Enhancement: {enhancement:.1f}x")

    # 专门分析弱注意力图像
    print(f"\n{'=' * 50}")
    print("SPECIAL ANALYSIS: Weak Attention Images")
    print(f"{'=' * 50}")

    weak_results = optimizer.analyze_weak_attention_images(sample_images)

    if weak_results:
        print(f"\n📊 Weak Attention Analysis Summary:")
        for result in weak_results:
            orig_max = result['original_cam_range'][1]
            enh_max = result['enhanced_cam_range'][1]
            improvement = (enh_max - orig_max) / (orig_max + 1e-8)
            print(f"  {result['true_class']}: {orig_max:.4f} → {enh_max:.4f} "
                  f"(+{improvement * 100:.1f}%)")

    print(f"\n🎉 Optimization completed!")
    print("💡 Enhanced CAM should show better attention regions")


if __name__ == "__main__":
    main()