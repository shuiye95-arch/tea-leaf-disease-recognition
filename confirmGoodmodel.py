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

from models.resnet50_modified import ModifiedResNet50
from train_config import TrainConfig
from utils.data_loader import get_data_transforms


class EvaluationGradCAM:
    """评估版Grad-CAM - 重点分析模型关注区域是否合理"""

    def __init__(self, model_path, config):
        self.config = config
        self.device = torch.device('cpu')

        # Load model
        self.model = ModifiedResNet50(
            num_classes=config.num_classes,
            dropout_rate=config.dropout_rate,
            use_attention=config.use_triple_attention
        ).to(self.device)

        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        self.target_layer = self.model.backbone.layer4[-1].conv3
        _, self.val_transform = get_data_transforms()

        print("✅ Evaluation Grad-CAM initialized")
        print(f"📊 Model val accuracy: {checkpoint['metrics']['val_acc']:.2f}%")

    def evaluate_attention(self, image_path, save_path=None):
        """评估模型注意力是否合理"""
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

            # Preprocess and get prediction
            input_tensor = self.val_transform(image).unsqueeze(0).to(self.device)

            with torch.no_grad():
                outputs = self.model(input_tensor)
                probs = F.softmax(outputs, dim=1)
                pred_class_idx = outputs.argmax(dim=1).item()
                confidence = probs[0, pred_class_idx].item()
                predicted_class = self.config.class_names[pred_class_idx]

            # Generate CAM
            cam = self._generate_cam(input_tensor, pred_class_idx)

            if cam is None:
                return None

            # Analyze attention quality
            attention_quality = self._analyze_attention_quality(original, cam, true_class, predicted_class)

            # Create evaluation visualization
            self._create_evaluation_panel(
                original, cam, true_class, predicted_class,
                confidence, image_name, attention_quality, save_path
            )

            return {
                'true_class': true_class,
                'predicted_class': predicted_class,
                'confidence': confidence,
                'attention_quality': attention_quality,
                'cam_range': [float(cam.min()), float(cam.max())]
            }

        except Exception as e:
            print(f"❌ Error: {e}")
            return None

    def _generate_cam(self, input_tensor, target_class):
        """Generate CAM"""
        gradients = []
        activations = []

        def forward_hook(module, input, output):
            activations.append(output.detach())

        def backward_hook(module, grad_input, grad_output):
            gradients.append(grad_output[0].detach())

        forward_handle = self.target_layer.register_forward_hook(forward_hook)
        backward_handle = self.target_layer.register_backward_hook(backward_hook)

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

                weights = torch.mean(grad, dim=(2, 3), keepdim=True)
                cam = torch.sum(weights * act, dim=1, keepdim=True)
                cam = F.relu(cam)
                cam = cam.squeeze().numpy()

                # Enhance contrast
                if cam.max() > cam.min():
                    p_low, p_high = np.percentile(cam, [5, 95])
                    cam_enhanced = np.clip(cam, p_low, p_high)
                    cam_enhanced = (cam_enhanced - p_low) / (p_high - p_low + 1e-8)
                    cam_enhanced = np.power(cam_enhanced, 0.7)
                    return cam_enhanced
                return cam

            return None

        finally:
            forward_handle.remove()
            backward_handle.remove()

    def _analyze_attention_quality(self, original, cam, true_class, predicted_class):
        """分析注意力质量"""
        h, w = original.shape[:2]
        cam_resized = cv2.resize(cam, (w, h))

        # 简单的注意力质量评估
        center_x, center_y = w // 2, h // 2
        center_region = cam_resized[center_y - h // 4:center_y + h // 4, center_x - w // 4:center_x + w // 4]

        center_activation = np.mean(center_region) if center_region.size > 0 else 0
        overall_activation = np.mean(cam_resized)

        # 基于经验的质量评估
        if center_activation > overall_activation * 1.2:
            quality = "GOOD - Focused on center"
        elif overall_activation > 0.1:
            quality = "OK - Distributed attention"
        else:
            quality = "POOR - Weak attention"

        # 检查预测是否正确
        if true_class == predicted_class:
            quality += " ✓ Correct"
        else:
            quality += " ✗ Incorrect"

        return quality

    def _create_evaluation_panel(self, original, cam, true_class, predicted_class,
                                 confidence, image_name, attention_quality, save_path):
        """创建评估面板"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))

        # 1. Original Image with true class
        axes[0, 0].imshow(original)
        axes[0, 0].set_title(f'Original Image\nTrue: {true_class}',
                             fontsize=14, fontweight='bold', color='green')
        axes[0, 0].axis('off')

        # 2. Grad-CAM Overlay
        h, w = original.shape[:2]
        cam_resized = cv2.resize(cam, (w, h))
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        superimposed = (heatmap_rgb * 0.4 + original * 0.6).astype(np.uint8)

        axes[0, 1].imshow(superimposed)
        color = 'green' if true_class == predicted_class else 'red'
        axes[0, 1].set_title(f'Grad-CAM Overlay\nPred: {predicted_class}\nConf: {confidence:.3f}',
                             fontsize=14, fontweight='bold', color=color)
        axes[0, 1].axis('off')

        # 3. Raw CAM
        im3 = axes[0, 2].imshow(cam, cmap='jet')
        axes[0, 2].set_title('Raw CAM (7x7)', fontsize=14, fontweight='bold')
        axes[0, 2].axis('off')
        plt.colorbar(im3, ax=axes[0, 2], fraction=0.046, pad=0.04)

        # 4. Heatmap Only
        heatmap_only = cv2.resize(cam, (w, h))
        im4 = axes[1, 0].imshow(heatmap_only, cmap='jet')
        axes[1, 0].set_title('Heatmap Only', fontsize=14, fontweight='bold')
        axes[1, 0].axis('off')
        plt.colorbar(im4, ax=axes[1, 0], fraction=0.046, pad=0.04)

        # 5. Attention Analysis
        axes[1, 1].axis('off')
        analysis_text = (
            f"Attention Quality:\n{attention_quality}\n\n"
            f"CAM Statistics:\n"
            f"Range: [{cam.min():.4f}, {cam.max():.4f}]\n"
            f"Mean: {cam.mean():.4f}\n"
            f"Std: {cam.std():.4f}"
        )
        axes[1, 1].text(0.1, 0.5, analysis_text, fontsize=12,
                        verticalalignment='center', fontweight='bold',
                        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

        # 6. Model Insights
        axes[1, 2].axis('off')
        insights_text = (
            "Model Insights:\n\n"
            "✓ Grad-CAM shows WHERE the\n   model is looking\n"
            "✓ Doesn't need perfect match\n   with human vision\n"
            "✓ Important: Consistent patterns\n   across same class\n"
            "✓ Watch for: Background focus\n   or random patterns"
        )
        axes[1, 2].text(0.1, 0.5, insights_text, fontsize=11,
                        verticalalignment='center', fontweight='bold',
                        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
            print(f"✅ Evaluation saved: {save_path}")

        plt.close(fig)

    def batch_evaluate(self, image_paths, output_dir='evaluation_results'):
        """批量评估多张图像"""
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        results = []
        print(f"\n🔍 Evaluating {len(image_paths)} images...")

        for i, image_path in enumerate(image_paths):
            print(f"  {i + 1}/{len(image_paths)}: {os.path.basename(image_path)}")

            base_name = os.path.basename(image_path).split('.')[0]
            save_path = os.path.join(output_dir, f"{base_name}_evaluation.png")

            result = self.evaluate_attention(image_path, save_path)
            if result:
                results.append(result)
                status = "✓" if result['true_class'] == result['predicted_class'] else "✗"
                print(f"    {status} {result['true_class']} → {result['predicted_class']} "
                      f"(conf: {result['confidence']:.3f}) - {result['attention_quality']}")

        # Generate summary report
        self._generate_summary_report(results, output_dir)
        return results

    def _generate_summary_report(self, results, output_dir):
        """生成总结报告"""
        if not results:
            return

        correct_predictions = sum(1 for r in results if r['true_class'] == r['predicted_class'])
        accuracy = correct_predictions / len(results)

        print(f"\n📊 EVALUATION SUMMARY")
        print(f"=" * 50)
        print(f"Total images: {len(results)}")
        print(f"Correct predictions: {correct_predictions}")
        print(f"Accuracy: {accuracy:.3f}")
        print(f"\nAttention Quality Distribution:")

        quality_counts = {}
        for result in results:
            quality = result['attention_quality'].split(' ✓')[0].split(' ✗')[0]
            quality_counts[quality] = quality_counts.get(quality, 0) + 1

        for quality, count in quality_counts.items():
            print(f"  {quality}: {count} images")

        # Save summary
        summary_path = os.path.join(output_dir, 'evaluation_summary.txt')
        with open(summary_path, 'w') as f:
            f.write("Grad-CAM Evaluation Summary\n")
            f.write("=" * 40 + "\n\n")
            f.write(f"Total images evaluated: {len(results)}\n")
            f.write(f"Accuracy: {accuracy:.3f}\n\n")
            f.write("Attention Quality:\n")
            for quality, count in quality_counts.items():
                f.write(f"  {quality}: {count}\n")

        print(f"📄 Summary saved: {summary_path}")


def find_diverse_samples(config, samples_per_class=2):
    """查找多样化的样本"""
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
    """主评估函数"""
    print("Grad-CAM Model Evaluation")
    print("=" * 40)
    print("Focus: Is the model looking at RIGHT features?")
    print("=" * 40)

    config = TrainConfig()
    model_path = 'best_model.pth'

    if not os.path.exists(model_path):
        print(f"Model file not found: {model_path}")
        return

    # Initialize evaluator
    evaluator = EvaluationGradCAM(model_path, config)

    # Find diverse samples
    sample_images = find_diverse_samples(config, samples_per_class=2)

    if not sample_images:
        print("No test images found")
        return

    print(f"Found {len(sample_images)} sample images")

    # Batch evaluate
    results = evaluator.batch_evaluate(sample_images)

    print(f"\n🎉 Evaluation completed!")
    print("💡 Remember: Grad-CAM shows MODEL's perspective, not necessarily human intuition")


if __name__ == "__main__":
    main()