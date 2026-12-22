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


class MultiPanelGradCAM:
    """多面板Grad-CAM可视化"""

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

        # Target layer
        self.target_layer = self.model.backbone.layer4[-1].conv3

        # Data preprocessing
        _, self.val_transform = get_data_transforms()

        print("✅ Multi-panel Grad-CAM initialized")

    def generate_multi_panel(self, image_path, save_path=None):
        """Generate multi-panel visualization"""
        try:
            # Load image
            image = Image.open(image_path).convert('RGB')
            original = np.array(image)
            image_name = os.path.basename(image_path)

            # Preprocess
            input_tensor = self.val_transform(image).unsqueeze(0).to(self.device)

            # Register hooks
            gradients = []
            activations = []

            def forward_hook(module, input, output):
                activations.append(output.detach())

            def backward_hook(module, grad_input, grad_output):
                gradients.append(grad_output[0].detach())

            forward_handle = self.target_layer.register_forward_hook(forward_hook)
            backward_handle = self.target_layer.register_backward_hook(backward_hook)

            # Forward pass
            outputs = self.model(input_tensor)
            target_class = outputs.argmax(dim=1).item()
            confidence = F.softmax(outputs, dim=1)[0, target_class].item()

            # Backward pass
            one_hot = torch.zeros_like(outputs)
            one_hot[0, target_class] = 1

            self.model.zero_grad()
            outputs.backward(gradient=one_hot, retain_graph=True)

            # Generate CAM
            if activations and gradients:
                act = activations[0].cpu()
                grad = gradients[0].cpu()

                # Calculate weights and CAM
                weights = torch.mean(grad, dim=(2, 3), keepdim=True)
                cam = torch.sum(weights * act, dim=1, keepdim=True)
                cam = F.relu(cam)
                cam_raw = cam.squeeze().numpy()

                # Enhance CAM for visualization
                if cam_raw.max() > cam_raw.min():
                    p_low, p_high = np.percentile(cam_raw, [5, 95])
                    cam_enhanced = np.clip(cam_raw, p_low, p_high)
                    cam_enhanced = (cam_enhanced - p_low) / (p_high - p_low + 1e-8)
                    cam_enhanced = np.power(cam_enhanced, 0.7)
                    cam = cam_enhanced
                else:
                    cam = cam_raw

                # Create multi-panel visualization
                self._create_multi_panel(
                    original, cam, cam_raw,
                    self.config.class_names[target_class],
                    confidence, image_name, save_path
                )

                # Cleanup hooks
                forward_handle.remove()
                backward_handle.remove()

                return {
                    'predicted_class': self.config.class_names[target_class],
                    'confidence': confidence,
                    'cam_range': [float(cam_raw.min()), float(cam_raw.max())]
                }

            # Cleanup hooks
            forward_handle.remove()
            backward_handle.remove()
            return None

        except Exception as e:
            print(f"❌ Error: {e}")
            return None

    def _create_multi_panel(self, original, cam, cam_raw, predicted_class, confidence, image_name, save_path):
        """Create multi-panel visualization"""
        # Create figure with subplots
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))

        # 1. Original Image
        axes[0, 0].imshow(original)
        axes[0, 0].set_title('Original Image', fontsize=14, fontweight='bold')
        axes[0, 0].axis('off')

        # 2. Grad-CAM Overlay
        h, w = original.shape[:2]
        cam_resized = cv2.resize(cam, (w, h))
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        superimposed = (heatmap_rgb * 0.4 + original * 0.6).astype(np.uint8)

        axes[0, 1].imshow(superimposed)
        axes[0, 1].set_title(f'Grad-CAM Overlay\nConfidence: {confidence:.3f}',
                             fontsize=14, fontweight='bold')
        axes[0, 1].axis('off')

        # 3. Raw CAM (7x7)
        im3 = axes[0, 2].imshow(cam_raw, cmap='jet')
        axes[0, 2].set_title('Raw CAM (7x7)', fontsize=14, fontweight='bold')
        axes[0, 2].axis('off')
        plt.colorbar(im3, ax=axes[0, 2], fraction=0.046, pad=0.04)

        # 4. Heatmap Only
        heatmap_only = cv2.resize(cam, (w, h))
        im4 = axes[1, 0].imshow(heatmap_only, cmap='jet')
        axes[1, 0].set_title('Heatmap Only', fontsize=14, fontweight='bold')
        axes[1, 0].axis('off')
        plt.colorbar(im4, ax=axes[1, 0], fraction=0.046, pad=0.04)

        # 5. Unscaled CAM (224x224)
        cam_224 = cv2.resize(cam, (224, 224))
        im5 = axes[1, 1].imshow(cam_224, cmap='jet')
        axes[1, 1].set_title('Unscaled CAM (224x224)', fontsize=14, fontweight='bold')
        axes[1, 1].axis('off')
        plt.colorbar(im5, ax=axes[1, 1], fraction=0.046, pad=0.04)

        # 6. Prediction Info
        axes[1, 2].axis('off')
        info_text = (
            f"Predicted: {predicted_class}\n"
            f"Confidence: {confidence:.3f}\n"
            f"Image: {image_name}\n"
            f"CAM Range: [{cam_raw.min():.4f}, {cam_raw.max():.4f}]"
        )
        axes[1, 2].text(0.1, 0.5, info_text, fontsize=14,
                        verticalalignment='center', fontweight='bold',
                        bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
            print(f"✅ Saved: {save_path}")

        plt.close(fig)

    def process_multiple_images(self, image_paths, output_dir='multipanel_results'):
        """Process multiple images and save multi-panel results"""
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        results = []

        for i, image_path in enumerate(image_paths):
            print(f"Processing {i + 1}/{len(image_paths)}: {os.path.basename(image_path)}")

            # Generate save path
            base_name = os.path.basename(image_path).split('.')[0]
            save_path = os.path.join(output_dir, f"{base_name}_multipanel.png")

            # Generate multi-panel visualization
            result = self.generate_multi_panel(image_path, save_path)

            if result:
                results.append(result)
                print(f"  ✅ {result['predicted_class']} (conf: {result['confidence']:.3f})")
            else:
                print(f"  ❌ Failed")

        print(f"\n🎉 Processed {len(results)}/{len(image_paths)} images successfully")
        return results


def find_sample_images(config, samples_per_class=1):
    """Find sample images from test set"""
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
    """Main function - Multi-panel Grad-CAM"""
    print("Multi-panel Grad-CAM Visualization")
    print("=" * 40)

    config = TrainConfig()
    model_path = 'best_model.pth'

    if not os.path.exists(model_path):
        print(f"Model file not found: {model_path}")
        return

    # Initialize Grad-CAM
    gradcam = MultiPanelGradCAM(model_path, config)

    # Find sample images
    sample_images = find_sample_images(config, samples_per_class=2)

    if not sample_images:
        print("No test images found")
        return

    print(f"Found {len(sample_images)} sample images")

    # Process all images
    results = gradcam.process_multiple_images(sample_images)

    # Print summary
    print("\n" + "=" * 40)
    print("SUMMARY")
    print("=" * 40)
    for result in results:
        print(f"- {result['predicted_class']}: {result['confidence']:.3f}")

    print(f"\n✅ All results saved in 'multipanel_results' folder")


if __name__ == "__main__":
    main()