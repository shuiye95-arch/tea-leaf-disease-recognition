import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import os
import sys
from tqdm import tqdm
import pandas as pd

# Add project root directory to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.resnet50_modified import ModifiedResNet50
from train_config import TrainConfig
from utils.data_loader import TeaDiseaseDataset, get_data_transforms
from torch.utils.data import DataLoader


class ConfusionMatrixAnalyzer:
    """Confusion Matrix Analyzer"""

    def __init__(self, model_path, config):
        self.config = config
        self.device = torch.device(config.device)
        self.model_path = model_path

        # Load model
        self.model = ModifiedResNet50(
            num_classes=config.num_classes,
            dropout_rate=config.dropout_rate,
            use_attention=config.use_triple_attention
        ).to(self.device)

        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        print(f"✅ Model loaded: {model_path}")
        print(f"📊 Validation accuracy: {checkpoint['metrics']['val_acc']:.2f}%")

    def generate_confusion_matrix(self, data_loader, save_path='confusion_matrix.png', normalize=True):
        """Generate confusion matrix"""
        all_predictions = []
        all_labels = []
        all_probabilities = []

        print("🔍 Collecting predictions...")
        with torch.no_grad():
            for inputs, labels in tqdm(data_loader, desc='Predicting'):
                inputs = inputs.to(self.device)
                outputs = self.model(inputs)
                probabilities = torch.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs, 1)

                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.numpy())
                all_probabilities.extend(probabilities.cpu().numpy())

        # Calculate confusion matrix
        cm = confusion_matrix(all_labels, all_predictions)

        if normalize:
            # Normalize confusion matrix (by row)
            cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            cm_display = cm_normalized
            fmt = '.2f'
            title_suffix = ' (Normalized)'
        else:
            cm_display = cm
            fmt = 'd'
            title_suffix = ''

        # Create visualization
        self._plot_confusion_matrix(
            cm_display,
            self.config.class_names,
            title_suffix=title_suffix,
            save_path=save_path,
            fmt=fmt
        )

        # Calculate detailed metrics
        self._calculate_detailed_metrics(all_labels, all_predictions, cm)

        return cm, all_predictions, all_labels

    def _plot_confusion_matrix(self, cm, class_names, title_suffix='', save_path='confusion_matrix.png', fmt='.2f'):
        """Plot confusion matrix"""
        plt.figure(figsize=(12, 10))

        # Create heatmap
        sns.heatmap(cm,
                    annot=True,
                    fmt=fmt,
                    cmap='Blues',
                    xticklabels=class_names,
                    yticklabels=class_names,
                    cbar_kws={'shrink': 0.8},
                    annot_kws={'size': 16})  # 修改：增大热图中数字的字体大小

        plt.title(f'Tea Disease Detection Confusion Matrix{title_suffix}\n',
                  fontsize=20, fontweight='bold', pad=20)  # 修改：增大标题字体大小
        plt.xlabel('Predicted Label', fontsize=16, labelpad=10)  # 修改：增大x轴标签字体大小
        plt.ylabel('True Label', fontsize=16, labelpad=10)  # 修改：增大y轴标签字体大小

        # Adjust label orientation
        plt.xticks(rotation=45, ha='right', fontsize=14)  # 修改：增大x轴刻度字体大小
        plt.yticks(rotation=0, fontsize=14)  # 修改：增大y轴刻度字体大小

        # Add grid lines
        plt.gca().set_facecolor('white')
        plt.grid(False)

        plt.tight_layout()

        # Save image
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.show()

        print(f"✅ Confusion matrix saved: {save_path}")

    def _calculate_detailed_metrics(self, true_labels, predictions, cm):
        """Calculate detailed metrics"""
        # Class accuracy
        class_accuracy = cm.diagonal() / cm.sum(axis=1)

        # Precision, recall, F1-score
        from sklearn.metrics import precision_score, recall_score, f1_score

        precision_per_class = precision_score(true_labels, predictions, average=None)
        recall_per_class = recall_score(true_labels, predictions, average=None)
        f1_per_class = f1_score(true_labels, predictions, average=None)

        # Overall metrics
        accuracy = np.mean(true_labels == predictions)
        macro_precision = precision_score(true_labels, predictions, average='macro')
        macro_recall = recall_score(true_labels, predictions, average='macro')
        macro_f1 = f1_score(true_labels, predictions, average='macro')

        # Print results
        print("\n" + "=" * 80)
        print("Detailed Performance Metrics")
        print("=" * 80)

        print(f"\n📊 Overall Metrics:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Macro Precision: {macro_precision:.4f}")
        print(f"  Macro Recall: {macro_recall:.4f}")
        print(f"  Macro F1-Score: {macro_f1:.4f}")

        print(f"\n📈 Per-Class Metrics:")
        metrics_df = pd.DataFrame({
            'Class': self.config.class_names,
            'Accuracy': class_accuracy,
            'Precision': precision_per_class,
            'Recall': recall_per_class,
            'F1-Score': f1_per_class,
            'Sample Count': cm.sum(axis=1)
        })

        # Set display options
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', None)
        print(metrics_df.round(4))

        # Save detailed results
        metrics_df.to_csv('detailed_metrics.csv', index=False, encoding='utf-8')
        print(f"\n✅ Detailed metrics saved: detailed_metrics.csv")

        # Print classification report
        print(f"\n📋 Classification Report:")
        print(classification_report(true_labels, predictions,
                                    target_names=self.config.class_names,
                                    digits=4))

    def analyze_misclassifications(self, data_loader, predictions, true_labels, top_k=10):
        """Analyze misclassified samples"""
        misclassified_indices = np.where(np.array(predictions) != np.array(true_labels))[0]

        if len(misclassified_indices) == 0:
            print("🎉 No misclassified samples!")
            return

        print(f"\n🔍 Analyzing {len(misclassified_indices)} misclassified samples:")

        # Collect misclassified samples
        misclassified_samples = []
        for idx in misclassified_indices[:top_k]:
            true_class = self.config.class_names[true_labels[idx]]
            predicted_class = self.config.class_names[predictions[idx]]
            misclassified_samples.append({
                'index': idx,
                'true_class': true_class,
                'predicted_class': predicted_class
            })

        # Print misclassified samples
        print(f"\nTop {min(top_k, len(misclassified_samples))} misclassifications:")
        for i, sample in enumerate(misclassified_samples):
            print(
                f"  {i + 1}. Sample {sample['index']}: True='{sample['true_class']}', Predicted='{sample['predicted_class']}'")

        # Analyze most common misclassification pairs
        error_pairs = {}
        for true, pred in zip(true_labels, predictions):
            if true != pred:
                pair = (self.config.class_names[true], self.config.class_names[pred])
                error_pairs[pair] = error_pairs.get(pair, 0) + 1

        # Sort by frequency
        sorted_errors = sorted(error_pairs.items(), key=lambda x: x[1], reverse=True)

        print(f"\n🔀 Most common misclassification pairs:")
        for (true_class, pred_class), count in sorted_errors[:5]:
            print(f"  {true_class} → {pred_class}: {count} times")

        return misclassified_samples


def create_comparison_confusion_matrix(model_paths, config, data_loader, save_path='comparison_confusion_matrix.png'):
    """Create comparison confusion matrix for multiple models"""
    fig, axes = plt.subplots(1, len(model_paths), figsize=(6 * len(model_paths), 5))
    if len(model_paths) == 1:
        axes = [axes]

    for i, model_path in enumerate(model_paths):
        # Load model
        model = ModifiedResNet50(
            num_classes=config.num_classes,
            dropout_rate=config.dropout_rate
        ).to(config.device)

        checkpoint = torch.load(model_path, map_location=config.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        # Collect predictions
        all_predictions = []
        all_labels = []

        with torch.no_grad():
            for inputs, labels in data_loader:
                inputs = inputs.to(config.device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs, 1)

                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.numpy())

        # Calculate confusion matrix
        cm = confusion_matrix(all_labels, all_predictions)
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

        # Plot subplot
        sns.heatmap(cm_normalized,
                    annot=True,
                    fmt='.2f',
                    cmap='Blues',
                    xticklabels=config.class_names,
                    yticklabels=config.class_names,
                    ax=axes[i],
                    cbar_kws={'shrink': 0.8},
                    annot_kws={'size': 14})  # 修改：增大热图中数字的字体大小

        model_name = os.path.basename(model_path).replace('.pth', '')
        accuracy = np.mean(np.array(all_predictions) == np.array(all_labels))
        axes[i].set_title(f'{model_name}\nAccuracy: {accuracy:.3f}', fontsize=16)  # 修改：增大子图标题字体大小
        axes[i].set_xlabel('Predicted Label', fontsize=14)  # 修改：增大x轴标签字体大小
        axes[i].set_ylabel('True Label', fontsize=14)  # 修改：增大y轴标签字体大小
        axes[i].tick_params(axis='x', rotation=45, labelsize=12)  # 修改：增大x轴刻度字体大小
        axes[i].tick_params(axis='y', rotation=0, labelsize=12)  # 修改：增大y轴刻度字体大小

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

    print(f"✅ Comparison confusion matrix saved: {save_path}")


def main():
    """Main function: Generate confusion matrix"""
    print("=" * 60)
    print("       Confusion Matrix Analysis")
    print("=" * 60)

    # Load configuration
    config = TrainConfig()

    # Check if model file exists
    model_path = 'best_model.pth'
    if not os.path.exists(model_path):
        print(f"❌ Model file not found: {model_path}")
        print("Please run the training script first")
        return

    # Create data loader
    _, test_transform = get_data_transforms()
    test_dataset = TeaDiseaseDataset(
        os.path.join(config.data_dir, 'test'),
        config.class_names,
        transform=test_transform
    )
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)

    # Create analyzer
    analyzer = ConfusionMatrixAnalyzer(model_path, config)

    # Generate confusion matrix
    cm, predictions, true_labels = analyzer.generate_confusion_matrix(
        test_loader,
        save_path='confusion_matrix_normalized.png',
        normalize=True
    )

    # Also generate non-normalized confusion matrix
    analyzer.generate_confusion_matrix(
        test_loader,
        save_path='confusion_matrix_raw.png',
        normalize=False
    )

    # Analyze misclassifications
    analyzer.analyze_misclassifications(test_loader, predictions, true_labels)

    print("\n🎉 Confusion matrix analysis completed!")


if __name__ == "__main__":
    main()