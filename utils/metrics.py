import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix


@torch.no_grad()
def predict(model, data_loader, device):
    """返回 (labels, preds, probs) 三个 numpy 数组"""
    model.eval()
    labels, preds, probs = [], [], []
    for inputs, targets in data_loader:
        outputs = model(inputs.to(device))
        p = torch.softmax(outputs.float(), dim=1)
        probs.append(p.cpu().numpy())
        preds.append(p.argmax(1).cpu().numpy())
        labels.append(np.asarray(targets))
    return np.concatenate(labels), np.concatenate(preds), np.concatenate(probs)


def compute_metrics(labels, preds, class_names):
    """总体指标同时给出 macro（各类平均，类别不均衡时更公平）和 weighted 两种平均方式"""
    n = len(class_names)
    p_m, r_m, f_m, _ = precision_recall_fscore_support(labels, preds, average='macro', labels=range(n), zero_division=0)
    p_w, r_w, f_w, _ = precision_recall_fscore_support(labels, preds, average='weighted', labels=range(n), zero_division=0)
    p_c, r_c, f_c, s_c = precision_recall_fscore_support(labels, preds, average=None, labels=range(n), zero_division=0)
    return {
        'num_samples': int(len(labels)),
        'accuracy': float(accuracy_score(labels, preds)),
        'macro_precision': float(p_m), 'macro_recall': float(r_m), 'macro_f1': float(f_m),
        'weighted_precision': float(p_w), 'weighted_recall': float(r_w), 'weighted_f1': float(f_w),
        'per_class': {
            c: {'precision': float(p_c[i]), 'recall': float(r_c[i]), 'f1_score': float(f_c[i]), 'support': int(s_c[i])}
            for i, c in enumerate(class_names)
        },
        'confusion_matrix': confusion_matrix(labels, preds, labels=range(n)).tolist(),
    }
