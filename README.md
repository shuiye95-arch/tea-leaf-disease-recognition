# Tea Leaf Disease Recognition: Leakage-Free Evaluation of ResNet-50

Six-class tea leaf disease classification (Healthy, Algal leaf spot, Bud blight, Cercospora scab, Grey blight, Leaf blight) on a **self-collected field dataset**. This was my undergraduate thesis project.

基于 ResNet-50 的六类茶叶病害识别（本科毕业设计，自采田间数据集）。重点是数据泄漏的发现与无泄漏评估。

---

## Key finding: a random image split inflates accuracy

The dataset has **8,787 images but only 3,380 independent leaves**: most leaves are stored as the original plus two offline-augmented copies (flip / rotation / brightness / noise). With an image-level random split, **83.8% of test images have a copy of the same leaf in the training set**.

I group copies of the same leaf with a **rotation- and flip-invariant difference hash (dHash) plus union-find**, then split by leaf group (70 / 15 / 15, stratified by class). An automatic check confirms that no near-duplicate crosses splits.

Same baseline, same training settings, 3 seeds each:

| Split | Test accuracy | Macro-F1 |
|---|---|---|
| Image-level random (leaky) | 98.74% ± 0.23% | 98.58% ± 0.32% |
| **Leaf-group split (leakage-free)** | **96.98% ± 0.42%** | **96.54% ± 0.38%** |

The leaky protocol overstates accuracy by **1.76 points** and understates the error rate by about 58%. That gap is larger than any architecture change I tested.

Split details: [`data/split_summary.json`](data/split_summary.json) · per-image assignment and leaf group: [`data/split_manifest.csv`](data/split_manifest.csv)

---

## Ablation (leakage-free split, 3 seeds)

| Model | Params (M) | Test accuracy | Macro-F1 |
|---|---|---|---|
| ResNet-50 baseline | 23.52 | **96.98 ± 0.42** | **96.54 ± 0.38** |
| + improved classification head | 26.14 | 96.45 ± 0.33 | 96.09 ± 0.27 |
| + triple attention | 26.96 | 96.58 ± 0.70 | 96.13 ± 0.63 |
| + triple attention + head (full) | 29.58 | 96.70 ± 0.45 | 96.23 ± 0.42 |

**McNemar's test** on paired test predictions (per seed and on 3-seed majority votes) finds **no significant improvement** from either module. On majority votes, the full model and the baseline make exactly the same number of errors (p = 1.0). See [`ablation_results/significance_table.md`](ablation_results/significance_table.md).

Why the modules do not help: the pretrained features are already strong for this task, the attention branches are added without a residual path and can disturb pretrained features, and the remaining errors are concentrated in visually similar classes.

### Model and training

- ResNet-50 pretrained on ImageNet, fully fine-tuned
- Triple attention (channel SE + spatial + a second channel branch) after layer2 to layer4, and an MLP head with Dropout 0.5 (ablation variants)
- Adam (lr 1e-3, weight decay 1e-4), cosine annealing, 50 epochs, early stopping (patience 15), batch size 32, 224×224
- Online augmentation (flip, rotation, colour jitter, random crop) and MixUp (α = 0.2, applied to 50% of batches)
- CUDA mixed precision when available (device order: CUDA → MPS → CPU)

Code: [`models/resnet50_modified.py`](models/resnet50_modified.py), [`train_config.py`](train_config.py), [`train.py`](train.py), [`xiaorongDUIBI.py`](xiaorongDUIBI.py) (ablation), [`significance_test.py`](significance_test.py)

---

## Results

<p align="center">
  <img src="docs/confusion_matrix_normalized.png" width="520" alt="Normalized confusion matrix">
</p>

Grad-CAM on the final feature maps shows the model attending to lesion regions rather than the background:

<p align="center">
  <img src="docs/gradcam_cercospora_scab.png" width="32%" alt="Grad-CAM Cercospora scab">
  <img src="docs/gradcam_leaf_blight.png" width="32%" alt="Grad-CAM Leaf blight">
  <img src="docs/gradcam_bud_blight.png" width="32%" alt="Grad-CAM Bud blight">
</p>

Per-class metrics: [`detailed_metrics.csv`](detailed_metrics.csv) · full report: [`evaluation_report.json`](evaluation_report.json)

---

## Deployment

| Format | Size | Test accuracy | CPU latency / image |
|---|---|---|---|
| FP32 weights | 90.0 MB | 96.53% | 34.2 ms |
| **FP16 weights (used by the app)** | **45.1 MB** | **96.53%** | 28.4 ms |
| INT8 dynamic quantization | 90.0 MB | 96.53% | 25.2 ms |

Single model, seed 42. INT8 dynamic quantization only covers the final linear layer, so it does not shrink the file. While profiling I also found weight decay had pushed some weights into **denormal floats**, which made CPU inference about 3× slower. Zeroing them (`zero_denormals` in [`models/model_utils.py`](models/model_utils.py)) fixes the slowdown without changing any prediction. Full report: [`compression_report.md`](compression_report.md).

[`app_gradio.py`](app_gradio.py) is an offline web app: upload a leaf photo and get the predicted class, confidence and a Grad-CAM heat map.

---

## Usage

```bash
pip install -r requirements.txt
# Dataset not included. Expected layout: data/raw/<class name>/*.jpg

python data_aug.py                      # leaf-group split into data/processed + leak check
python data_aug.py --verify-only        # check an existing split for leakage
python train.py --variant baseline      # train, saves best_model.pth
python eval.py
python confusion_matrix.py
python grad_cam_vis.py
python xiaorongDUIBI.py --seeds 42 43 44   # ablation: 4 variants x 3 seeds
python significance_test.py                # McNemar tests on the ablation runs
python model_quantization.py               # FP32 / FP16 / INT8 comparison
python app_gradio.py                       # offline web app
```

Leakage comparison:

```bash
python data_aug.py --mode image
python xiaorongDUIBI.py --variants baseline --seeds 42 43 44 \
  --data-dir data/processed_image_split --result-dir ablation_results_image_split
```

**Not included:** the dataset (private, self-collected) and trained weights (`.pth` files are too large for GitHub).

## Project structure

```
├── data_aug.py               # leaf-group split (dHash + union-find) and leak check
├── train.py, train_config.py # training
├── xiaorongDUIBI.py          # ablation runner
├── significance_test.py      # McNemar tests
├── eval.py, confusion_matrix.py, utils/metrics.py
├── grad_cam_vis.py, gram2.py # Grad-CAM
├── model_quantization.py     # FP32 / FP16 / INT8 export and benchmark
├── app_gradio.py             # offline web app
├── tea_disease_detector_tkinter.py  # desktop GUI
├── models/                   # ResNet-50 variants and loading helpers
├── ablation_results/         # per-run summaries, predictions, tables
├── ablation_results_image_split/   # leaky-split baseline for comparison
└── docs/                     # figures for this README
```

The first version (image-level split, 99.57% test accuracy inflated by leakage) is kept in this repository's commit history.

## License

[MIT](LICENSE)
