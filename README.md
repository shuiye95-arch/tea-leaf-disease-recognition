# Tea Leaf Disease Recognition with ResNet-50

Six-class tea leaf disease classification (Healthy, Algal leaf spot, Bud blight, Cercospora scab, Grey blight, Leaf blight) on a **self-collected field dataset**, built as my undergraduate thesis project.

基于 ResNet-50 的六类茶叶病害识别（本科毕业设计，自采田间数据集）。

> **Status: v1 (this commit) is the first baseline version.**
> It uses an image-level random split, which I later found to leak near-duplicate images between train and test.
> **v2** (leakage-free split, ablation with significance tests, Gradio app) will be pushed to this repo soon.

---

## Key finding: v1's 99.57% is inflated by data leakage

v1 reports **99.57%** test accuracy. While writing the thesis I found that this number cannot be trusted:

- The dataset already contained **offline-augmented copies**: each leaf is stored as the original plus about two flipped / rotated / brightness-shifted / noisy versions. The 8,787 images correspond to only **3,380 independent leaves**.
- An image-level random split (`data_aug.py` in v1) puts copies of the same leaf into both train and test: **83.8%** of test images have a copy of the same leaf in the training set.
- In v1 the split script was also run several times without clearing the output folder, so identical files ended up in different splits.

In v2 I group copies of the same leaf with a **rotation- and flip-invariant difference hash (dHash) + union-find**, split by leaf group with stratification, and check automatically that no duplicate crosses splits.

| Version | Split | Test accuracy |
|---|---|---|
| v1 (this commit) | Image-level random, with repeated-split duplicates | 99.57% (single run) |
| v2 | Image-level random, cleaned | 98.74% ± 0.23% (3 seeds) |
| v2 | **Leaf-group split, leakage-free** | **96.98% ± 0.42%** (3 seeds) |

The evaluation protocol changes accuracy by 1.76 points, more than any architecture change I tested (at most 0.53 points, not significant under McNemar's test).

---

## Model (v1)

- **Backbone:** ResNet-50 pretrained on ImageNet, fully fine-tuned
- **Triple attention** after layer2, layer3 and layer4: channel (SE), spatial (CBAM-style) and a second channel branch
- **Classification head:** multilayer perceptron with Dropout 0.5
- **Training:** Adam (lr 1e-3, weight decay 1e-4), cosine annealing (T_max = 50), 50 epochs, early stopping patience 15, batch size 32, input 224×224, online augmentation (flip, rotation, colour jitter, random crop) and MixUp

Code: [`models/resnet50_modified.py`](models/resnet50_modified.py), [`train_config.py`](train_config.py), [`train.py`](train.py)

## Results (v1, leaky split)

<p align="center">
  <img src="docs/confusion_matrix_normalized.png" width="480" alt="Normalized confusion matrix">
</p>

Grad-CAM shows the model attends to lesion regions rather than the background:

<p align="center">
  <img src="docs/gradcam_cercospora_scab.png" width="32%" alt="Grad-CAM Cercospora scab">
  <img src="docs/gradcam_leaf_blight.png" width="32%" alt="Grad-CAM Leaf blight">
  <img src="docs/gradcam_bud_blight.png" width="32%" alt="Grad-CAM Bud blight">
</p>

Per-class metrics: [`detailed_metrics.csv`](detailed_metrics.csv) · Full report: [`evaluation_report.json`](evaluation_report.json) · Training curves: [`training_history.json`](training_history.json)

---

## Project structure

```
├── main.py                        # Menu entry: preprocess / train / evaluate / confusion matrix / Grad-CAM
├── data_aug.py                    # v1 image-level split (leaky, see above)
├── train_config.py                # All hyperparameters
├── train.py                       # Training loop
├── eval.py                        # Test-set evaluation
├── confusion_matrix.py            # Confusion matrix and per-class metrics
├── grad_cam_vis.py                # Grad-CAM visualisation
├── gram2.py, confirmGoodmodel.py  # Improved Grad-CAM display and attention checks
├── model_quantization.py          # Model compression
├── tea_disease_detector_tkinter.py  # Desktop GUI
├── models/                        # Modified ResNet-50 and helpers
├── utils/data_loader.py           # Dataset and transforms
└── docs/                          # Figures for this README
```

## Usage

```bash
pip install -r requirements.txt

# Expected data layout (dataset not included):
# data/raw/<class name>/*.jpg

python main.py          # interactive menu
# or run each step:
python data_aug.py      # split into data/processed/{train,val,test}
python train.py         # saves best_model.pth
python eval.py
python confusion_matrix.py
python grad_cam_vis.py
python tea_disease_detector_tkinter.py   # GUI, needs best_model.pth or compressed_model.pth
```

**Not included:** the dataset (private, self-collected) and the trained weights (`.pth` files exceed GitHub's 100 MB limit).

## Roadmap (v2)

- [ ] Leakage-free leaf-group split with automatic leak detection
- [ ] Ablation: 4 variants × 3 seeds with McNemar tests
- [ ] Gradio app with Grad-CAM output
- [ ] FP16 export (90.0 MB → 45.1 MB, same accuracy)

## License

[MIT](LICENSE)
