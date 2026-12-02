# CM4126 Computer Vision — Skin Lesion Classification on HAM10000

**Student Name:** Juhi Shah  
**Student ID:** 2617188  
**Programme:** MSc Artificial Intelligence, Robert Gordon University  
**Module:** CM4126 Computer Vision (Coursework)  
**GitHub Repository:** [https://github.com/Juhishah510/CM4126-Skin-Lesion-Classification](https://github.com/Juhishah510/CM4126-Skin-Lesion-Classification)  
**Dataset Source & Download Time:** HAM10000 obtained from [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T) / [Zenodo Record 6553105](https://zenodo.org/record/6553105), downloaded on **13–15 November 2026** (images: `13 Nov 2026, 15:44`; metadata: `15 Nov 2026, 21:27`).  
**Benchmark Paper:** *dos Santos, E. et al. (2026)*. "Bridging Research and Practice: A Systematic Evaluation of Generalist and Dermatology-Specific Models in Clinical Skin Lesion Classification", *MICCAI 2026*, LNCS 16895 ([Paper](https://papers.miccai.org/miccai-2026/0132-Paper5997.html) | `arXiv:2610.03193`).

---

## Project Overview

This repository implements an end-to-end medical computer vision pipeline for **7-class skin lesion classification** using the public **HAM10000** dataset (10,015 dermoscopic images across `akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, and `vasc`; Tschandl, Rosendahl & Kittler, 2018).

Key components:
- **Main Deliverable Notebook:** [`notebooks/CM4126_JUHI_SHAH.ipynb`](notebooks/CM4126_JUHI_SHAH.ipynb) — fully executed (`[1]`–`[10]`), self-contained code, embedded visualizations, Grad-CAM maps, Harvard references, and Generative AI acknowledgement.
- **Stratified 70 / 15 / 15 Split:** `7,009` train / `1,503` validation / `1,503` held-out test images (`data/processed/`), preserving class proportions across all partitions (`~67%` `nv`, `11.1%` `mel`).
- **Baseline CNN (`BaselineCNN`):** 3-block PyTorch CNN (`3 → 32 → 64 → 128`) with Batch Normalization and Adaptive Average Pooling (`94,599` parameters).
- **Transfer Learning Models (`ResNet-18` & `ResNet-50`):** Two ImageNet-pretrained residual architectures trained with **inverse class-frequency weighted cross-entropy loss** to counter severe majority-class (`nv`) imbalance.
- **Explainability:** Grad-CAM saliency maps (`results/gradcam_sample.png`) verifying attention on lesion pigmentation rather than background artifacts.

---

## Held-Out Test Set Results (1,503 Images)

| Model | Test Accuracy | Weighted Precision | Weighted Recall | Weighted F1-Score | Macro F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline CNN** (from scratch) | **68.53%** | 0.5775 | 0.6853 | 0.6055 | 0.1892 |
| **ResNet-18** (Transfer Learning + Class Weights) | 63.94% | 0.7397 (+0.1622) | 0.6394 | 0.6759 (+0.0704) | 0.4568 |
| **ResNet-50** (Transfer Learning + Class Weights) | 66.53% | **0.7474** (+0.1699) | 0.6653 | **0.6936** (+0.0881) | **0.4778** |

- Transfer learning with inverse-frequency class weighting raised **Weighted Precision by +16.99%** (`0.5775 → 0.7474`), **Weighted F1 by +8.81%** (`0.6055 → 0.6936`), and **Macro F1 from `0.1892` to `0.4778`** (`ResNet-50`), enabling detection of rare and malignant classes (`akiec`, `bcc`, `df`, `mel`, `vasc`) that the unweighted baseline missed (`0.0000` F1).

---

## Repository Structure

```text
├── notebooks/
│   └── CM4126_JUHI_SHAH.ipynb   # Main executed coursework notebook
├── src/
│   ├── dataset.py                                # PyTorch HAM10000 Dataset
│   ├── transforms.py                             # Albumentations train/val pipelines
│   ├── models.py                                 # BaselineCNN & transfer learning backbones
│   ├── prepare_dataset.py                        # Stratified 70/15/15 CSV split generator
│   ├── train.py                                  # Training script
│   ├── evaluate.py                               # Test-set evaluation script
│   └── gradcam_visualize.py                      # Grad-CAM heatmap generator
├── scripts/
│   ├── setup_env.ps1                             # Python virtual environment setup
│   ├── download_ham10000.ps1                     # HAM10000 dataset download helper
│   ├── train_transfer_learning.py                # ResNet-18 weighted training script
│   ├── train_resnet50.py                         # ResNet-50 weighted training script
│   └── execute_and_populate_notebook.py          # Reproducible notebook runner
├── data/
│   └── processed/                                # Stratified train/val/test split CSVs
├── results/                                      # Exported charts, confusion matrices & Grad-CAM
├── requirements.txt                              # Python dependencies
├── GITHUB_LINK.txt                               # Repository URL & dataset provenance
├── .gitignore                                    # Excludes raw images, venv, and large weights
└── README.md
```

---

## Reproducibility & Setup

> **Note on Dataset & Large Checkpoints:** In accordance with dataset licensing and GitHub file-size limits, the raw HAM10000 JPEG images (`>2 GB`) and trained `.pth` checkpoint binaries are excluded from this repository.

1. **Install dependencies:**
   ```bash
   python -m venv .venv
   # Activate .venv, then:
   pip install -r requirements.txt
   ```
2. **Download HAM10000:**
   Download the HAM10000 dataset from [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T) or Kaggle and place the images in `data/raw/images/` and metadata in `data/raw/metadata.csv` (or run `scripts/download_ham10000.ps1`).
3. **Train models & reproduce notebook:**
   ```bash
   python src/prepare_dataset.py
   python src/train.py --model baseline --epochs 5
   python scripts/train_transfer_learning.py
   python scripts/train_resnet50.py
   python scripts/execute_and_populate_notebook.py notebooks/CM4126_JUHI_SHAH.ipynb
   ```

---

## Acknowledgement of Generative AI Use

Generative AI tools were used for support with understanding the assessment requirements, reviewing relevant literature, improving the organisation and clarity of written explanations, and assisting with proofreading. All implementation, experiments, model outputs and reported results have been done using the provided Jupyter notebook. I am responsible for verifying the accuracy of the content, code, references, and results provided in the submission (**Juhi Shah**, `2617188`).
