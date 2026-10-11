# A Convolutional Neural Network for the Classification of 4 types of Brain Tumors.

An automated deep learning pipeline developed for **ENGR 501** at the University of British Columbia (UBC). This project uses transfer learning with **ResNet-18** to classify brain MRI scans into 4 categories: **Glioma**, **Meningioma**, **Pituitary**, and **No Tumor**.

---

## Quick Start

### 1\. Environment Setup

```
git clone https://github.com/moorebis1/brain_mri_classification.git
cd engr501-brain-mri-classification

conda create -n engr501 python=3.10 -y
conda activate engr501
pip install -r requirements.txt

```

### 2\. Dataset Setup

Download the Kaggle Brain Tumor MRI Dataset and place it in `./data/raw/`.

Run data splitting (70% Train / 15% Val / 15% Test):

```
python src/dataset.py --input_dir ./data/raw --output_dir ./data/processed

```

### 3\. Train &amp; Evaluate

```
# Train model
python src/train.py --epochs 15 --batch_size 32

# Evaluate test set
python src/evaluate.py --model_path models/best_model.pth

```

---

## Dataset &amp; Model Overview

* **Classes (4):** `glioma`, `meningioma`, `pituitary`, `notumor`
* **Model Backbone:** ResNet-18 (Pre-trained on ImageNet)
* **Classifier Head:** `Dropout(p=0.3) -&gt; Linear(512, 4)`
* **Loss &amp; Optimizer:** Cross-Entropy Loss + Adam (`lr=0.001`)
* **Target Performance:** \~96.5% Test Accuracy

---

## Repository Layout

```
├── data/              # Dataset directory (ignored in Git)
├── notebooks/         # Jupyter / Colab notebooks
├── src/               # Core PyTorch code (dataset, model, train, evaluate)
├── models/            # Model checkpoints (.pth)
├── README.md          # Project documentation
└── requirements.txt   # Python dependencies

```

---
