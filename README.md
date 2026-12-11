# A Convolutional Neural Network for the Classification of 4 types of Brain Tumors.

An automated deep learning pipeline developed for **ENGR 501** at the University of British Columbia (UBC). This project uses transfer learning with **ResNet-18** to classify brain MRI scans into 4 categories: **Glioma**, **Meningioma**, **Pituitary**, and **No Tumor**.

T1-weighted contrast-enhanced brain MRI scans were utilized for training and validation purposes. This is an experimental machine learning research project intended for educational and research purposes only. It is not a clinically validated diagnostic device and must not be used as a substitute for professional medical advice, diagnosis, or radiological interpretation. All predictions should be independently evaluated by a qualified healthcare professional.

---

## Project Overview

Manual radiological assessments of brain MRI scans are laborous and subject to variability. This project establishes a framework that automates feature extraction and diagnostic classification providing fast support for clinical workflows. 

### Workflow Overview

To execute the project pipeline, open **'model_execution.ipnb'** in **Google Colab** and enable a GPU hardware accelerator.

The notebook is partitioned into **Four modular code blocks** to allow for each phase of the pipeline to run independently.

- **Block 1** initiates the working directory and pulls the latest code from Github.
- **Block 2** installs required libraries, fetches the Kaggle dataset, and executes model training.
- **Block 3** runs test set evaluations and generates performace figures.
- **Block 4** launches the live, interactive Gradio clinical support app.

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                      model_execution.ipynb                              │
├─────────────────────────────────────────────────────────────────────────┤
│ [ Block 1 ] Clone Repository & Set Path                                 │
│             └─► !git clone ... -> %cd ... -> !git pull origin main      │
├─────────────────────────────────────────────────────────────────────────┤
│ [ Block 2 ] Install Dependencies, Fetch Data & Train Model              │
│             └─► !pip install kaggle -> python setup_dataset.py -> train │
├─────────────────────────────────────────────────────────────────────────┤
│ [ Block 3 ] Sync Code & Run Model Evaluation                            │
│             └─► !git pull origin main -> python src/evaluate.py         │
├─────────────────────────────────────────────────────────────────────────┤
│ [ Block 4 ] Launch Interactive Clinical GUI                             │
│             └─► python app.py                                           │
└─────────────────────────────────────────────────────────────────────────┘
```

---

### **Block 1: Repository Clone & Workspace Setup**
*Clones the repository, navigates into the project root directory, and pulls the latest main branch updates.*

```python
# Cell 1: Environment & Repository Initialization
!git clone https://github.com/moorebis1/brain_mri_classification
%cd brain_mri_classification
!git pull origin main
```

---

### **Block 2: Environment Setup, Dataset Ingestion & Model Training**
*Installs dependencies, downloads and partitions the Kaggle Brain MRI dataset (70% Train / 15% Val / 15% Test), and trains the ResNet-18 model.*

```python
# Cell 2: Data Pipeline & Model Training
!pip install -q kaggle
!python setup_dataset.py --target_dir ./data/processed
!python src/train.py --data_dir ./data/processed --epochs 25 --batch_size 32 --lr 0.001
```

---

### **Block 3: Model Evaluation & Metrics Log**
*Pulls recent evaluation script updates and runs complete test-set evaluation, generating confusion matrices, ROC curves, and classification metrics.*

```python
# Cell 3: Unbiased Model Evaluation
!git pull origin main
!python src/evaluate.py --data_dir ./data/processed --model_path models/best_model.pth --tumor_threshold 0.20
```

---

### **Block 4: Interactive Clinical GUI Application**
*Launches the interactive Gradio / Streamlit decision support interface directly inside Colab (or via public link) for real-time MRI scanning, threshold adjusting, and confidence visualization.*

```python
# Cell 4: Live Application Launcher
!python app.py
```

---

## 📊 Dataset & Data Pipeline

This project utilizes the Kaggle Brain Tumor MRI Benchmark Dataset, comprising 7,023 T1-weighted MRI slice images formatted across 4 sub-directories.

### Class Breakdown
| Class Name | Condition | Description |
| :--- | :--- | :--- |
| `glioma` | Glioma Tumor | Infiltrative primary brain tumor originating in glial cells |
| `meningioma` | Meningioma Tumor | Tumor arising from the meningeal membranes surrounding the brain |
| `pituitary` | Pituitary Tumor | Tumor located in the sellar region of the pituitary gland |
| `notumor` | Healthy Control | Normal control MRI scan with no detectable neoplastic anomaly |

### Data Split Directory Structure
```text
data/processed/
├── train/   (70% ~ 4,916 images)  --> Model weight optimization via Backprop
├── val/     (15% ~ 1,053 images)  --> Hyperparameter tuning & Checkpointing
└── test/    (15% ~ 1,054 images)  --> Final unbiased performance evaluation
```

---

## 🏗️ Model Architecture & Calibration

```text
Input MRI Image (224 × 224 × 3)
       │
       ▼
[ Data Augmentation: Random Flip, Rotation (15°), ColorJitter ]
       │
       ▼
[ ImageNet Normalization (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) ]
       │
       ▼
[ ResNet-18 Backbone ] 
  ├── Frozen: conv1, bn1, layer1, layer2
  ├── Unfrozen (lr * 0.01): layer3 (Mid-level spatial features)
  └── Unfrozen (lr * 0.1):  layer4 (Deep lesion/contrast features)
       │
       ▼
[ Global Adaptive Avg Pooling ] ──► (512-dim Feature Vector)
       │
       ▼
[ Regularized Classifier Head ]
  ├── Dropout (p = 0.3)
  └── Linear (512 -> 4)
       │
       ▼
[ Softmax Probabilities & Dynamic Threshold Rule ]
```

---

## 📁 Repository Structure

```text
brain_mri_classification/
│
├── README.md                   <-- Project documentation & portfolio landing page
├── requirements.txt            <-- Python dependencies (torch, kagglehub, gradio, etc.)
├── setup_dataset.py            <-- Automated Kaggle dataset fetcher & preprocessor
├── app.py                      <-- Interactive Gradio / Streamlit Web App launcher
├── run_pipeline.py             <-- Single-shot pipeline orchestration script
├── .gitignore                  <-- Git exclusions (datasets, weights, cache)
│
├── src/                        <-- Production PyTorch source modules
│   ├── __init__.py
│   ├── dataset.py              <-- Custom PyTorch Dataset & Augmentations
│   ├── model.py                <-- ResNet-18 fine-tuning architecture
│   ├── train.py                <-- Differential LR training & checkpointing loop
│   ├── evaluate.py             <-- Metric logging & confusion matrix generator
│   └── utils.py                <-- Plotting helpers & Grad-CAM visualization
│
├── models/                     <-- Trained weight storage
│   └── best_model.pth          <-- Saved PyTorch model checkpoint
│
└── figures/                    <-- Diagnostic plots for report & evaluation
    ├── confusion_matrix.png
    ├── accuracy_loss_curves.png
    └── gradcam_samples.png
```

---

## 🎓 Course Deliverables (ENGR 501)

This repository fulfills the project requirements for **ENGR 501** at UBC:
1. **GitHub Repository:** Production-ready code, complete README documentation, and reproducible scripts.
2. **Academic Report:** Full technical manuscript detailing network architecture, loss formulations, and clinical evaluation.
3. **Interactive Demo:** Live Web Application (`app.py`) for clinical decision support and real-time threshold testing.

---