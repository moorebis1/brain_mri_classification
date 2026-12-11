import os
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import streamlit as st
from torchvision import transforms
import matplotlib.pyplot as plt

# Import model architecture
from model import BrainMRIResNet18

# -----------------------------------------------------------------------------
# 1. Page Configuration & Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Brain MRI Tumor Classifier",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🧠 Brain MRI Multi-Class Tumor Classifier")
st.markdown("""
This interactive clinical decision-support app uses a fine-tuned **ResNet-18** model to detect and classify brain MRI scans into four diagnostic categories:
* **Glioma**
* **Meningioma**
* **Pituitary Tumor**
* **No Tumor (Healthy Control)**
""")

# -----------------------------------------------------------------------------
# 2. Model Loading (Cached for fast performance)
# -----------------------------------------------------------------------------
@st.cache_resource
def load_trained_model(model_path="models/best_model.pth"):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = BrainMRIResNet18(num_classes=4, freeze_backbone=False)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)
        model.eval()
        return model, device, True
    else:
        return None, device, False

model, device, model_loaded = load_trained_model()

# -----------------------------------------------------------------------------
# 3. Sidebar Controls
# -----------------------------------------------------------------------------
st.sidebar.header("⚙️ Clinical Configuration")

tumor_threshold = st.sidebar.slider(
    "Tumor Flagging Threshold (P_tumor)",
    min_value=0.05,
    max_value=0.50,
    value=0.20,
    step=0.05,
    help="Lower threshold increases sensitivity to catch borderline tumors (reduces False Negatives)."
)

st.sidebar.markdown("""
---
### 📊 Model Info
* **Backbone:** ResNet-18 (`layer4` fine-tuned)
* **Optimization:** Asymmetric Loss Weighting (`1.5` Tumor / `0.4` Healthy)
* **Input Resolution:** 224 × 224 RGB
""")

# -----------------------------------------------------------------------------
# 4. Image Preprocessing Transformation
# -----------------------------------------------------------------------------
def transform_image(image):
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    return preprocess(image).unsqueeze(0)

# Class labels in alphabetical order (matching PyTorch DataLoader order)
CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']
NOTUMOR_IDX = CLASS_NAMES.index('notumor')

# -----------------------------------------------------------------------------
# 5. Main Uploader & Inference Logic
# -----------------------------------------------------------------------------
if not model_loaded:
    st.warning("⚠️ Weights file `models/best_model.pth` not found. Please place your trained model weights in the `models/` directory.")

uploaded_file = st.file_uploader("Upload a Brain MRI Scan (.png, .jpg, .jpeg)", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    col1, col2 = st.columns([1, 1.2])
    
    # Read & Display Input Image
    raw_image = Image.open(uploaded_file).convert("RGB")
    
    with col1:
        st.subheader("Uploaded MRI Scan")
        st.image(raw_image, use_container_width=True)
    
    if model_loaded:
        # Preprocess & Run Forward Pass
        tensor_img = transform_image(raw_image).to(device)
        with torch.no_grad():
            outputs = model(tensor_img)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
        
        # Apply Threshold Logic
        raw_pred_idx = int(np.argmax(probs))
        prob_notumor = probs[NOTUMOR_IDX]
        prob_tumor = 1.0 - prob_notumor
        
        if raw_pred_idx == NOTUMOR_IDX and prob_tumor >= tumor_threshold:
            tumor_probs = probs.copy()
            tumor_probs[NOTUMOR_IDX] = -1.0
            final_pred_idx = int(np.argmax(tumor_probs))
            flagged_override = True
        else:
            final_pred_idx = raw_pred_idx
            flagged_override = False
            
        final_class = CLASS_NAMES[final_pred_idx].capitalize()
        final_confidence = probs[final_pred_idx] * 100.0

        with col2:
            st.subheader("Diagnostic Results")
            
            # Status Banner
            if final_pred_idx == NOTUMOR_IDX:
                st.success(f"### Result: **{final_class}** (Healthy Scan)")
            else:
                if flagged_override:
                    st.error(f"### Result: **{final_class}** (Flagged via Threshold Rule P_tumor >= {tumor_threshold:.2f})")
                else:
                    st.error(f"### Result: **{final_class}** (Tumor Detected)")
            
            # Key Metrics
            m1, m2 = st.columns(2)
            m1.metric("Predicted Class", final_class)
            m2.metric("Tumor Probability", f"{prob_tumor * 100.0:.1f}%")

            # Probability Breakdown Chart
            st.subheader("Class Probability Distribution")
            fig, ax = plt.subplots(figsize=(6, 3))
            colors = ['#d9534f' if c != 'notumor' else '#5cb85c' for c in CLASS_NAMES]
            bars = ax.barh([c.capitalize() for c in CLASS_NAMES], probs * 100.0, color=colors)
            ax.set_xlabel("Probability (%)")
            ax.set_xlim(0, 100)
            for bar in bars:
                width = bar.get_width()
                ax.text(width + 1.5, bar.get_y() + bar.get_height()/2, f'{width:.1f}%', ha='left', va='center', fontsize=9)
            plt.tight_layout()
            st.pyplot(fig)