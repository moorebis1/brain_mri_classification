import os
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import gradio as gr
from torchvision import transforms

# Import model architecture (supports both local and package structure)
try:
    from model import BrainMRIResNet18
except ImportError:
    from src.model import BrainMRIResNet18

# -----------------------------------------------------------------------------
# 1. Device Setup & Global Constants
# -----------------------------------------------------------------------------
class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']
notumor_idx = class_names.index('notumor')

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# -----------------------------------------------------------------------------
# 2. Model Initialization & Weight Loading
# -----------------------------------------------------------------------------
def load_trained_model(model_path="models/best_model.pth"):
    model = BrainMRIResNet18(num_classes=4, freeze_backbone=False)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)
        model.eval()
        return model, True
    else:
        model.to(device)
        model.eval()
        return model, False

model, model_loaded = load_trained_model()

# -----------------------------------------------------------------------------
# 3. Preprocessing Pipeline
# -----------------------------------------------------------------------------
def transform_image(image):
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    return preprocess(image).unsqueeze(0)

# -----------------------------------------------------------------------------
# 4. Inference & Dynamic Decision Logic
# -----------------------------------------------------------------------------
def predict_mri(image, threshold=0.20, temperature=1.5):
    if image is None:
        return {}, "Please upload a valid brain MRI scan."
    
    if not model_loaded:
        return {}, "Model weights file (`models/best_model.pth`) not found. Please train the model first."
        
    tensor_img = transform_image(image).to(device)
    with torch.no_grad():
        outputs = model(tensor_img)
        # Apply Temperature Scaling prior to Softmax calculation
        scaled_logits = outputs / float(temperature)
        probs = torch.softmax(scaled_logits, dim=1).cpu().numpy()[0]
    
    # Class probability dictionary for gr.Label visualization
    prob_dict = {class_names[i].capitalize(): float(probs[i]) for i in range(len(class_names))}
    
    # Dynamic Decision Threshold & Flagging Logic
    prob_notumor = probs[notumor_idx]
    prob_tumor = 1.0 - prob_notumor
    raw_pred_idx = int(np.argmax(probs))
    
    if raw_pred_idx == notumor_idx and prob_tumor >= threshold:
        tumor_probs = probs.copy()
        tumor_probs[notumor_idx] = -1.0
        final_pred_idx = int(np.argmax(tumor_probs))
        final_class = class_names[final_pred_idx].capitalize()
        status_text = (
            f"### **Result: {final_class}**\n"
            f"**Flagged via Threshold Rule:** P(Tumor) = {prob_tumor*100:.1f}% >= Threshold = {threshold*100:.0f}%"
        )
    elif raw_pred_idx == notumor_idx:
        status_text = "### **Result: No Tumor** (Healthy Control)"
    else:
        final_class = class_names[raw_pred_idx].capitalize()
        status_text = f"### **Result: {final_class}** (Tumor Detected)"

    # Combined Tumor Confidence Meter HTML/Markdown

    # Combined Tumor Confidence Meter HTML/Markdown

    meter_color = "#d9534f" if prob_tumor >= threshold else "#5cb85c"
    meter_percent = min(max(prob_tumor * 100.0, 0.0), 100.0)

    meter_html = f"""
{status_text}

---

### Combined Tumor Confidence Meter

**Overall Tumor Probability: {meter_percent:.1f}%**

**Operating Threshold: {threshold * 100:.0f}%**

<div style="
    background-color: #e9ecef;
    border-radius: 8px;
    width: 100%;
    height: 22px;
    margin: 10px 0 15px 0;
    overflow: hidden;
">
    <div style="
        background-color: {meter_color};
        width: {meter_percent:.1f}%;
        height: 100%;
        border-radius: 8px;
    "></div>
</div>

| Measurement | Probability |
|---|---:|
| **Total Tumor Probability** | **{prob_tumor * 100:.1f}%** |
| Glioma | {probs[class_names.index('glioma')] * 100:.1f}% |
| Meningioma | {probs[class_names.index('meningioma')] * 100:.1f}% |
| Pituitary | {probs[class_names.index('pituitary')] * 100:.1f}% |
| **Healthy Control Probability** | **{prob_notumor * 100:.1f}%** |

---

**Threshold Evaluation:** {"TUMOR FLAGGED — Aggregate tumor probability exceeds the operating threshold." if prob_tumor >= threshold else "BELOW THRESHOLD — Aggregate tumor probability is below the operating threshold."}

*The combined tumor probability is calculated as the sum of the Glioma, Meningioma, and Pituitary probabilities. The threshold is an experimental decision parameter and does not establish a clinical diagnosis.*

"""

    return prob_dict, meter_html


# -----------------------------------------------------------------------------
# 5. Gradio User Interface Layout
# -----------------------------------------------------------------------------
with gr.Blocks(title="Brain MRI Classifier - Decision Support System", theme=gr.themes.Soft()) as demo:

    gr.Markdown(
        """
        # Brain MRI Clinical Decision Support System
        ### Multi-Class Tumor Detection & Decision Threshold Evaluation

        Upload a brain MRI scan and adjust the clinical decision threshold to analyze model diagnostic predictions in real time.
        
        > **Sequence Requirement:** This model requires **T1 Post-Contrast (T1-CE) axial MRI scans.** Predictions from unenhanced T1, T2, or FLAIR sequences may result in false-negative predictions due to domain shift.
        """
    )

    with gr.Row():
        # Left Column: Inputs and Configuration Sliders
        with gr.Column(scale=1):
            input_image = gr.Image(type="pil", label="Upload Brain MRI Scan")
            
            threshold_slider = gr.Slider(
                minimum=0.05,
                maximum=0.95,
                value=0.20,
                step=0.05,
                label="Tumor Decision Threshold (P_tumor)",
                info="Lowering threshold increases sensitivity to prevent missing tumors (False Negatives)."
            )
            
            temperature_slider = gr.Slider(
                minimum=0.5,
                maximum=3.0,
                value=1.5,
                step=0.1,
                label="Probability Temperature (T)",
                info="Values T > 1.0 smooth overconfident Softmax probabilities. T = 1.0 is unscaled raw Softmax."
            )
            
            submit_btn = gr.Button("🔍 Analyze MRI Scan", variant="primary")
            
        # Right Column: Diagnostic Output Displays
        with gr.Column(scale=1):
            class_labels = gr.Label(num_top_classes=4, label="Class Probabilities")
            result_markdown = gr.Markdown(label="Clinical Diagnosis & Status")
            
    # Connect trigger actions (Passing image, threshold, and temperature)
    submit_btn.click(
        fn=predict_mri,
        inputs=[input_image, threshold_slider, temperature_slider],
        outputs=[class_labels, result_markdown]
    )
    
    threshold_slider.change(
        fn=predict_mri,
        inputs=[input_image, threshold_slider, temperature_slider],
        outputs=[class_labels, result_markdown]
    )
    
    temperature_slider.change(
        fn=predict_mri,
        inputs=[input_image, threshold_slider, temperature_slider],
        outputs=[class_labels, result_markdown]
    )

if __name__ == '__main__':
    # Boots Gradio GUI with inline notebook display and public share link
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
        inline=True
    )
