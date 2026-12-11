import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
import gradio as gr

#Confirm Imports
base_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(base_dir)
sys.path.append(os.path.join(base_dir, 'src'))

# Import model architecture
try:
    from model import BrainMRIResNet18
except ImportError:
    from src.model import BrainMRIResNet18

# Initialization

class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']
notumor_idx = class_names.index('notumor')

def load_trained_model():
    device = torch.device("cuda:0" if torch.cuda.is_available () else "cpu")
    model = BrainMRIResNet18(num_classes=4, freeze_backbone=False)

    weights_path = os.path.join(base_dir, "models", "best_model.pth")
    if not os.path.exists(weights_path):
        weights_path = os.path.join(base_dir, "best_model.pth")

    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=device))
        print(f"[App] Successfully loaded ResNet-18 weights from '{weights_path}'.")
    else:
        print(f"[App Warning] Weight file 'models/best_model.pth' not found. App initialized with default weights.")
        
    model.to(device)
    model.eval()
    return model, device

model, device = load_trained_model()

# Standardized Image Preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def predict_mri(image, threshold=0.20):
    """
    Evaluates an input MRI scan against the ResNet-18 model and applies
    the decision threshold rule P(Tumor) >= threshold to prioritize sensitivity.
    """
    if image is None:
        return {}, "### ⚠️ Please upload a valid brain MRI scan (.png, .jpg, .jpeg) to begin."
    
    # Preprocess Image
    img_rgb = image.convert('RGB')
    tensor_img = transform(img_rgb).unsqueeze(0).to(device)
    
    # Forward Pass
    with torch.no_grad():
        outputs = model(tensor_img)
        probs = F.softmax(outputs, dim=1).squeeze().cpu().numpy()
        
    # Class confidence mapping for Gradio Label output
    confidences = {class_names[i].capitalize(): float(probs[i]) for i in range(len(class_names))}
    
    # Calculate aggregate tumor probability: P(Tumor) = 1 - P(notumor)
    prob_notumor = float(probs[notumor_idx])
    prob_tumor = 1.0 - prob_notumor
    
    # Highest confidence raw prediction
    raw_pred_idx = int(np.argmax(probs))
    
    # Apply threshold override
    if raw_pred_idx == notumor_idx and prob_tumor >= threshold:
        tumor_probs = probs.copy()
        tumor_probs[notumor_idx] = -1.0
        final_pred_idx = int(np.argmax(tumor_probs))
        flagged_override = True
    else:
        final_pred_idx = raw_pred_idx
        flagged_override = False
        
    final_class = class_names[final_pred_idx].capitalize()
    
    # Build Clinical Markdown Report
    if final_pred_idx == notumor_idx:
        banner = (
            f"### **Diagnosis: NO TUMOR DETECTED (Healthy Control)**\n\n"
            f"* **Healthy Confidence:** `{prob_notumor * 100.0:.1f}%`\n"
            f"* **Calculated P(Tumor):** `{prob_tumor * 100.0:.1f}%` (Below operating threshold of `{threshold * 100.0:.0f}%`)\n"
            f"* **Clinical Note:** Scan shows normal brain structure without diagnostic indicators of glioma, meningioma, or pituitary lesions."
        )
    else:
        if flagged_override:
            banner = (
                f"### **Diagnosis: TUMOR FLAGGED ({final_class.upper()})**\n\n"
                f"* **Trigger Rule:** `P(Tumor) = {prob_tumor * 100.0:.1f}% >= Threshold ({threshold * 100.0:.0f}%)`\n"
                f"* **Primary Tumor Suspect:** `{final_class}`\n"
                f"* **Clinical Action Required:** Flagged under high-sensitivity diagnostic rules (False Negative Prevention). Immediate radiological follow-up recommended."
            )
        else:
            banner = (
                f"### **Diagnosis: TUMOR DETECTED ({final_class.upper()})**\n\n"
                f"* **Diagnostic Class:** `{final_class}`\n"
                f"* **Class Confidence:** `{probs[final_pred_idx] * 100.0:.1f}%`\n"
                f"* **Calculated P(Tumor):** `{prob_tumor * 100.0:.1f}%`\n"
                f"* **Clinical Note:** Model identified strong visual markers consistent with {final_class} growth."
            )
            
    return confidences, banner        

with gr.Blocks(title="Brain MRI Classifier - Decision Support System", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # Brain MRI Clinical Decision Support System
        ### Multi-Class Tumor Detection & Decision Threshold Evaluation
        Upload a brain MRI scan and adjust the clinical decision threshold to analyze model diagnostic predictions in real time.
        """
    )
with gr.Blocks(title="Brain MRI Classifier - Decision Support System", theme=gr.themes.Soft()) as demo:

    gr.Markdown(
        """
        # Brain MRI Clinical Decision Support System
        ### Multi-Class Tumor Detection & Decision Threshold Evaluation

        Upload a brain MRI scan and adjust the clinical decision threshold
        to analyze model diagnostic predictions in real time.
        """
    )

    # MRI Scan Requirements Banner
    gr.HTML(
        """
        <div style="
            background-color: #fff3cd;
            border: 1px solid #ffc107;
            border-left: 6px solid #e0a800;
            border-radius: 8px;
            padding: 14px 18px;
            margin-bottom: 12px;
            color: #664d03;
        ">
            <strong>⚠️ REQUIRED MRI SCAN FORMAT</strong>
            <p style="margin: 6px 0 0 0;">
                This model requires <strong>T1 Post-Contrast (T1-CE)
                axial MRI scans.</strong> Please ensure the uploaded
                image matches this imaging sequence. Predictions from
                other MRI sequences may be unreliable.
            </p>
        </div>
        """
    )

    # Research Disclaimer Banner
    gr.HTML(
        """
        <div style="
            background-color: #e7f3ff;
            border: 1px solid #9ecbfa;
            border-left: 6px solid #2878c7;
            border-radius: 8px;
            padding: 14px 18px;
            margin-bottom: 18px;
            color: #174a75;
        ">
            <strong>ℹ️ EXPERIMENTAL RESEARCH TOOL</strong>
            <p style="margin: 6px 0 0 0;">
                This system is an experimental machine learning
                research project intended for educational and research
                purposes only. It is not a clinically validated
                diagnostic device and must not be used as a substitute
                for professional medical advice, diagnosis, or
                radiological interpretation. All predictions should
                be independently evaluated by a qualified healthcare
                professional.
            </p>
        </div>
        """
    )
       
    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(type="pil", label="Upload Brain MRI Scan")
            threshold_slider = gr.Slider(
                minimum=0.05,
                maximum=0.50,
                value=0.20,
                step=0.05,
                label="Tumor Decision Threshold (P_tumor)",
                info="Lowering threshold increases sensitivity to prevent missing tumors (False Negatives)."
            )
            submit_btn = gr.Button("🔍 Analyze MRI Scan", variant="primary")
            
        with gr.Column(scale=1):
            class_labels = gr.Label(num_top_classes=4, label="Class Probabilities")
            result_markdown = gr.Markdown(label="Clinical Diagnosis & Status")
            
    # Connect trigger actions
    submit_btn.click(
        fn=predict_mri,
        inputs=[input_image, threshold_slider],
        outputs=[class_labels, result_markdown]
    )
    
    threshold_slider.change(
        fn=predict_mri,
        inputs=[input_image, threshold_slider],
        outputs=[class_labels, result_markdown]
    )

if __name__ == '__main__':
    # When executed as `python app.py`, boots Gradio GUI with inline notebook display and public share link
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
        inline=True
    )