# Utilizes the final convolution layer of ResNet18 to generate visual heatmaps showing what areas led to diagnosis.

import os
import glob
import torch
import cv2
import torch.nn as nn
import numpy as np
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

try:
    from src.model import BrainMRIResNet18
except ImportError:
    from model import BrainMRIResNet18

class GradCAM:

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        self.target_layer.register_forward_hook(self._save_activations)
        self.target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module, input, output):
        self.activations = output.detach()

    def _save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate_heatmap(self, input_image, target_class=None):
        self.model.eval()
        
        # Forward pass
        output = self.model(input_image)
        if target_class is None:
            target_class = torch.argmax(output, dim=1).item()
            
        # Zero gradients and backpropagate target class logit score
        self.model.zero_grad()
        score = output[0, target_class]
        score.backward()
        
        # Global average pool the gradients over height & width (dims 0, 2, 3)
        pooled_gradients = torch.sum(self.gradients, dim=[0, 2, 3])
        
        # Weight feature map activations by calculated gradient weights
        activations = self.activations[0]
        for i in range(activations.shape[0]):
            activations[i] *= pooled_gradients[i]
            
        # Channel-wise mean to collapse into 2D spatial heatmap
        heatmap = torch.sum(activations, dim=0).cpu().numpy()
        
        # ReLU activation (only keep positive visual features) + normalize
        heatmap = np.maximum(heatmap, 0)
        if np.max(heatmap) > 0:
            heatmap /= np.max(heatmap)

        heatmap_resize = cv2.resize(heatmap, (224,224))
        
        return heatmap_resize, target_class, torch.softmax(output, dim=1)[0, target_class].item()

def plot_training_curves(train_losses, val_losses, train_accs, val_accs, save_path="figures/accuracy_loss_curves.png"):

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    epochs = range(1, len(train_losses) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss curves
    ax1.plot(epochs, train_losses, 'b-o', label='Training Loss')
    ax1.plot(epochs, val_losses, 'r-s', label='Validation Loss')
    ax1.set_title('Training vs. Validation Loss')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Cross-Entropy Loss')
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.6)
    
    # Accuracy curves
    ax2.plot(epochs, train_accs, 'b-o', label='Training Accuracy')
    ax2.plot(epochs, val_accs, 'r-s', label='Validation Accuracy')
    ax2.set_title('Training vs. Validation Accuracy')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[Saved] Training curves saved to: {save_path}")

def plot_confusion_matrix(y_true, y_pred, class_names, save_path="figures/confusion_matrix.png"):

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, normalize='true')
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='.2%', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Normalized Confusion Matrix (Test Set)')
    plt.xlabel('Predicted Class')
    plt.ylabel('True Diagnostic Class')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[Saved] Confusion matrix saved to: {save_path}")

def gradcam_output(
        model,
        target_layer,
        save_path,
        class_names=["glioma", "meningioma", "notumor", "pituitary"],
):
    device = next(model.parameters()).device
    grad_cam = GradCAM(model, target_layer)

    raw_img = Image.open(image_path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])
    input_tensor = transform(raw_img).unsqueeze(0).to(device)

    heatmap_resized, pred_idx, conf = grad_cam.generate_heatmap(input_tensor)
    pred_class = class_names[pred_idx].capitalize()

    raw_img_resized = np.array(raw_img.resize((224,224)))
    heatmap_color = cv2.applyColorMap(
        np.uint8(255*heatmap_resized), cv2.COLORMAP_JET
    )
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    overlay = np.uint8(
        np.clip(0.4*heatmap_color + 0.6*raw_img_resized, 0, 255)
    )

    fig, axes = plt.subplots(1, 3, figsize=(12,4))
    axes[0].imshow(raw_img_resized)
    axes[0].set_title("Original T1-CE MRI", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(heatmap_resized, cmap="jet")
    axes[1].set_title("Grad-CAM Activation", fontsize=11, fontweight="bold")
    axes[1].axis("off")

    axes[2].imshow(overlay)
    axes[2].set_title(
        f"Pred: {pred_class} ({conf*100:.f}%)",
        fontsize=11,
        fontweight="bold",
        color="darkred",
    )
    axes[2].axis("off")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[Grad-CAM] Saved figure to: {save_path}")


    if __name__ == "__main__":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_path = "models/best_model.pth"

        if os.path.exists(model_path):
            model = BrainMRIResNet18(num_classes=4).to(device)
            model.load_state_dict(torch.load(model_path, map_location=device))
            target_layer = model.model.layer4[-1]

            glioma_imgs = glob.glob("./data/processes/test/glioma/*.*")
            meningioma_imgs = glob.glob("./data/processed/test/meningioma/*.*")

            if glioma_imgs:
                image_path = glioma_imgs[0]
                gradcam_output(
                    model,
                    target_layer,
                    glioma_imgs[0],
                    "figures/gradcam_glioma.png",
                )
            if meningioma_imgs:
                image_path = meningioma_imgs[0]
                gradcam_output(
                    model,
                    target_layer,
                    meningioma_imgs[0],
                    "figures/gradcam_meningioma.png",
                )
            else:
                print(f"Error: Could not find model checkpoint at {model_path}")