# Utilizes the final convolution layer of ResNet18 to generate visual heatmaps showing what areas led to diagnosis.

import os
import torch
import cv2
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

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
