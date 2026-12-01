# Utilizes the final convolution layer of ResNet18 to generate visual heatmaps showing what areas led to diagnosis.

import os
import torch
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
        self.gradients = grad_output.detach()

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
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])
        
        # Weight feature map activations by calculated gradient weights
        activations = self.activations[0]
        for i in range(activations.shape[0]):
            activations[i] *= pooled_gradients[i]
            
        # Channel-wise mean to collapse into 2D spatial heatmap
        heatmap = torch.mean(activations, dim=0).cpu().numpy()
        
        # ReLU activation (only keep positive visual features) + normalize
        heatmap = np.maximum(heatmap, 0)
        if np.max(heatmap) > 0:
            heatmap /= np.max(heatmap)
            
        return heatmap

