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
sys.path.append(os.path.joim(base_dir, 'src'))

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