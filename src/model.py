import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class BrainMRIResNet18(nn.Module):

    def __init__(self, num_classes=4, freeze_backbone=True):
        super(BrainMRIResNet18, self).__init__()
        self.model = resnet18(ResNet18_Weights.DEFAULT)

        if freeze_backbone:
            for param in self.mode.parameters():
                param.requires_grad = False

                