import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class BrainMRIResNet18(nn.Module):

    def __init__(self, num_classes=4, freeze_backbone=True):
        super(BrainMRIResNet18, self).__init__()
        self.model = resnet18(ResNet18_Weights.DEFAULT)         #Load pre-trained weights from torchvision

        if freeze_backbone:                                     #Freezes conv layers so backprop only updates class head during early epochs
            for param in self.mode.parameters():
                param.requires_grad = False

        in_features = self.model.fc.in_features                 #ResNet-18 default layer has 512 input features.
        self.model.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        return self.model(x)

class CustomBaselineCNN(nn.Module):                             # Creating a 4-block CNN to compare against ResNet-18 for Transfer vs Training comparison
    def __init__(self, num_classes=4):
        super(CustomBaselineCNN, self).__init__()

        self.features = nn.Sequential(
            #Block 1: Input (3, 224, 224), Output (32, 112, 112)
            nn.Conv2d(3, 32, kernal_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLu(),
            nn.MaxPool2d(2,2),

            #Block 2: Output (64, 56, 56)
            nn.Conv2d(32, 64, kernal_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLu(),
            nn.MaxPool2d(2,2),

            #Block 3: Output (128, 28, 28)
            nn.Conv2d(64, 128, kernal_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLu(),
            nn.MaxPool2d(2,2),

            #Block 4: Output (256, 14, 14)
            nn.Conv2d(128, 256, kernal_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLu(),
            nn.MaxPool2d(2,2),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1,1)),
            nn.Flatten(),
            nn.Dropout(p=0.4),
            nn.Linear(256, 128),
            nn.ReLu(),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x