
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class BrainMRIResNet18(nn.Module):

    def __init__(self, num_classes = 4, freeze_backbone = True, fine_tune_layer4 = True):
        super(BrainMRIResNet18, self).__init__()

        # Load pre-trained weights from torchvision
        self.model = resnet18(weights=ResNet18_Weights.DEFAULT)
  
        if freeze_backbone:
            # Freezes convolutional layers so backprop only updates class head
            for param in self.model.parameters():
                param.requires_grad = False

            if fine_tune_layer4:
                for param in self.model.layer4.parameters():
                    param.requires_grad = True

        # ResNet-18 default layer has 512 input features
        in_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        return self.model(x)


class CustomBaselineCNN(nn.Module):
    # Creating a 4-block CNN to compare against ResNet-18
    # for Transfer vs Training comparison

    def __init__(self, num_classes=4):
        super(CustomBaselineCNN, self).__init__()

        self.features = nn.Sequential(

            # Block 1: Input (3, 224, 224), Output (32, 112, 112)
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            # Block 2: Output (64, 56, 56)
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            # Block 3: Output (128, 28, 28)
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            # Block 4: Output (256, 14, 14)
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(p=0.4),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
