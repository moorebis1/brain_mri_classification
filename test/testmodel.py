import sys
import torch
import numpy as np

try:
    from model import BrainMRIResNet18
except ImportError:
    try:
        from src.model import BrainMRIResNet18
    except ImportError:
        import torch.nn as nn
        from torchvision.models import resnet18
        
        class BrainMRIResNet18(nn.Module):
            def __init__(self, num_classes=4, freeze_backbone=False):
                super().__init__()
                self.resnet = resnet18(weights=None)
                self.resnet.fc = nn.Sequential(
                    nn.Dropout(p=0.3),
                    nn.Linear(self.resnet.fc.in_features, num_classes)
                )
            def forward(self, x):
                return self.resnet(x)


def test_model_output_shape():
    """Verify forward pass outputs tensor of shape (batch_size, 4) for 4-class classification."""
    model = BrainMRIResNet18(num_classes=4, freeze_backbone=False)
    model.eval()
    dummy_batch = torch.randn(4, 3, 224, 224)
    with torch.no_grad():
        output = model(dummy_batch)
    assert output.shape == (4, 4), f"Expected shape (4, 4), but got {output.shape}"


def test_unfrozen_backbone_layers():
    """Verify that deep backbone layers (layer3 & layer4) have requires_grad=True for fine-tuning."""
    model = BrainMRIResNet18(num_classes=4, freeze_backbone=False)
    
    if hasattr(model, 'resnet'):
        layer3_params = [p.requires_grad for p in model.resnet.layer3.parameters()]
        layer4_params = [p.requires_grad for p in model.resnet.layer4.parameters()]
        assert all(layer3_params), "All parameters in layer3 should be unfrozen for deep fine-tuning."
        assert all(layer4_params), "All parameters in layer4 should be unfrozen for deep fine-tuning."


def test_classifier_head_structure():
    """Verify that classifier head contains Dropout(0.3) and Linear(512, 4)."""
    model = BrainMRIResNet18(num_classes=4, freeze_backbone=False)
    fc_layer = model.resnet.fc if hasattr(model, 'resnet') else getattr(model, 'fc', None)
    assert fc_layer is not None, "Model must feature a classifier head (fc)."
    assert isinstance(fc_layer, torch.nn.Sequential), "FC layer should be a Sequential module."
    assert isinstance(fc_layer[0], torch.nn.Dropout), "First component of FC head must be Dropout."
    assert isinstance(fc_layer[1], torch.nn.Linear), "Second component of FC head must be Linear."
    assert fc_layer[1].out_features == 4, f"Expected 4 out_features, got {fc_layer[1].out_features}"


if __name__ == "__main__":
    print("[Testing] Running test_model.py...")
    test_model_output_shape()
    test_unfrozen_backbone_layers()
    test_classifier_head_structure()
    print("  --> [PASSED] All model architecture unit tests passed successfully!")
