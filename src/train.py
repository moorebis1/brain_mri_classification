import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

# Import custom modules from our src package
from dataset import create_dataloaders
from model import BrainMRIResNet18, CustomBaselineCNN
from utils import plot_training_curves

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """
    Executes one training epoch over the training dataset.
    Note to self: Model in train mode enables Dropout layers and tracks gradients.
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)

        # Zero optimizer parameter gradients before forward pass
        optimizer.zero_grad()

        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Backward pass & parameter optimization
        loss.backward()
        optimizer.step()

        # Accumulate metrics
        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += torch.sum(preds == labels.data)
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = (correct.double() / total).item() * 100.0

    return epoch_loss, epoch_acc

def validate(model, dataloader, criterion, device):
    """
    Evaluates model performance on validation dataset.
    Note to self: model.eval() and torch.no_grad() disable dropout and gradient tracking.
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += torch.sum(preds == labels.data)
            total += labels.size(0)

    val_loss = running_loss / total
    val_acc = (correct.double() / total).item() * 100.0

    return val_loss, val_acc


