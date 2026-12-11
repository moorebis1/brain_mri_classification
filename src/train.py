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

def train_model(data_dir, model_type='resnet18', epochs=15, batch_size=32, lr=0.001, save_dir='models'):
    """
    Main training orchestration function.
    Handles device selection (CUDA GPU vs CPU), DataLoader creation,
    optimization setup, learning rate scheduling, best checkpoint saving,
    and automatic plotting of training curves.
    """
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Operating on hardware accelerator: {device}")

    # Load DataLoaders
    train_loader, val_loader, _ = create_dataloaders(data_dir, batch_size=batch_size)
    classes = getattr(train_loader.dataset, 'classes', ['glioma', 'meningioma', 'notumor', 'pituitary'])
    print(f"[Classes] Identified target catagories: {classes}")

    # Instantiate chosen architecture (unfreeze layer 3 and 4)
    if model_type.lower() == 'resnet18':
        model = BrainMRIResNet18(num_classes = len(classes), freeze_backbone = True, fine_tune_layer4 = True)
        for param in model.model.layer3.parameters():
            param.requires_grad = True
        print("[Model] Initialized ResNet-18 Transfer Learning Architecture.")
    else:
        model = CustomBaselineCNN(num_classes = len(classes))
        print("[Model] Initialized Custom 4-Block Baseline CNN.")

    model = model.to(device)

    # Define Loss Function & Optimizer
    # CrossEntropyLoss combines LogSoftmax + NLLLoss internally
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1) 
    print("[Loss Function] Initialized CrossEntropyLoss with Label Smoothing (epsilon = 0.1).")
    
    if model_type.lower() == 'resnet18':
        head_params = list(model.model.fc.parameters())
        layer4_params = list(model.model.layer4.parameters())
        layer3_params = list(model.model.layer3.parameters())
        optimizer = optim.Adam([
            {'params': layer3_params, 'lr': lr * 0.01},
            {'params': layer4_params, 'lr': lr * 0.1},
            {'params': head_params, 'lr': lr}
        ], weight_decay=1e-4)
    else:
    # Optimize only trainable parameters (in ResNet-18, only classifier head parameters)
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = optim.Adam(trainable_params, lr=lr, weight_decay=1e-4)
    
    # Scheduler: Decay LR by 0.5 if val_loss plateaus for 2 consecutive epochs
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

    best_val_loss = float('inf')
    best_model_path = os.path.join(save_dir, 'best_model.pth')

    print("\n" + "="*50)
    print(f" Starting Model Training ({epochs} Epochs) ")
    print("="*50)

    # Metric history arrays for plotting
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        # Update scheduler with validation loss
        scheduler.step(val_loss)

        # Store epoch metrics
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(f"Epoch [{epoch:02d}/{epochs:02d}] | "
              f"Train Loss: {train_loss:.4f} - Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f} - Val Acc: {val_acc:.2f}%")

        # Save model checkpoint if validation loss improves
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)
            print(f"  --> [Checkpoint Saved] Best model updated with Val Loss: {val_loss:.4f}")

    print("\n[Finished] Training complete!")
    print(f"[Best Checkpoint] Model weights stored at: {best_model_path}")

    # Plot and save diagnostic training curves for Section V of the report
    os.makedirs("figures", exist_ok=True)
    plot_training_curves(train_losses, val_losses, train_accs, val_accs, save_path="figures/accuracy_loss_curves.png")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train Brain MRI Scan Classifier")
    parser.add_argument('--data_dir', type=str, default='./data/processed', help='Path to processed dataset directory')
    parser.add_argument('--model_type', type=str, default='resnet18', choices=['resnet18', 'baseline'], help='Model architecture')
    parser.add_argument('--epochs', type=int, default=25, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training')
    parser.add_argument('--lr', type=float, default=0.001, help='Initial learning rate')
    
    args = parser.parse_args()
    train_model(args.data_dir, args.model_type, args.epochs, args.batch_size, args.lr)
