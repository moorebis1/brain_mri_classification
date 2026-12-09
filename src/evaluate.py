import os
import argparse
import torch
import numpy as np
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, fbeta_score

# Import custom modules from our src package
from dataset import create_dataloaders
from model import BrainMRIResNet18, CustomBaselineCNN
from utils import plot_confusion_matrix, GradCAM

def evaluate_model(data_dir, model_path='models/best_model.pth', model_type='resnet18', batch_size=32, tumor_threshold=0.2):
    """
    Evaluates trained checkpoint on held-out test dataset (15% split).
    Generates quantitative metric report (Accuracy, Precision, Recall, F1)
    and exports normalized confusion matrix plot.
    """
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Running test evaluation on: {device}")

    # Load test DataLoader (15% split)
    _, _, test_loader = create_dataloaders(data_dir, batch_size=batch_size)

    # Instantiate model architecture
    if model_type.lower() == 'resnet18':
        model = BrainMRIResNet18(num_classes=4, freeze_backbone=True)
    else:
        model = CustomBaselineCNN(num_classes=4)

    # Load saved state dict weights
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Checkpoint file not found at '{model_path}'. Please train the model first.")
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    print(f"[Checkpoint Loaded] Successfully loaded model weights from: {model_path}")

    class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']
    notumor_idx = class_names.index('notumor')

    y_true = []
    y_pred = []

    criterion = nn.CrossEntropyLoss()
    running_loss = 0.0
    total = 0

    print("\n" + "="*50)
    print(" Running Unbiased Evaluation on Test Set ")
    print("="*50)

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            probs = torch.softmax(outputs, dim=1)

            for i in range(probs.size(0)):
                prob_vec = probs[i].cpu().numpy()
                raw_pred = np.argmax(prob_vec)

                prob_notumor = prob_vec[notumor_idx]
                prob_tumor = 1.0 - prob_notumor

                if raw_pred == notumor_idx and prob_tumor >= tumor_threshold:
                    tumor_probs = prob_vec.copy()
                    tumor_probs[notumor_idx] = -1.0 
                    adjusted_pred = np.argmax(tumor_probs)
                else:
                    adjusted_pred = raw_pred

                y_pred.append(adjusted_pred)

            y_true.extend(labels.cpu().numpy())
            total += labels.size(0)

    test_loss = running_loss / total
    print(f"\n[Test Loss] {test_loss:.4f}")

    f2 = fbeta_score(y_true, y_pred, beta=2, average='weighted')
    print(f"[Clinical Threshold] P(Tumor) >= {tumor_threshold:.2f} forces tumor flag.")
    print(f"[Clinical Metric] Weighted F2-Score: {f2:.4f}")
    
    # Scikit-Learn Classification Report (Precision, Recall, F1-Score per class)
    print("\nClassification Report (Test Set):")
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print(report)

    # Export normalized confusion matrix figure for technical report
    plot_confusion_matrix(y_true, y_pred, class_names, save_path="figures/confusion_matrix.png")

def generate_gradcam_sample(image_path, model_path='models/best_model.pth', save_path='figures/gradcam_sample.png'):
    """
    Generates and exports Grad-CAM heatmap visualization for a single MRI slice image.
    Proves model focuses on central anatomical tumor lesions rather than background artifacts.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # Instantiate model & load weights
    model = BrainMRIResNet18(num_classes=4)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    
    # Target ResNet-18 final conv layer block
    target_layer = model.model.layer4[-1]
    grad_cam = GradCAM(model, target_layer)
    
    # Load and preprocess sample image
    raw_img = Image.open(image_path).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    input_tensor = transform(raw_img).unsqueeze(0).to(device)
    
    # Generate spatial activation heatmap
    heatmap = grad_cam.generate_heatmap(input_tensor)
    
    # Plot raw image side-by-side with Grad-CAM heatmap overlay
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
    ax1.imshow(raw_img.resize((224, 224)))
    ax1.set_title("Input Brain MRI Scan")
    ax1.axis('off')
    
    ax2.imshow(raw_img.resize((224, 224)))
    ax2.imshow(heatmap, cmap='jet', alpha=0.5)
    ax2.set_title("Grad-CAM Lesion Heatmap Overlay")
    ax2.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[Saved] Grad-CAM heatmap visualization saved to: {save_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate Brain MRI Scan Classifier")
    parser.add_argument('--data_dir', type=str, default='./data/processed', help='Path to processed dataset directory')
    parser.add_argument('--model_path', type=str, default='models/best_model.pth', help='Path to saved checkpoint')
    parser.add_argument('--model_type', type=str, default='resnet18', choices=['resnet18', 'baseline'], help='Model architecture')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for evaluation')
    parser.add_argument('--tumor_threshold', type=float, default=0.20, help='Probability threshold to flag a tumor')
    
    args = parser.parse_args()
    evaluate_model(
        data_dir=args.data_dir, 
        model_path=args.model_path, 
        model_type=args.model_type, 
        batch_size=args.batch_size,
        tumor_threshold=args.tumor_threshold
        )
