import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

def get_transforms():

    train_transform = transforms.Compose([                      #ResNet18 expects uniform 224x224 RGB inputs normalized with ImageNet parameters.
        transforms.Resize((224,224)),                           #Standard Spacial Resolution
        transforms.RandomHorizontalFlip(p=0.5),                 #Brain Symmetry holds true agross hemispheres of the brain
        transforms.RandomRotation(degrees=15),                  #Rotations to capture most accurate details.
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
            )
    ])

    val_test_transform = transforms.Compose([           #Resizes and Normalizes only. No image transforms
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return train_transform, val_test_transform

class BrainMRIDataset(Dataset):             #Dataset class to load MRI images from subdirectories

    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = []
        self.labels = []

        self.class_to_idx = {           #Diagnostic class mapping to match Kaggle directory names
            'glioma': 0,
            'meningioma': 1,
            'notumor': 2,
            'pituitary': 3
        }

        self._load_dataset()

    def _load_dataset(self):            #Loops through subdirectories to assign numerical labels
        for class_name, idx in self.class_to_idx.items():
            class_dir = os.path.join(self.root_dir, class_name)
            if os.path.isdir(class_dir):
                for img_name in os.listdir(class_dir):
                    if img_name.lower().endswith(('.png','.jpg','.jpeg')):
                        self.image_paths.append(os.path.join(class_dir, img_name))
                        self.labels.append(idx)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label


def create_dataloaders(data_dir, batch_size=32, num_workers=2):

    train_transform, val_test_transform = get_transforms()

    train_dataset = BrainMRIDataset(
        os.path.join(data_dir, 'train'),
        transform=train_transform
    )

    val_dataset = BrainMRIDataset(
        os.path.join(data_dir, 'val'),
        transform=val_test_transform
    )

    test_dataset = BrainMRIDataset(
        os.path.join(data_dir, 'test'),
        transform=val_test_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, val_loader, test_loader
