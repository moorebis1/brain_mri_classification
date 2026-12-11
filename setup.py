import os
import shutil
import argparse
import kagglehub
from sklearn.model_selection import train_test_split

def setup_kaggle_dataset(target_dir="./data/processed"):
    """
    Downloads the Brain Tumor MRI Dataset from KaggleHub and organizes it into
    train (85%), val (15%), and test split directories required for PyTorch DataLoaders.
    """
    print("[KaggleHub] Initiating download of 'masoudnickparvar/brain-tumor-mri-dataset'...")
    path = kagglehub.dataset_download("masoudnickparvar/brain-tumor-mri-dataset")
    print(f"[KaggleHub] Raw dataset downloaded to: {path}")

    train_dest = os.path.join(target_dir, "train")
    val_dest = os.path.join(target_dir, "val")
    test_dest = os.path.join(target_dir, "test")

    if not os.path.exists(train_dest) or len(os.listdir(train_dest)) == 0:
        print(f"[Dataset Setup] Structuring data into target directory: {target_dir}")
        
        raw_train_dir = os.path.join(path, "Training")
        raw_test_dir = os.path.join(path, "Testing")
        
        classes = ['glioma', 'meningioma', 'notumor', 'pituitary']
        
        # 1. Copy Testing set directly to test/ split
        print("[Dataset Setup] Populating test split...")
        for cname in classes:
            os.makedirs(os.path.join(test_dest, cname), exist_ok=True)
            src_cls_dir = os.path.join(raw_test_dir, cname)
            if os.path.exists(src_cls_dir):
                for fname in os.listdir(src_cls_dir):
                    if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                        shutil.copy(os.path.join(src_cls_dir, fname), os.path.join(test_dest, cname, fname))
                
        # 2. Split raw Training set into 85% train / 15% val
        print("[Dataset Setup] Performing 85/15 train/val split...")
        for cname in classes:
            os.makedirs(os.path.join(train_dest, cname), exist_ok=True)
            os.makedirs(os.path.join(val_dest, cname), exist_ok=True)
            
            src_cls_dir = os.path.join(raw_train_dir, cname)
            if os.path.exists(src_cls_dir):
                images = [f for f in os.listdir(src_cls_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                train_imgs, val_imgs = train_test_split(images, test_size=0.15, random_state=42)
                
                for img in train_imgs:
                    shutil.copy(os.path.join(src_cls_dir, img), os.path.join(train_dest, cname, img))
                for img in val_imgs:
                    shutil.copy(os.path.join(src_cls_dir, img), os.path.join(val_dest, cname, img))

        print(f"[Dataset Setup] Successfully populated '{target_dir}' with train, val, and test splits!")
    else:
        print(f"[Dataset Setup] Target directory '{target_dir}' is already populated.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Download and structure Kaggle Brain Tumor MRI Dataset")
    parser.add_argument('--target_dir', type=str, default='./data/processed', help='Target directory for processed train/val/test splits')
    args = parser.parse_args()
    
    setup_kaggle_dataset(target_dir=args.target_dir)
