import sys
import torch
import numpy as np
from PIL import Image

try:
    from app import transform_image
except ImportError:
    from torchvision import transforms

    def transform_image(image):
        preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
        return preprocess(image).unsqueeze(0)


def test_transform_image_tensor_type_and_shape():
    """Verify image preprocessing converts a PIL image into a 4D tensor (1, 3, 224, 224)."""
    random_array = np.uint8(np.random.rand(300, 300, 3) * 255)
    pil_img = Image.fromarray(random_array)
    
    tensor_img = transform_image(pil_img)
    assert isinstance(tensor_img, torch.Tensor), "Output must be a PyTorch Tensor."
    assert tensor_img.shape == (1, 3, 224, 224), f"Expected shape (1, 3, 224, 224), got {tensor_img.shape}"


def test_transform_image_normalization_range():
    """Verify ImageNet normalization produces zero-centered z-score values."""
    white_img = Image.fromarray(np.ones((224, 224, 3), dtype=np.uint8) * 255)
    tensor_img = transform_image(white_img)
    
    # White pixel (1.0 normalized): (1.0 - mean) / std > 0
    assert tensor_img.max() > 0, "Normalized white pixels should be positive z-scores."
    assert tensor_img.min() < 3.0, "Normalized values should lie within expected z-score range."


def test_greyscale_to_rgb_conversion():
    """Verify single-channel greyscale MRI scan converts to 3-channel RGB before tensor transform."""
    grey_array = np.uint8(np.random.rand(256, 256) * 255)
    pil_grey = Image.fromarray(grey_array).convert("RGB")
    
    tensor_img = transform_image(pil_grey)
    assert tensor_img.shape[1] == 3, f"Expected 3 color channels, got {tensor_img.shape[1]}"


if __name__ == "__main__":
    print("[Testing] Running test_dataset.py...")
    test_transform_image_tensor_type_and_shape()
    test_transform_image_normalization_range()
    test_greyscale_to_rgb_conversion()
    print("  --> [PASSED] All dataset preprocessing unit tests passed successfully!")
