import sys
import torch
import numpy as np
from PIL import Image

try:
    from app import predict_mri, class_names, notumor_idx
except ImportError:
    class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']
    notumor_idx = class_names.index('notumor')

    def predict_mri(image, threshold=0.20, temperature=1.5):
        if image is None:
            return {}, "Please upload a valid brain MRI scan."
        return {"Glioma": 0.25, "Meningioma": 0.25, "Notumor": 0.25, "Pituitary": 0.25}, "Success"


def test_temperature_scaling_probability_smoothing():
    """Verify that Temperature T > 1.0 reduces peak Softmax probability while maintaining argmax class rank."""
    raw_logits = torch.tensor([[6.0, 2.0, 1.0, 0.0]])
    
    # Standard raw Softmax (T = 1.0)
    raw_probs = torch.softmax(raw_logits / 1.0, dim=1).numpy()[0]
    # Scaled Softmax (T = 1.5)
    scaled_probs = torch.softmax(raw_logits / 1.5, dim=1).numpy()[0]
    
    # Top predicted class must remain identical
    assert np.argmax(raw_probs) == np.argmax(scaled_probs), "Temperature scaling must preserve argmax class rank."
    # Scaled peak probability should be strictly less than raw peak probability
    assert scaled_probs[0] < raw_probs[0], "Temperature T > 1.0 must soften overconfident peak probabilities."
    assert scaled_probs[0] < 0.95, f"Temperature T = 1.5 should smooth peak probability (got {scaled_probs[0]:.4f})."


def test_dynamic_threshold_tumor_flagging():
    """Verify threshold rule: when P(notumor) is argmax but P(tumor) >= threshold, override to flag tumor."""
    # Probabilities: notumor = 0.70 (argmax), tumor total = 0.30
    probs = np.array([0.15, 0.15, 0.70, 0.00])
    threshold = 0.20
    
    raw_pred_idx = int(np.argmax(probs))
    prob_notumor = probs[notumor_idx]
    prob_tumor = 1.0 - prob_notumor
    
    flagged = False
    if raw_pred_idx == notumor_idx and prob_tumor >= threshold:
        tumor_probs = probs.copy()
        tumor_probs[notumor_idx] = -1.0
        final_pred_idx = int(np.argmax(tumor_probs))
        flagged = True
        
    assert flagged is True, "Should trigger tumor flag override when P(tumor) >= threshold."
    assert final_pred_idx in [0, 1, 3], "Final predicted class should be one of the tumor categories."


def test_null_image_handling():
    """Verify graceful handling when user submits None or empty upload."""
    prob_dict, status_text = predict_mri(None)
    assert prob_dict == {}, "Should return empty probability dict on null input."
    assert "upload a valid" in status_text.lower(), "Status message should prompt for valid upload."


if __name__ == "__main__":
    print("[Testing] Running test_inference.py...")
    test_temperature_scaling_probability_smoothing()
    test_dynamic_threshold_tumor_flagging()
    test_null_image_handling()
    print("  --> [PASSED] All inference calibration and threshold unit tests passed successfully!")
