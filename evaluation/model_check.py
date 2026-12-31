import torch
import torch.nn as nn
from torchvision import models

class EyeDiseaseModel(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.model = models.efficientnet_b3(weights=None)
        in_features = self.model.classifier[1].in_features
        self.model.classifier = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)


def run_model_only(model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model
    model = EyeDiseaseModel(num_classes=4)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    print("Model loaded successfully ✅")

    # Dummy input (1 image, 3 channels, 224x224)
    dummy_input = torch.randn(1, 3, 224, 224).to(device)

    with torch.no_grad():
        output = model(dummy_input)

    print("Model forward pass successful ✅")
    print("Output shape:", output.shape)
    print("Raw output:", output)


if __name__ == "__main__":
    MODEL_PATH = "best_eye_disease_model.pth"
    run_model_only(MODEL_PATH)
