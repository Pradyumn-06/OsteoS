
import torch
from pathlib import Path

path = Path(__file__).resolve().parent.parent / "models" / "knee_xray_model.pth"

checkpoint = torch.load(
    path,
    map_location="cpu",
    weights_only=True
)

state_dict = checkpoint["model_state_dict"]

print("\n========== MODEL INFORMATION ==========")

print("Classes:", checkpoint["class_names"])
print("Number of classes:", checkpoint["num_classes"])
print("Best validation accuracy:", checkpoint["best_val_acc"])

print("\n========== LAYER INFORMATION ==========")

for key, value in state_dict.items():
    if isinstance(value, torch.Tensor):
        print(f"{key}: {tuple(value.shape)}")
