
from model_loader import load_all_models

print("\nLoading OsteoX models...\n")

models = load_all_models()

print("\n========== MODEL STATUS ==========")

print("X-ray model:", type(models["xray"]).__name__)
print("X-ray classes:", models["class_names"])

print("Risk model:", type(models["risk"]).__name__)

print("Pose model:", type(models["pose"]).__name__)

print("\nAll three models loaded successfully!")

models["pose"].close()
