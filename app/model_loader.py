
# app/model_loader.py

import torch
import joblib
import mediapipe as mp

from pathlib import Path
from torchvision import models


# ==========================================
# PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

XRAY_PATH = MODEL_DIR / "knee_xray_model.pth"
RISK_PATH = MODEL_DIR / "oa_risk_model.pkl"
POSE_PATH = MODEL_DIR / "pose_landmarker_lite.task"


# ==========================================
# 1. RESNET18 X-RAY MODEL
# ==========================================

def load_xray_model():

    if not XRAY_PATH.exists():
        raise FileNotFoundError(XRAY_PATH)

    checkpoint = torch.load(
        XRAY_PATH,
        map_location="cpu",
        weights_only=True
    )

    model = models.resnet18(weights=None)

    model.fc = torch.nn.Linear(
        model.fc.in_features,
        checkpoint["num_classes"]
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    model.eval()

    class_names = checkpoint["class_names"]

    print("X-ray model loaded successfully")
    print("Classes:", class_names)

    return model, class_names


# ==========================================
# 2. OA RISK PREDICTION MODEL
# ==========================================

def load_risk_model():

    if not RISK_PATH.exists():
        raise FileNotFoundError(RISK_PATH)

    model = joblib.load(RISK_PATH)

    print("OA Risk model loaded successfully")

    return model


# ==========================================
# 3. MEDIAPIPE POSE MODEL
# ==========================================

def load_pose_model():

    if not POSE_PATH.exists():
        raise FileNotFoundError(POSE_PATH)

    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(POSE_PATH)
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1
    )

    landmarker = (
        mp.tasks.vision.PoseLandmarker
        .create_from_options(options)
    )

    print("MediaPipe Pose model loaded successfully")

    return landmarker


# ==========================================
# LOAD ALL MODELS
# ==========================================

def load_all_models():

    xray_model, class_names = load_xray_model()
    risk_model = load_risk_model()
    pose_model = load_pose_model()

    return {
        "xray": xray_model,
        "class_names": class_names,
        "risk": risk_model,
        "pose": pose_model
    }
