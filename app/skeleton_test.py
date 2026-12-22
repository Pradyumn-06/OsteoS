import time
from pathlib import Path
import av, cv2, numpy as np, mediapipe as mp, streamlit as st
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

MODEL = str(Path(__file__).resolve().parent.parent / "models" / "pose_landmarker_lite.task")
BONES = [(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24),
         (23,25),(25,27),(24,26),(26,28),(27,29),(29,31),(28,30),(30,32)]

class Proc(VideoProcessorBase):
    def __init__(self):
        self.det = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL),
            running_mode=vision.RunningMode.IMAGE))
        self.frames = self.poses = 0

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        self.frames += 1
        rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        res = self.det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        h, w = img.shape[:2]
        if res.pose_landmarks:
            self.poses += 1
            lm = res.pose_landmarks[0]
            for a, b in BONES:
                if lm[a].visibility > 0.3 and lm[b].visibility > 0.3:
                    cv2.line(img, (int(lm[a].x*w), int(lm[a].y*h)),
                             (int(lm[b].x*w), int(lm[b].y*h)), (0, 255, 0), 2)
            for i, p in enumerate(lm):
                col = (0, 255, 0) if p.visibility > 0.5 else (0, 0, 255)
                cv2.circle(img, (int(p.x*w), int(p.y*h)), 4, col, -1)
            txt = f"hip {lm[23].visibility:.2f} knee {lm[25].visibility:.2f} ankle {lm[27].visibility:.2f}"
        else:
            txt = "NO BODY DETECTED"
        cv2.putText(img, f"frames {self.frames} poses {self.poses} | {txt}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        return av.VideoFrame.from_ndarray(img, format="bgr24")

st.title("Skeleton test")
ctx = webrtc_streamer(key="skeleton-test", video_processor_factory=Proc,
                      media_stream_constraints={"video": True, "audio": False},
                      async_processing=True)