import os
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 21-landmark hand skeleton connections for drawing
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (0, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (0, 13), (13, 14), (14, 15), (15, 16), # Ring
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (5, 9), (9, 13), (13, 17),             # Palm
]

TIP_IDS = [4, 8, 12, 16, 20]


class HandTracker:
    """Detects hand landmarks using MediaPipe HandLandmarker."""

    def __init__(
        self,
        model_path: str = os.path.join("models", "hand_landmarker.task"),
        num_hands: int = 1,
        min_detection_confidence: float = 0.6,
        min_tracking_confidence: float = 0.6,
    ):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Hand landmarker model not found at '{model_path}'. "
                "Please download hand_landmarker.task into the models/ directory."
            )

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_tracking_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self._timestamp_ms = 0

    def process(self, frame):
        """Process a BGR OpenCV frame and return pixel landmarks for the first hand."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self._timestamp_ms += 33  # ~30 FPS monotonic timestamp
        result = self.landmarker.detect_for_video(mp_image, self._timestamp_ms)

        if not result.hand_landmarks:
            return [], None

        h, w, _ = frame.shape
        hand_landmarks = result.hand_landmarks[0]
        handedness = (
            result.handedness[0][0].category_name
            if result.handedness and result.handedness[0]
            else "Right"
        )

        landmarks = [
            (idx, int(lm.x * w), int(lm.y * h), lm.x, lm.y)
            for idx, lm in enumerate(hand_landmarks)
        ]
        return landmarks, handedness

    def draw_landmarks(self, frame, landmarks):
        """Draw hand skeleton connections and landmark points on the frame."""
        if not landmarks:
            return

        points = {idx: (px, py) for idx, px, py, _, _ in landmarks}
        for start_idx, end_idx in HAND_CONNECTIONS:
            if start_idx in points and end_idx in points:
                cv2.line(frame, points[start_idx], points[end_idx], (0, 220, 120), 2)

        for idx, px, py, _, _ in landmarks:
            color = (0, 140, 255) if idx in TIP_IDS else (255, 255, 255)
            radius = 6 if idx in TIP_IDS else 4
            cv2.circle(frame, (px, py), radius, color, cv2.FILLED)

    @staticmethod
    def fingers_up(landmarks, handedness: str = "Right"):
        """Return a 5-element list [thumb, index, middle, ring, pinky] of 1 (up) or 0 (down)."""
        if len(landmarks) < 21:
            return [0, 0, 0, 0, 0]

        fingers = []
        # Thumb: compare distance from pinky MCP (17) to thumb tip (4) vs thumb IP (3)
        # This is invariant to mirroring/handedness when the palm faces the camera.
        pinky_mcp = landmarks[17]
        thumb_tip = landmarks[TIP_IDS[0]]
        thumb_ip = landmarks[TIP_IDS[0] - 1]
        tip_dist = (thumb_tip[1] - pinky_mcp[1]) ** 2 + (thumb_tip[2] - pinky_mcp[2]) ** 2
        ip_dist = (thumb_ip[1] - pinky_mcp[1]) ** 2 + (thumb_ip[2] - pinky_mcp[2]) ** 2
        fingers.append(1 if tip_dist > ip_dist * 1.15 else 0)

        # Other 4 fingers: tip y above PIP joint y
        for tip_id in TIP_IDS[1:]:
            tip_y = landmarks[tip_id][2]
            pip_y = landmarks[tip_id - 2][2]
            fingers.append(1 if tip_y < pip_y else 0)

        return fingers

    def close(self):
        self.landmarker.close()
