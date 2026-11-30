# Desktop Control Using Hand Gestures

A real-time, webcam-based virtual mouse controller that translates hand gestures into desktop mouse movements, clicks, and scrolling using OpenCV, MediaPipe, and PyAutoGUI.

## What It Does

The application captures live video from your webcam, tracks 21 3D hand landmarks, classifies hand poses and finger states, and maps them to standard desktop mouse actions:

| Gesture | Hand Pose | Action |
| :--- | :--- | :--- |
| **Move Cursor** | Index finger up (middle, ring, pinky down) | Moves the mouse cursor smoothly within the active screen area |
| **Left Click** | Thumb + Index finger pinch | Performs a single left mouse click (edge-triggered) |
| **Right Click** | Thumb + Middle finger pinch | Performs a single right mouse click (edge-triggered) |
| **Scroll Mode** | Index + Middle fingers up (peace sign) | Moving your hand up/down scrolls vertically |
| **Pause / Neutral** | Open palm (all 5 fingers up) | Pauses cursor movement and resets gesture states |
| **Idle** | Closed fist or unrecognized pose | No mouse action is performed |

---

## How It Works

The system is split into three modules that form a real-time processing pipeline:

### 1. Video Capture & HUD (`main.py`)
- Opens the default webcam (`cv2.VideoCapture(0)`) at `640x480` resolution and mirrors each frame horizontally (`cv2.flip(frame, 1)`) for natural hand-eye coordination.
- Passes each frame to `HandTracker` to extract landmarks and finger states, then passes those to `GestureController` to execute the corresponding mouse action.
- Draws an active control bounding box (`ACTIVE_MARGIN = 100` px from each edge), hand skeleton overlay, FPS counter, and current action label on the debug window (`SHOW_CAMERA = True`).
- Logs action transitions to `logs/gesture_control.log` and exits cleanly on `q`, `Esc`, or `Ctrl+C`.

### 2. Hand Landmark & Finger-State Detection (`hand_tracker.py`)
- Uses MediaPipe's `HandLandmarker` (`models/hand_landmarker.task`) in `VIDEO` running mode with monotonic timestamps (`+33 ms` per frame) to detect 21 hand landmarks for a single hand.
- **Mirror-Invariant Thumb Detection**: Instead of relying on x-axis handedness (which inverts when the webcam frame is mirrored), `fingers_up()` compares the squared Euclidean distance from `pinky_mcp` (landmark `17`) to `thumb_tip` (`4`) versus `thumb_ip` (`3`). If the tip is significantly farther (`> 1.15x`), the thumb is marked as extended (`1`).
- **Finger Extension**: For the index (`8`), middle (`12`), ring (`16`), and pinky (`20`) fingers, a finger is marked up (`1`) when its tip y-coordinate is above its PIP joint y-coordinate.

### 3. Gesture Classification & Mouse Control (`gesture_controller.py`)
- **Scale-Invariant Pinch Ratios**: Computes `palm_size` as the distance between `wrist` (`0`) and `middle_mcp` (`9`), then normalizes thumb-to-index (`left_ratio`) and thumb-to-middle (`right_ratio`) distances by `palm_size`. This keeps pinch detection consistent regardless of how close or far your hand is from the camera.
- **Fist Guard & Distinctness Check**: Prevents a closed fist or curled hand from triggering accidental clicks by checking `is_fist` (all 4 fingers down with both pinch ratios small) and requiring the pinched finger to be distinctly closer to the thumb than the other finger (`< 0.85 * other_ratio`).
- **Debouncing & Hysteresis**:
  - Clicks require **2 consecutive frames** below `pinch_ratio` (`0.32`) and respect `click_cooldown` (`0.4s`).
  - Once clicked, the pinch must open past `pinch_release_ratio` (`pinch_ratio + 0.08`) before it can trigger again, preventing jitter-induced double clicks.
  - `Scroll Mode` requires 2 consecutive frames before scrolling (`pyautogui.scroll(int(dy * 5))`) to filter out single-frame flickers.
- **Cursor Mapping, Smoothing & Safety**:
  - Maps the index finger tip `(x, y)` from the inner bounding box `[margin, frame_dim - margin]` to screen coordinates, clamped to `[1, screen_w - 2]` and `[1, screen_h - 2]` so it never hits `(0, 0)` and triggers `pyautogui.FAILSAFE`.
  - Applies exponential smoothing (`smoothening = 6.0`) and a movement `deadzone` (`2.5` px) to eliminate hand tremor.

---

## Project Structure

```text
├── main.py                  # Webcam loop, HUD overlay, and logging
├── hand_tracker.py          # MediaPipe HandLandmarker wrapper & finger-state logic
├── gesture_controller.py    # Gesture classification, debouncing, and PyAutoGUI control
├── requirements.txt         # Python dependencies
├── models/
│   └── hand_landmarker.task # MediaPipe hand landmarker model
└── logs/
    └── gesture_control.log  # Runtime action & status logs
```

---

## Setup & Usage

1. **Activate the virtual environment** (or install dependencies from `requirements.txt`):
   ```powershell
   venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Ensure the MediaPipe model is present** at `models/hand_landmarker.task`.

3. **Run the application**:
   ```powershell
   venv\Scripts\python.exe main.py
   ```

4. **Quit**: Press `q` or `Esc` in the camera window, or `Ctrl+C` in the terminal.
