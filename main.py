import logging
import os
import time
import cv2
from hand_tracker import HandTracker
from gesture_controller import GestureController

FRAME_WIDTH = 640
FRAME_HEIGHT = 480
ACTIVE_MARGIN = 100
SHOW_CAMERA = False  # Set to False to hide the camera debug window
LOG_DIR = "logs"
LOG_FILE = os.path.join(LOG_DIR, "gesture_control.log")


def setup_logging():
    os.makedirs(LOG_DIR, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(LOG_FILE, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )


def main():
    setup_logging() # setup the logging
    logging.info("Starting Hand Gesture Mouse Control (SHOW_CAMERA=%s)", SHOW_CAMERA) # show the camera window if True

    cap = cv2.VideoCapture(0) # capturing the video
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH) # width of the frame
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT) # height of the frame

    if not cap.isOpened():
        logging.error("Could not open webcam (camera index 0).") # error message if the webcam is not opened
        raise RuntimeError("Could not open webcam (camera index 0).") # raise error if the webcam is not opened

    tracker = HandTracker(num_hands=1) # create the hand tracker
    controller = GestureController(
        frame_width=FRAME_WIDTH, # frame width
        frame_height=FRAME_HEIGHT, # frame height
        margin=ACTIVE_MARGIN, # margin around the frame
    )

    prev_time = time.time() # time
    last_action = None # last action

    try:
        while True:
            success, frame = cap.read()
            if not success:
                logging.warning("Failed to read frame from webcam; exiting loop.")
                break

            # Mirror image for natural hand-eye coordination
            frame = cv2.flip(frame, 1)

            landmarks, handedness = tracker.process(frame)
            fingers = tracker.fingers_up(landmarks, handedness or "Right")
            action_label = controller.update(landmarks, fingers)

            if action_label != last_action:
                logging.info("Action changed: %s", action_label)
                last_action = action_label

            if SHOW_CAMERA:
                tracker.draw_landmarks(frame, landmarks)

                # Draw active control bounding box
                cv2.rectangle(
                    frame,
                    (ACTIVE_MARGIN, ACTIVE_MARGIN),
                    (FRAME_WIDTH - ACTIVE_MARGIN, FRAME_HEIGHT - ACTIVE_MARGIN),
                    (255, 180, 0),
                    2,
                )

                # FPS calculation
                curr_time = time.time()
                fps = 1.0 / max(curr_time - prev_time, 1e-6)
                prev_time = curr_time

                # HUD overlay
                cv2.putText(
                    frame,
                    f"FPS: {int(fps)} | Action: {action_label}",
                    (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 150),
                    2,
                )

                cv2.imshow("Hand Gesture Mouse Control", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):  # 'q' or Esc
                    logging.info("Exit requested via keyboard.")
                    break
    except KeyboardInterrupt:
        logging.info("Interrupted by user (Ctrl+C).")
    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()
        logging.info("Shutdown complete.")


if __name__ == "__main__":
    main()

# Index finger up: Move cursor (mapped inside the active bounding box)
# Index + Thumb pinch: Left click
# Middle + Thumb pinch: Right click
# Index + Middle up: Scroll mode (vertical movement scrolls up/down)
# Open palm (5 fingers up): Pause / neutral