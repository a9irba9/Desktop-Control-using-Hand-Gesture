import math
import time
import numpy as np
import pyautogui

# Disable PyAutoGUI's built-in pause for responsive cursor movement
pyautogui.PAUSE = 0
pyautogui.FAILSAFE = True


class GestureController:
    """Translates hand landmarks and finger states into mouse actions."""

    def __init__(
        self,
        frame_width: int = 640,
        frame_height: int = 480,
        margin: int = 100,
        smoothening: float = 6.0,
        pinch_ratio: float = 0.32,
        click_cooldown: float = 0.4,
        deadzone: float = 2.5,
    ):
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.margin = margin
        self.smoothening = smoothening
        self.pinch_ratio = pinch_ratio
        self.click_cooldown = click_cooldown
        self.deadzone = deadzone

        self.screen_w, self.screen_h = pyautogui.size()
        self.prev_x, self.prev_y = None, None
        self.last_click_time = 0.0
        self.prev_scroll_y = None
        self._scroll_frames = 0
        self._left_pinch_frames = 0
        self._right_pinch_frames = 0
        self._left_clicked = False
        self._right_clicked = False
        self.pinch_release_ratio = pinch_ratio + 0.08

    @staticmethod
    def _distance(p1, p2) -> float:
        return math.hypot(p2[1] - p1[1], p2[2] - p1[2])

    def update(self, landmarks, fingers) -> str:
        """Execute the gesture corresponding to the current hand state and return its label."""
        if len(landmarks) < 21:
            self.prev_scroll_y = None
            self._scroll_frames = 0
            self._left_pinch_frames = 0
            self._right_pinch_frames = 0
            self._left_clicked = False
            self._right_clicked = False
            return "No Hand"

        wrist = landmarks[0]
        middle_mcp = landmarks[9]
        palm_size = max(self._distance(wrist, middle_mcp), 1.0)

        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        middle_tip = landmarks[12]

        now = time.time()

        # Open palm -> Neutral / Pause
        if sum(fingers) == 5:
            self.prev_scroll_y = None
            self._scroll_frames = 0
            self._left_pinch_frames = 0
            self._right_pinch_frames = 0
            self._left_clicked = False
            self._right_clicked = False
            return "Paused (Open Palm)"

        # Index + Middle up (Peace sign) -> Scroll mode (2-frame debounce)
        if fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 0 and fingers[4] == 0:
            self._scroll_frames += 1
            curr_y = index_tip[2]
            if self._scroll_frames >= 2 and self.prev_scroll_y is not None:
                dy = self.prev_scroll_y - curr_y
                if abs(dy) > 4:
                    pyautogui.scroll(int(dy * 5))
            self.prev_scroll_y = curr_y
            return "Scroll Mode"

        self.prev_scroll_y = None
        self._scroll_frames = 0

        # Scale-invariant pinch ratios
        left_ratio = self._distance(thumb_tip, index_tip) / palm_size
        right_ratio = self._distance(thumb_tip, middle_tip) / palm_size

        # Guard against closed fist / all fingers curled triggering pinches
        is_fist = sum(fingers[1:]) == 0 and left_ratio < self.pinch_release_ratio and right_ratio < self.pinch_release_ratio

        # Middle + Thumb pinch -> Right Click (edge-triggered, 2-frame debounce + hysteresis)
        right_threshold = self.pinch_release_ratio if self._right_clicked else self.pinch_ratio
        if not is_fist and right_ratio < right_threshold and right_ratio < left_ratio * 0.85:
            self._right_pinch_frames += 1
            if (
                self._right_pinch_frames >= 2
                and not self._right_clicked
                and now - self.last_click_time > self.click_cooldown
            ):
                pyautogui.rightClick()
                self.last_click_time = now
                self._right_clicked = True
            return "Right Click"
        else:
            self._right_pinch_frames = 0
            self._right_clicked = False

        # Index + Thumb pinch -> Left Click (edge-triggered, 2-frame debounce + hysteresis)
        left_threshold = self.pinch_release_ratio if self._left_clicked else self.pinch_ratio
        if not is_fist and left_ratio < left_threshold and left_ratio < right_ratio * 0.85:
            self._left_pinch_frames += 1
            if (
                self._left_pinch_frames >= 2
                and not self._left_clicked
                and now - self.last_click_time > self.click_cooldown
            ):
                pyautogui.click()
                self.last_click_time = now
                self._left_clicked = True
            return "Left Click"
        else:
            self._left_pinch_frames = 0
            self._left_clicked = False

        # Index finger up -> Move Cursor
        if fingers[1] == 1 and fingers[2] == 0 and fingers[3] == 0 and fingers[4] == 0:
            x_cam, y_cam = index_tip[1], index_tip[2]
            x_screen = float(
                np.clip(
                    np.interp(
                        x_cam, (self.margin, self.frame_width - self.margin), (1, self.screen_w - 2)
                    ),
                    1,
                    self.screen_w - 2,
                )
            )
            y_screen = float(
                np.clip(
                    np.interp(
                        y_cam, (self.margin, self.frame_height - self.margin), (1, self.screen_h - 2)
                    ),
                    1,
                    self.screen_h - 2,
                )
            )

            if self.prev_x is None or self.prev_y is None:
                self.prev_x, self.prev_y = x_screen, y_screen

            curr_x = self.prev_x + (x_screen - self.prev_x) / self.smoothening
            curr_y = self.prev_y + (y_screen - self.prev_y) / self.smoothening

            if math.hypot(curr_x - self.prev_x, curr_y - self.prev_y) >= self.deadzone:
                pyautogui.moveTo(curr_x, curr_y)
                self.prev_x, self.prev_y = curr_x, curr_y
            return "Move Cursor"

        return "Idle"
