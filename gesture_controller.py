"""
Gesture Recognition Module for Nokia Snake Game
Handles hand tracking and gesture detection using MediaPipe
"""

from __future__ import annotations

import cv2
import mediapipe as mp
import numpy as np
from typing import Tuple, Optional


class GestureController:
    def __init__(self):
        """Initialize MediaPipe hands and gesture detection"""
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_face = mp.solutions.face_detection

        # Initialize hands detection
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        # Initialize face detection (for on-screen feedback)
        self.face_detection = self.mp_face.FaceDetection(
            model_selection=0,
            min_detection_confidence=0.5,
        )

        # ---- Tunables ----
        self.THRESH_X = 0.02          # movement needed for LEFT/RIGHT
        self.THRESH_Y = 0.02          # movement needed for UP/DOWN
        self.DOMINANCE = 1.2          # axis must be 20% stronger than the other axis
        self.COOLDOWN_FRAMES = 8      # frames to wait before accepting another swipe
        self.ALPHA = 0.4              # EMA smoothing factor [0..1], higher = more reactive

        # If your preview is flipped differently, you can flip axes here
        self.INVERT_X = False         # set True if RIGHT appears as LEFT
        self.INVERT_Y = False         # set True if UP appears as DOWN (normally False because we handle Y inversion)

        # ---- State ----
        self.previous_position: Optional[np.ndarray] = None  # last raw center
        self.smooth_pos: Optional[np.ndarray] = None         # EMA-smoothed center
        self.current_direction: Optional[str] = None
        self.gesture_cooldown: int = 0

    # ---------- helpers ----------

    def _hand_center(self, lms) -> np.ndarray:
        """
        Return a stable 2D center using wrist + MCPs (index/middle/ring).
        Landmarks are normalized [0..1].
        """
        WRIST = self.mp_hands.HandLandmark.WRIST
        INDEX_MCP = self.mp_hands.HandLandmark.INDEX_FINGER_MCP
        MIDDLE_MCP = self.mp_hands.HandLandmark.MIDDLE_FINGER_MCP
        RING_MCP = self.mp_hands.HandLandmark.RING_FINGER_MCP

        pts = [
            lms.landmark[WRIST],
            lms.landmark[INDEX_MCP],
            lms.landmark[MIDDLE_MCP],
            lms.landmark[RING_MCP],
        ]
        arr = np.array([[p.x, p.y] for p in pts], dtype=np.float32)
        return arr.mean(axis=0)

    def _ema(self, prev: Optional[np.ndarray], curr: np.ndarray, alpha: float) -> np.ndarray:
        if prev is None:
            return curr.copy()
        return alpha * curr + (1.0 - alpha) * prev

    # ---------- main API ----------

    def detect_gestures(self, frame: np.ndarray) -> Tuple[Optional[str], bool, np.ndarray]:
        """
        Detect hand gestures and return (direction, is_pinching, annotated_frame).
        The input frame is BGR and already mirrored by the caller.
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        hand_results = self.hands.process(rgb)
        face_results = self.face_detection.process(rgb)

        annotated = frame.copy()
        direction: Optional[str] = None
        is_pinching = False

        # Draw face for feedback
        if face_results.detections:
            for d in face_results.detections:
                mp.solutions.drawing_utils.draw_detection(annotated, d)

        if hand_results.multi_hand_landmarks:
            for lms in hand_results.multi_hand_landmarks:
                # Draw hand landmarks
                self.mp_drawing.draw_landmarks(
                    annotated,
                    lms,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                    self.mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2),
                )

                # ------- position (stable + smoothed) -------
                curr_center = self._hand_center(lms)  # [x, y] normalized
                self.smooth_pos = self._ema(self.smooth_pos, curr_center, self.ALPHA)

                # Compute deltas only when we have a previous position and cooldown expired
                if self.previous_position is not None and self.gesture_cooldown <= 0:
                    # raw movement
                    raw_dx = float(self.smooth_pos[0] - self.previous_position[0])
                    # invert image Y so positive means "up" on screen
                    raw_dy = float(self.previous_position[1] - self.smooth_pos[1])

                    # Optional axis flips (if your setup mirrors differently)
                    dx = -raw_dx if self.INVERT_X else raw_dx
                    dy = -raw_dy if self.INVERT_Y else raw_dy

                    # Decide axis and direction with thresholds + dominance
                    if abs(dx) >= self.THRESH_X or abs(dy) >= self.THRESH_Y:
                        if abs(dx) > abs(dy) * self.DOMINANCE and abs(dx) >= self.THRESH_X:
                            direction = "RIGHT" if dx > 0 else "LEFT"
                        elif abs(dy) > abs(dx) * self.DOMINANCE and abs(dy) >= self.THRESH_Y:
                            direction = "UP" if dy > 0 else "DOWN"
                        # else: movement wasn't clearly along one axis; ignore

                        if direction and direction != self.current_direction:
                            self.current_direction = direction
                            self.gesture_cooldown = self.COOLDOWN_FRAMES

                # ------- pinch detection (thumb + index close) -------
                thumb_tip = lms.landmark[self.mp_hands.HandLandmark.THUMB_TIP]
                index_tip = lms.landmark[self.mp_hands.HandLandmark.INDEX_FINGER_TIP]
                thumb = np.array([thumb_tip.x, thumb_tip.y], dtype=np.float32)
                indexf = np.array([index_tip.x, index_tip.y], dtype=np.float32)
                dist = float(np.linalg.norm(thumb - indexf))
                is_pinching = dist < 0.05

                if is_pinching:
                    cv2.putText(annotated, "SPEED BOOST!", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

                # update previous (use smoothed center for consistent deltas)
                self.previous_position = self.smooth_pos.copy()

        # cooldown tick
        if self.gesture_cooldown > 0:
            self.gesture_cooldown -= 1

        # HUD: current direction
        if self.current_direction:
            cv2.putText(annotated, f"Direction: {self.current_direction}",
                        (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        return self.current_direction, is_pinching, annotated

    def reset_gesture_state(self) -> None:
        """Reset gesture detection state"""
        self.previous_position = None
        self.smooth_pos = None
        self.current_direction = None
        self.gesture_cooldown = 0
