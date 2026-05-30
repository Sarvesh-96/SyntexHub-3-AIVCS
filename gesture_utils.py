"""
gesture_utils.py  —  Geometric hand gesture recognition.

A HandAnalyzer extracts normalised, orientation-agnostic features from
MediaPipe's 21 landmarks. A rule-based classifier uses those features
to identify 10 gestures. A GestureDebounce buffer prevents flickering.

Works for both left and right hands without relying on MediaPipe's
handedness label, which is unreliable after cv2.flip().
"""

import cv2
import numpy as np
import mediapipe as mp
from collections import deque, Counter

mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles


GESTURE_ACTIONS: dict[str, dict] = {
    "Thumbs Up":   {"action": "PLAY",      "color": (0,  230, 110)},
    "Fist":        {"action": "PAUSE",     "color": (0,  130, 255)},
    "Open Palm":   {"action": "VOLUME UP", "color": (0,  210, 255)},
    "Peace":       {"action": "SCREENSHOT","color": (200, 80, 255)},
    "Point Up":    {"action": "NEXT",      "color": (255, 140,  0)},
    "OK Sign":     {"action": "CONFIRM",   "color": (40,  220, 180)},
    "Rock Sign":   {"action": "BACK",      "color": (255,  60,  60)},
    "Call Me":     {"action": "CALL",      "color": (100, 200, 255)},
    "Point Right": {"action": "SKIP FWD",  "color": (255, 200,  40)},
    "Point Left":  {"action": "SKIP BACK", "color": (255, 200,  40)},
    "None":        {"action": "",          "color": (120, 120, 120)},
}


class HandAnalyzer:
    """
    Wraps MediaPipe landmark list and exposes geometric queries.

    All distances are normalised to palm scale (wrist → middle-MCP
    distance), so results are consistent at any camera distance.

    Handedness-agnostic: every method uses landmark positions rather
    than left/right labels, so both hands work equally well in a
    horizontally-flipped frame.
    """

    def __init__(self, landmarks):
        self.lm    = landmarks
        self.pts   = np.array([[l.x, l.y] for l in landmarks], dtype=np.float32)
        self.wrist = self.pts[0]
        self.scale = float(np.linalg.norm(self.pts[9] - self.wrist)) + 1e-6

    # ── Finger tests ────────────────────────────────────────────────────────

    def is_extended(self, tip: int, pip: int) -> bool:
        """
        True when the fingertip is further from the wrist than its PIP joint.
        Uses Euclidean distance, not the y-axis, so it works regardless of
        how the hand is tilted.
        """
        tip_d = np.linalg.norm(self.pts[tip] - self.wrist)
        pip_d = np.linalg.norm(self.pts[pip] - self.wrist)
        return tip_d > pip_d * 1.05

    def is_thumb_extended(self) -> bool:
        """Thumb tip is more than 0.5 palm-lengths from the index MCP."""
        return self.dist(4, 5) > 0.50

    def is_thumb_up(self) -> bool:
        """
        Thumb tip projects positively onto the hand's upward axis
        (wrist → middle MCP). Catches thumbs-up regardless of hand tilt.
        """
        axis      = self.pts[9] - self.wrist          # hand's 'up' direction
        thumb_vec = self.pts[4] - self.pts[2]         # thumb MCP → tip
        n = np.linalg.norm(axis)
        if n < 1e-6:
            return False
        return float(np.dot(thumb_vec, axis / n)) / self.scale > 0.12

    def is_open_palm(self) -> bool:
        """
        True when the hand is fully open (stop-sign / high-five shape).

        Why a dedicated method instead of using finger_states():
        The pinky is anatomically shorter and naturally droops 3-8% relative
        to the other fingers, causing is_extended(20, 18) to return False
        even on a clearly open hand. This method uses a lower factor for
        the pinky (0.95) and ring (1.02) while keeping strict checks on the
        three most reliable fingers and the thumb.
        """
        def chk(tip, pip, f):
            return (np.linalg.norm(self.pts[tip] - self.wrist) >
                    np.linalg.norm(self.pts[pip] - self.wrist) * f)

        return (
            chk(8,  6,  1.05) and   # index  — strict
            chk(12, 10, 1.05) and   # middle — strict
            chk(16, 14, 1.02) and   # ring   — slight leniency
            chk(20, 18, 0.95) and   # pinky  — lenient (natural droop)
            self.is_thumb_extended()
        )

    # ── Distance ────────────────────────────────────────────────────────────

    def dist(self, a: int, b: int) -> float:
        return float(np.linalg.norm(self.pts[a] - self.pts[b])) / self.scale

    # ── Combined state ───────────────────────────────────────────────────────

    def finger_states(self) -> tuple[bool, bool, bool, bool, bool]:
        """(thumb, index, middle, ring, pinky) — True = extended."""
        return (
            self.is_thumb_extended(),
            self.is_extended(8,  6),
            self.is_extended(12, 10),
            self.is_extended(16, 14),
            self.is_extended(20, 18),
        )

    def index_direction(self) -> np.ndarray:
        """Unit vector from index MCP to tip (screen-space pointing direction)."""
        d = self.pts[8] - self.pts[5]
        n = np.linalg.norm(d)
        return d / n if n > 1e-6 else np.zeros(2, dtype=np.float32)

    def debug_info(self) -> dict:
        t, i, m, r, p = self.finger_states()
        return {
            "states":    {"T": t, "I": i, "M": m, "R": r, "P": p},
            "pinch":     round(self.dist(4, 8), 2),
            "thumb_up":  self.is_thumb_up(),
            "open_palm": self.is_open_palm(),
        }


# ── Classifier ───────────────────────────────────────────────────────────────

def classify_gesture(hand: HandAnalyzer) -> tuple[str, float]:
    """
    Rule-based classifier. More specific / ambiguous checks come first.
    Returns (gesture_name, confidence 0-1).
    """
    t, i, m, r, p = hand.finger_states()
    pinch   = hand.dist(4, 8)
    closed4 = not any([i, m, r, p])
    open4   = all([i, m, r, p])

    # OK Sign — thumb-index pinch, three fingers open
    if pinch < 0.38 and m and r and p:
        return "OK Sign", 0.90

    # Open Palm — dedicated method handles pinky droop edge case
    if hand.is_open_palm():
        return "Open Palm", 0.92

    # Call Me — thumb + pinky, middle three closed
    if t and not i and not m and not r and p:
        return "Call Me", 0.86

    # Thumbs Up — thumb out, four fingers closed
    if t and closed4:
        return "Thumbs Up", 0.88 if hand.is_thumb_up() else 0.65

    # Fist — all five closed
    if not t and closed4:
        return "Fist", 0.92

    # Rock Sign — index + pinky, middle two closed
    if not t and i and not m and not r and p:
        return "Rock Sign", 0.86

    # Peace — index + middle, ring + pinky closed
    if not t and i and m and not r and not p:
        return "Peace", 0.88

    # Point — only index; sub-classify by direction
    if not t and i and not m and not r and not p:
        d = hand.index_direction()
        if d[1] < -0.60:               # clearly upward
            return "Point Up", 0.85
        if d[0] >  0.50:               # pointing right on screen
            return "Point Right", 0.80
        if d[0] < -0.50:               # pointing left on screen
            return "Point Left", 0.80
        return "Point Up", 0.72        # ambiguous but mostly up

    return "None", 0.0


# ── Debounce ─────────────────────────────────────────────────────────────────

class GestureDebounce:
    """
    Requires N consecutive frames agreeing before switching output.
    Holds the output for an additional M frames after a switch to
    prevent rapid back-and-forth oscillation.
    """

    def __init__(self, confirm: int = 5, hold: int = 8):
        self._buf     = deque(maxlen=14)
        self._out     = "None"
        self._hold    = 0
        self._confirm = confirm
        self._hold_n  = hold

    def update(self, raw: str) -> str:
        self._buf.append(raw)
        if self._hold > 0:
            self._hold -= 1
            return self._out
        recent = list(self._buf)[-self._confirm:]
        if len(recent) < self._confirm:
            return self._out
        top, cnt = Counter(recent).most_common(1)[0]
        if cnt >= self._confirm - 1 and top != self._out:
            self._out  = top
            self._hold = self._hold_n
        return self._out


# ── Detector ─────────────────────────────────────────────────────────────────

class GestureDetector:

    def __init__(self, max_hands: int = 1):
        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=0.75,
            min_tracking_confidence=0.65,
        )
        self._debounce = GestureDebounce(confirm=5, hold=8)
        self.last_conf = 0.0
        self.last_dbg  = None
        print("[init] Gesture detector  : ready  (10 gestures, geometric classifier)")

    def process(self, frame):
        """Returns (gesture_name, confidence, annotated_frame)."""
        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        raw, conf    = "None", 0.0
        self.last_dbg = None

        if results.multi_hand_landmarks:
            for hand_lm in results.multi_hand_landmarks:
                analyzer  = HandAnalyzer(hand_lm.landmark)
                raw, conf = classify_gesture(analyzer)
                dbg       = analyzer.debug_info()
                dbg["confidence"] = round(conf, 2)
                self.last_dbg     = dbg
                mp_drawing.draw_landmarks(
                    frame, hand_lm, mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )

        self.last_conf = conf
        return self._debounce.update(raw), conf, frame

    def release(self):
        self.hands.close()
