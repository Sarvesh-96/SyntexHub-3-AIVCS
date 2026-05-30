"""
sign_language.py  —  ASL letter recognition using geometric landmark analysis.

Shares HandAnalyzer with gesture_utils for consistent feature extraction.
Classifies letters: A, B, C, D, L, V, Y.
Toggle into this mode with S in main.py.
"""

import cv2
import numpy as np
import mediapipe as mp
from collections import deque, Counter

from gesture_utils import HandAnalyzer

mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles


def classify_asl(hand: HandAnalyzer) -> tuple[str, float]:
    """
    Rule-based ASL letter classifier.

    Letter reference (based on uploaded ASL chart):
      A — fist, thumb resting beside index (not tucked under)
      B — four fingers straight up, thumb folded across palm
      C — all fingers uniformly curved into a C-shape
      D — index finger up, others curled, thumb beside middle
      L — index up + thumb horizontal (L-shape)
      V — index + middle up (V / victory)
      Y — thumb + pinky extended, others closed

    Returns (letter, confidence). Empty string = no clear match.
    Checks ordered from most-specific to most-general to avoid false positives.
    """
    t, i, m, r, p = hand.finger_states()
    closed4 = not any([i, m, r, p])
    open4   = all([i, m, r, p])

    # L: thumb + index both up, others closed
    if t and i and not m and not r and not p:
        return "L", 0.85

    # V: index + middle, thumb and outer fingers closed
    if not t and i and m and not r and not p:
        return "V", 0.88

    # Y: thumb + pinky, middle three closed
    if t and not i and not m and not r and p:
        return "Y", 0.85

    # B: four fingers up, thumb tucked (no thumb extension)
    if not t and open4:
        return "B", 0.88

    # D: only index up, thumb partially adjacent to middle area
    if not t and i and not m and not r and not p:
        return "D", 0.82

    # A vs implicit Fist: all four closed
    # A has thumb beside the fist (thumb_extended=True);
    # a plain Fist has thumb wrapped over/under (thumb_extended=False).
    if closed4:
        if t:
            return "A", 0.78    # thumb beside = ASL A
        else:
            return "A", 0.50    # low confidence — could be Fist

    # C: all fingers uniformly curved (tip ≈ pip distance from wrist)
    curved = all(
        0.82 < (np.linalg.norm(hand.pts[tip] - hand.wrist) /
                (np.linalg.norm(hand.pts[pip] - hand.wrist) + 1e-6)) < 1.18
        for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]
    )
    if curved:
        return "C", 0.65

    return "", 0.0


class ASLDetector:
    THRESHOLD = 0.60   # only display letters above this confidence

    def __init__(self, max_hands: int = 1):
        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=0.75,
            min_tracking_confidence=0.65,
        )
        self._buf      = deque(maxlen=13)
        self.last_conf = 0.0
        self.last_dbg  = None
        print("[init] ASL detector      : ready  (7 letters: A B C D L V Y)")

    def process(self, frame):
        """Returns (letter_or_None, confidence, annotated_frame)."""
        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        raw, conf    = "", 0.0
        self.last_dbg = None

        if results.multi_hand_landmarks:
            for hand_lm in results.multi_hand_landmarks:
                analyzer  = HandAnalyzer(hand_lm.landmark)
                raw, conf = classify_asl(analyzer)
                dbg       = analyzer.debug_info()
                dbg["confidence"] = round(conf, 2)
                self.last_dbg     = dbg
                mp_drawing.draw_landmarks(
                    frame, hand_lm, mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )

        self.last_conf = conf
        # Only push to buffer if confidence clears the threshold
        self._buf.append(raw if conf >= self.THRESHOLD else "")
        counts = Counter(x for x in self._buf if x)
        letter = counts.most_common(1)[0][0] if counts else None
        return letter, conf, frame

    def release(self):
        self.hands.close()
