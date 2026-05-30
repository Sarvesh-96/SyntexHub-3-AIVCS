"""
face_utils.py  —  Face detection and emotion recognition.
"""

import cv2
import sys
import types
import numpy as np
from collections import deque, Counter

_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
if _cascade.empty():
    raise RuntimeError("Failed to load Haar Cascade. Check opencv-python install.")


def detect_faces(frame) -> list[dict]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    hits = _cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=6,
        minSize=(60, 60), flags=cv2.CASCADE_SCALE_IMAGE,
    )
    if len(hits) == 0:
        return []
    return [
        {"left": int(x), "top": int(y), "right": int(x+w), "bottom": int(y+h)}
        for x, y, w, h in hits
    ]


# ── FER / TF 2.16+ compatibility shim ────────────────────────────────────────
#
# fer 22.5.1 imports img_to_array from tensorflow.keras.preprocessing.image,
# which was removed in TF 2.16+ (keras 3). This shim registers the missing
# module before fer is imported so the import succeeds without patching fer.

def _patch_keras_preprocessing() -> bool:
    target = "tensorflow.keras.preprocessing.image"
    if target in sys.modules:
        return True

    try:
        import keras

        img_to_array = getattr(keras.utils, "img_to_array", None)
        load_img     = getattr(keras.utils, "load_img",     None)

        if img_to_array is None:
            from keras.preprocessing.image import img_to_array, load_img  # type: ignore

        img_shim               = types.ModuleType(target)
        img_shim.img_to_array  = img_to_array  # type: ignore
        img_shim.load_img      = load_img       # type: ignore

        prep_shim       = types.ModuleType("tensorflow.keras.preprocessing")
        prep_shim.image = img_shim

        for prefix in ("keras", "tensorflow.keras"):
            sys.modules[f"{prefix}.preprocessing"]       = prep_shim
            sys.modules[f"{prefix}.preprocessing.image"] = img_shim

        import tensorflow.keras as _tfk
        _tfk.preprocessing = prep_shim
        return True

    except Exception:
        return False


_patch_keras_preprocessing()

# ── FER import ────────────────────────────────────────────────────────────────

_FerClass = None
_fer_error = ""

try:
    import fer as _fer_mod
    if hasattr(_fer_mod, "FER"):
        _FerClass = _fer_mod.FER
    else:
        from fer.fer import FER as _FC   # type: ignore
        _FerClass = _FC
except Exception as exc:
    _fer_error = str(exc)


# ── Detector ──────────────────────────────────────────────────────────────────

class EmotionDetector:
    """
    Wraps FER for per-face emotion detection.
    Smooths output with a 6-frame majority-vote buffer.
    Degrades gracefully when FER / TensorFlow is unavailable.
    """

    _LABELS = {
        "happy":    "HAPPY",
        "neutral":  "NEUTRAL",
        "sad":      "SAD",
        "angry":    "ANGRY",
        "surprise": "SURPRISED",
        "disgust":  "DISGUST",
        "fear":     "FEAR",
    }
    MIN_CONF = 0.45

    def __init__(self):
        self._ok  = False
        self._buf: deque = deque(maxlen=6)

        if _FerClass is not None:
            try:
                self._fer = _FerClass(mtcnn=False)
                self._ok  = True
                print("[init] Emotion detector  : ready")
            except Exception as exc:
                print(f"[init] Emotion detector  : init failed — {exc}")
        else:
            print("[init] Emotion detector  : disabled (fer unavailable)")
            if _fer_error:
                print(f"       Reason : {_fer_error}")

    @property
    def available(self) -> bool:
        return self._ok

    def detect(self, frame, face: dict) -> tuple[str, float]:
        """Run FER on a face crop; buffer smooths the result."""
        if not self._ok:
            return "", 0.0

        x1, y1, x2, y2 = face["left"], face["top"], face["right"], face["bottom"]
        if (x2 - x1) < 48 or (y2 - y1) < 48:
            return self._smoothed()

        try:
            res = self._fer.detect_emotions(frame[y1:y2, x1:x2])
            if res:
                emo  = res[0]["emotions"]
                top  = max(emo, key=emo.get)
                conf = emo[top]
                if conf >= self.MIN_CONF:
                    self._buf.append((top, conf))
        except Exception:
            pass

        return self._smoothed()

    def _smoothed(self) -> tuple[str, float]:
        if not self._buf:
            return "", 0.0
        top_label = Counter(e[0] for e in self._buf).most_common(1)[0][0]
        avg_conf  = float(np.mean([e[1] for e in self._buf if e[0] == top_label]))
        return self._LABELS.get(top_label, top_label.upper()), avg_conf

    def reset(self):
        self._buf.clear()
