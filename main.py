"""
main.py  —  AI Vision Control System
Real-time face detection, emotion recognition, hand gesture / ASL classification.

Controls:
  Q — quit
  S — toggle Gesture Mode / ASL Mode
  D — toggle debug overlay
"""

import cv2
import time
import numpy as np

from face_utils    import detect_faces, EmotionDetector
from gesture_utils import GestureDetector, GESTURE_ACTIONS
from sign_language import ASLDetector


# ── Palette ───────────────────────────────────────────────────────────────────
C_GREEN  = (0,   245, 170)
C_BLUE   = (0,   180, 255)
C_YELLOW = (0,   215, 255)
C_RED    = (40,   40, 230)
C_PURPLE = (185,  40, 240)
C_CYAN   = (220, 220,   0)
C_WHITE  = (235, 235, 235)
C_DIM    = (95,   95,  95)
C_DARK   = (10,   10,  18)

FONT      = cv2.FONT_HERSHEY_SIMPLEX
FONT_BOLD = cv2.FONT_HERSHEY_DUPLEX
FPS_ALPHA = 0.92


# ── Primitives ────────────────────────────────────────────────────────────────

def blend_rect(img, x1, y1, x2, y2, color, alpha=0.6):
    x1 = max(0, x1);  y1 = max(0, y1)
    x2 = min(img.shape[1], x2); y2 = min(img.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi  = img[y1:y2, x1:x2]
    fill = np.full_like(roi, color, dtype=np.uint8)
    cv2.addWeighted(fill, alpha, roi, 1.0 - alpha, 0, roi)


def txt(img, msg, pos, scale=0.55, color=C_WHITE, thickness=1, font=FONT):
    cv2.putText(img, msg, pos, font, scale, color, thickness, cv2.LINE_AA)


def rounded_rect(img, x1, y1, x2, y2, color, r=7, thickness=1):
    r = min(r, (x2 - x1) // 2, (y2 - y1) // 2)
    cv2.line(img, (x1+r, y1), (x2-r, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1+r, y2), (x2-r, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y1+r), (x1, y2-r), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1+r), (x2, y2-r), color, thickness, cv2.LINE_AA)
    cv2.ellipse(img, (x1+r, y1+r), (r, r), 0, 180, 270, color, thickness, cv2.LINE_AA)
    cv2.ellipse(img, (x2-r, y1+r), (r, r), 0, 270, 360, color, thickness, cv2.LINE_AA)
    cv2.ellipse(img, (x2-r, y2-r), (r, r), 0,   0,  90, color, thickness, cv2.LINE_AA)
    cv2.ellipse(img, (x1+r, y2-r), (r, r), 0,  90, 180, color, thickness, cv2.LINE_AA)


def glow_rect(img, x1, y1, x2, y2, color, r=7, thickness=1):
    dim = tuple(c // 4 for c in color)
    rounded_rect(img, x1-2, y1-2, x2+2, y2+2, dim, r=r+2, thickness=thickness+2)
    rounded_rect(img, x1,   y1,   x2,   y2,   color, r=r,   thickness=thickness)


# ── Vignette (cached) ─────────────────────────────────────────────────────────

_vig: dict = {}

def _vig_mask(h, w):
    if (h, w) not in _vig:
        cy, cx = h / 2, w / 2
        Y, X   = np.ogrid[:h, :w]
        d      = np.sqrt(((X - cx) / cx) ** 2 + ((Y - cy) / cy) ** 2)
        _vig[(h, w)] = np.clip(1.0 - d * 0.36, 0, 1).astype(np.float32)
    return _vig[(h, w)]

def vignette(frame):
    h, w = frame.shape[:2]
    m    = _vig_mask(h, w)
    return np.clip(frame.astype(np.float32) * m[:, :, np.newaxis], 0, 255).astype(np.uint8)


# ── HUD ───────────────────────────────────────────────────────────────────────

def draw_top_bar(img, fps, face_count, mode, debug):
    h, w = img.shape[:2]
    blend_rect(img, 0, 0, w, 48, C_DARK, alpha=0.80)
    cv2.line(img, (0, 48), (w, 48), (0, 85, 55), 1)

    title = "AI VISION CONTROL SYSTEM"
    (tw, _), _ = cv2.getTextSize(title, FONT_BOLD, 0.68, 2)
    txt(img, title, ((w - tw) // 2, 32), scale=0.68,
        color=C_GREEN, thickness=2, font=FONT_BOLD)

    fps_col = C_GREEN if fps > 24 else (C_YELLOW if fps > 12 else C_RED)
    txt(img, f"FPS  {fps:4.1f}", (14, 32), scale=0.54, color=fps_col)

    mode_label = "ASL MODE" if mode == "asl" else "GESTURE"
    mode_color = C_CYAN   if mode == "asl" else C_BLUE
    dbg_tag    = "  DBG" if debug else ""
    faces_str  = f"FACES  {face_count}   "
    (fsw, _), _ = cv2.getTextSize(faces_str, FONT, 0.50, 1)
    full       = faces_str + mode_label + dbg_tag
    (fw,  _), _ = cv2.getTextSize(full, FONT, 0.50, 1)
    rx = w - fw - 14
    txt(img, faces_str,        (rx, 32), scale=0.50, color=C_BLUE)
    txt(img, mode_label,       (rx + fsw, 32), scale=0.50, color=mode_color)
    if debug:
        (mw, _), _ = cv2.getTextSize(mode_label, FONT, 0.50, 1)
        txt(img, dbg_tag, (rx + fsw + mw, 32), scale=0.50, color=C_YELLOW)


def draw_bottom_gesture(img, gesture, action, act_col):
    h, w = img.shape[:2]
    blend_rect(img, 0, h - 48, w, h, C_DARK, alpha=0.80)
    cv2.line(img, (0, h - 48), (w, h - 48), (80, 20, 100), 1)

    g = gesture.upper() if gesture != "None" else "---"
    txt(img, f"GESTURE  {g}", (14, h - 16), scale=0.54, color=C_PURPLE)

    if action:
        label = f"ACTION  {action}"
        (aw, _), _ = cv2.getTextSize(label, FONT, 0.58, 1)
        txt(img, label, ((w - aw) // 2, h - 14), scale=0.58, color=act_col)

    hints = "S MODE  D DEBUG  Q QUIT"
    (hw, _), _ = cv2.getTextSize(hints, FONT, 0.40, 1)
    txt(img, hints, (w - hw - 14, h - 6), scale=0.40, color=C_DIM)


def draw_bottom_asl(img, letter, conf):
    h, w = img.shape[:2]
    blend_rect(img, 0, h - 48, w, h, C_DARK, alpha=0.80)
    cv2.line(img, (0, h - 48), (w, h - 48), (100, 80, 10), 1)

    txt(img, "ASL MODE", (14, h - 16), scale=0.54, color=C_CYAN)

    if letter:
        label  = f"LETTER  {letter}"
        conf_s = f"{int(conf * 100)}%"
        (lw, _), _ = cv2.getTextSize(label, FONT_BOLD, 0.72, 2)
        cx = (w - lw) // 2 - 30
        txt(img, label,  (cx, h - 12), scale=0.72,
            color=C_CYAN, thickness=2, font=FONT_BOLD)
        txt(img, conf_s, (cx + lw + 8, h - 14), scale=0.52, color=C_DIM)
    else:
        nl = "LETTER  ---"
        (nw, _), _ = cv2.getTextSize(nl, FONT, 0.56, 1)
        txt(img, nl, ((w - nw) // 2, h - 14), scale=0.56, color=C_DIM)

    hints = "S MODE  D DEBUG  Q QUIT"
    (hw, _), _ = cv2.getTextSize(hints, FONT, 0.40, 1)
    txt(img, hints, (w - hw - 14, h - 6), scale=0.40, color=C_DIM)


def draw_face_box(img, face, emotion="", emo_conf=0.0):
    x1, y1, x2, y2 = face["left"], face["top"], face["right"], face["bottom"]

    blend_rect(img, x1, y1, x2, y2, (0, 32, 16), alpha=0.10)
    glow_rect(img, x1, y1, x2, y2, C_GREEN, r=6, thickness=2)

    label = "FACE DETECTED"
    (lw, lh), _ = cv2.getTextSize(label, FONT, 0.46, 1)
    blend_rect(img, x1, y2 - lh - 8, x1 + lw + 10, y2, (0, 26, 13), alpha=0.72)
    txt(img, label, (x1 + 5, y2 - 4), scale=0.46, color=C_GREEN)

    if emotion:
        e_label = f"{emotion}  {int(emo_conf * 100)}%"
        (ew, eh), _ = cv2.getTextSize(e_label, FONT, 0.48, 1)
        ey = max(y1 - 8, eh + 4)
        blend_rect(img, x1, ey - eh - 4, x1 + ew + 10, ey + 4,
                   (20, 20, 0), alpha=0.70)
        txt(img, e_label, (x1 + 5, ey), scale=0.48, color=C_YELLOW)


def draw_debug_panel(img, dbg: dict | None, mode: str):
    """
    Compact overlay showing raw finger states, pinch distance, and confidence.
    Sits just below the top bar on the left side.
    """
    h, w  = img.shape[:2]
    px, py = 10, 52
    pw, ph = 415, 90

    blend_rect(img, px, py, px + pw, py + ph, C_DARK, alpha=0.82)
    rounded_rect(img, px, py, px + pw, py + ph, C_DIM, r=4, thickness=1)

    tag = "ASL DEBUG" if mode == "asl" else "GESTURE DEBUG"
    txt(img, tag, (px + 8, py + 17), scale=0.43, color=C_DIM)
    cv2.line(img, (px + 1, py + 24), (px + pw - 1, py + 24), (50, 50, 50), 1)

    if dbg is None:
        txt(img, "NO HAND DETECTED", (px + 8, py + 56),
            scale=0.52, color=C_DIM)
        return

    states = dbg["states"]
    pinch  = dbg["pinch"]
    conf   = dbg["confidence"]

    # Finger state dots
    labels = [("T", states["T"]), ("I", states["I"]), ("M", states["M"]),
              ("R", states["R"]), ("P", states["P"])]
    xc = px + 8
    for name, val in labels:
        col = C_GREEN if val else C_RED
        sym = "+" if val else "-"
        txt(img, f"{name}:{sym}", (xc, py + 48), scale=0.54, color=col, thickness=1)
        xc += 56

    # Metrics row
    tu = dbg.get("thumb_up", False)
    op = dbg.get("open_palm", False)
    txt(img, f"PINCH {pinch:.2f}", (px + 8, py + 74), scale=0.46, color=C_YELLOW)
    tu_col = C_GREEN if tu else C_DIM
    txt(img, f"THB_UP {'Y' if tu else 'N'}", (px + 110, py + 74), scale=0.46, color=tu_col)
    op_col = C_GREEN if op else C_DIM
    txt(img, f"PALM {'Y' if op else 'N'}", (px + 220, py + 74), scale=0.46, color=op_col)
    cc = C_GREEN if conf > 0.75 else (C_YELLOW if conf > 0.50 else C_RED)
    txt(img, f"CONF {int(conf * 100)}%", (px + 310, py + 74), scale=0.46, color=cc)


def draw_scan_line(img, tick):
    h, w = img.shape[:2]
    y = int((tick % 180) / 180 * (h - 100)) + 50
    cv2.line(img, (0, y), (w, y), (0, 52, 30), 1)


# ── Startup ───────────────────────────────────────────────────────────────────

def run_startup(window_name, cap, steps):
    ret, frame = cap.read()
    h, w = frame.shape[:2] if ret else (720, 1280)
    shown = []
    for msg, delay in steps:
        shown.append(msg)
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        title  = "AI VISION CONTROL SYSTEM"
        (tw, _), _ = cv2.getTextSize(title, FONT_BOLD, 0.88, 2)
        cv2.putText(canvas, title, ((w - tw) // 2, h // 2 - 55),
                    FONT_BOLD, 0.88, C_GREEN, 2, cv2.LINE_AA)
        cv2.line(canvas, (w // 2 - 195, h // 2 - 36),
                          (w // 2 + 195, h // 2 - 36), (0, 75, 48), 1)
        for i, s in enumerate(shown):
            col = C_GREEN if i == len(shown) - 1 else (40, 95, 60)
            cv2.putText(canvas, s, (w // 2 - 155, h // 2 - 4 + i * 30),
                        FONT, 0.60, col, 1, cv2.LINE_AA)
        cv2.imshow(window_name, canvas)
        cv2.waitKey(delay)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    emotion_det = EmotionDetector()
    gesture_det = GestureDetector(max_hands=1)
    asl_det     = ASLDetector(max_hands=1)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[error] Could not open webcam.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    window_name = "AI Vision Control System"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    run_startup(window_name, cap, [
        ("Initializing AI Vision System...", 380),
        ("Geometric Gesture Classifier Ready", 320),
        ("Emotion Detection " +
         ("Active" if emotion_det.available else "Disabled"), 280),
        ("Camera Ready", 220),
    ])

    mode    = "gesture"
    debug   = False
    fps_val = 30.0
    prev_t  = time.time()
    tick    = 0
    emo_cache: dict[int, tuple[str, float]] = {}

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.04)
            continue

        frame = cv2.flip(frame, 1)

        now     = time.time()
        fps_val = FPS_ALPHA * fps_val + (1 - FPS_ALPHA) / max(now - prev_t, 1e-6)
        prev_t  = now
        tick   += 1

        faces = detect_faces(frame)

        # Emotion every 10 frames; reset buffer when no faces present
        if not faces:
            emo_cache = {}
            if tick % 10 == 0:
                emotion_det.reset()
        elif tick % 10 == 0:
            emo_cache = {}
            for idx, face in enumerate(faces):
                em, ec = emotion_det.detect(frame, face)
                if em:
                    emo_cache[idx] = (em, ec)

        # Hand processing — only the active mode runs
        if mode == "gesture":
            gesture, conf, frame = gesture_det.process(frame)
            g = GESTURE_ACTIONS.get(gesture, GESTURE_ACTIONS["None"])
            action, act_col      = g["action"], g["color"]
            asl_letter, asl_conf = None, 0.0
            dbg_info = gesture_det.last_dbg
        else:
            asl_letter, asl_conf, frame = asl_det.process(frame)
            gesture, action, act_col    = "None", "", (120, 120, 120)
            dbg_info = asl_det.last_dbg

        frame = vignette(frame)

        for idx, face in enumerate(faces):
            em, ec = emo_cache.get(idx, ("", 0.0))
            draw_face_box(frame, face, em, ec)

        draw_scan_line(frame, tick)
        draw_top_bar(frame, fps_val, len(faces), mode, debug)

        if mode == "gesture":
            draw_bottom_gesture(frame, gesture, action, act_col)
        else:
            draw_bottom_asl(frame, asl_letter, asl_conf)

        if debug:
            draw_debug_panel(frame, dbg_info, mode)

        cv2.imshow(window_name, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            mode = "asl" if mode == "gesture" else "gesture"
        elif key == ord('d'):
            debug = not debug

    gesture_det.release()
    asl_det.release()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
