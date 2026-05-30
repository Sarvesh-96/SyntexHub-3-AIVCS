# AI Vision Control System

Real-time hand gesture recognition, ASL letter classification, face detection, and emotion recognition — running locally with a dark cyberpunk HUD overlay.

---

## Overview

AI Vision Control System is a Python application that uses your webcam to detect hands and faces in real time. It identifies hand gestures and maps them to system actions (play, pause, skip, etc.), recognises a set of ASL letters, detects faces with bounding boxes, and classifies facial emotions — all rendered in a dark HUD at full HD resolution.

The gesture and ASL classifiers are purely geometric: they use MediaPipe 21-point hand landmarks with rule-based logic, so no training data or model files are needed. Emotion detection uses the FER library on top of TensorFlow and degrades gracefully if those packages are unavailable.

---

## Features

- **Gesture Recognition** — 10 gestures mapped to media/system actions
- **ASL Recognition** — 7 ASL letters (A B C D L V Y) via landmark geometry
- **Face Detection** — Haar Cascade, multi-face, real-time
- **Emotion Detection** — 7 emotions via FER (smoothed over 6 frames)
- **Debug Overlay** — finger states, pinch distance, confidence readout
- **Handedness-agnostic** — works for left and right hands equally after horizontal flip
- **Dark cyberpunk HUD** — FPS counter, mode indicator, face/emotion labels

---

## Technologies Used

| Library | Version | Purpose |
|---|---|---|
| OpenCV | 4.10.0.84 | Camera capture, face detection, HUD rendering |
| MediaPipe | 0.10.9 | Hand landmark detection |
| NumPy | 1.26.4 | Geometric computations |
| FER | 22.5.1 | Facial emotion recognition |
| TensorFlow | 2.19.1 | FER backend |
| tf-keras | 2.19.0 | TF 2.16+ / Keras 3 compatibility for FER |
| MoviePy | 1.0.3 | FER dependency |
| Pillow | 10.4.0 | Image utilities |

---

## Installation

**Requirements:** Python 3.11 (recommended), a working webcam.

```bash
# 1. Clone the repository
git clone https://github.com/Sarvesh-96/SyntexHub-3-AIVCS.git
cd ai_vision_control_system

# 2. Create and activate a virtual environment
python3.11 -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

> **macOS Apple Silicon (M1/M2/M3):** Replace `tensorflow==2.19.1` with
> `tensorflow-macos` in `requirements.txt`, then optionally add
> `tensorflow-metal` for GPU acceleration.

> **Emotion detection is optional.** If TensorFlow or FER fail to install,
> the system continues running without emotion labels — no crash occurs.

---

## How to Run

```bash
python main.py
```

On first run, FER downloads its emotion model (~25 MB) to `~/.fer/`.
Startup takes 3–5 seconds; you will see `[init]` messages for each module.

---

## Supported Gestures

Gesture Mode is the default. All gestures work for both left and right hands.

| Gesture | How to Make It | Action |
|---|---|---|
| Thumbs Up | Thumb raised, four fingers closed | PLAY |
| Fist | All five fingers closed | PAUSE |
| Open Palm | All five fingers fully extended | VOLUME UP |
| Peace | Index + middle up, others closed | SCREENSHOT |
| Point Up | Index only, pointing upward | NEXT |
| OK Sign | Thumb + index pinched, other three open | CONFIRM |
| Rock Sign | Index + pinky up, middle two closed | BACK |
| Call Me | Thumb + pinky extended, middle three closed | CALL |
| Point Right | Index only, pointing right | SKIP FWD |
| Point Left | Index only, pointing left | SKIP BACK |

---

## Supported ASL Letters

Switch to ASL Mode with **S**. Recognised letters:

| Letter | Hand Shape |
|---|---|
| A | Fist with thumb beside index finger |
| B | Four fingers straight up, thumb folded across palm |
| C | All fingers uniformly curved into a C-shape |
| D | Index finger up, others curled, thumb beside middle |
| L | Index up + thumb horizontal (L-shape) |
| V | Index + middle up (V / victory sign) |
| Y | Thumb + pinky extended, middle three closed |

---

## Emotion Detection

FER classifies seven emotions on detected face crops, smoothed over a 6-frame majority-vote buffer to reduce flickering:

`HAPPY` · `NEUTRAL` · `SAD` · `ANGRY` · `SURPRISED` · `DISGUST` · `FEAR`

Emotion labels appear above each face bounding box with a confidence percentage. Detection runs every 10 frames to keep FPS stable.

---

## Controls / Keyboard Shortcuts

| Key | Action |
|---|---|
| `Q` | Quit the application |
| `S` | Toggle between Gesture Mode and ASL Mode |
| `D` | Toggle the debug overlay (finger states, pinch, confidence) |

---

## Project Structure

```
ai_vision_control_system/
├── main.py             # Main loop, HUD rendering, keyboard handling
├── gesture_utils.py    # HandAnalyzer, rule-based gesture classifier, debounce
├── sign_language.py    # Rule-based ASL letter classifier
├── face_utils.py       # Haar Cascade face detection, FER emotion detector
├── requirements.txt    # Pinned dependencies
├── .gitignore
└── README.md
```

---

## Future Improvements

- Expand ASL support to the full 26-letter alphabet
- Add gesture-to-keystroke binding via `pynput` for real system control
- Support multiple simultaneous hands for two-hand gestures
- Add a confidence threshold slider in the debug overlay
- Package as a standalone executable with PyInstaller
- Add a settings file for remapping gesture actions

---

