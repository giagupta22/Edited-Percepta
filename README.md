# Percepta — Voice-Assisted Computer Vision for the Visually Impaired

A real-time computer vision application controlled entirely by voice, designed to assist visually impaired users. Point a webcam at any scene, activate the voice assistant, speak a command, and the app captures the image, runs the selected analysis, and reads the results aloud.

The whole pipeline runs **fully offline** and **without PyTorch**, so it targets low-power hardware (e.g. Raspberry Pi) while still running on a Windows dev machine. Voice commands and text recognition support **English and Hindi**.

---

## Features

| Mode | Voice Command | What it does |
|---|---|---|
| Object Detection | *"object detection"* | Detects up to 80 COCO objects, labels each as Indoor or Outdoor |
| Color Detection | *"color detection"* | Finds the 5 dominant colors in the scene with percentages |
| Text Extraction (OCR) | *"text extraction"* | Reads all text visible in the image (English + Devanagari), in reading order |

All results are **printed to the terminal** and **spoken aloud** via offline neural TTS — no internet required at any stage.

---

## Architecture

Every model runs offline via ONNX Runtime or TFLite — no PyTorch, no cloud APIs:

| Stage | Engine | Model |
|---|---|---|
| Speech-to-text | [Vosk](https://alphacephei.com/vosk/) (Kaldi) | `vosk-model-small-en-in-0.4` (Indian-accented English) |
| Object detection | TFLite (`tflite-runtime` on Pi, `tensorflow.lite` fallback on Windows) | YOLOv8n INT8 (`yolov8n_int8.tflite`) |
| Color detection | OpenCV K-Means | — |
| OCR | [RapidOCR](https://github.com/RapidAI/RapidOCR) (ONNX Runtime) | PP-OCRv3 Devanagari + Latin |
| Text-to-speech | [Piper](https://github.com/rhasspy/piper) (ONNX Runtime) | `en_US-lessac-medium` |

---

## Project Structure

```
Percepta/
├── main.py             # App entry point — camera loop, UI, voice flow state machine
├── detector.py         # YOLOv8n INT8 TFLite object detection + Indoor/Outdoor classification
├── color_detector.py   # Dominant color detection using OpenCV K-Means clustering
├── ocr.py              # OCR via RapidOCR — Devanagari + Latin, sorted into reading order
├── speech.py           # Thread-safe offline neural TTS engine (Piper)
├── voice_input.py      # Microphone listener + offline ASR (Vosk) + command parser
├── requirements.txt    # Python dependencies
├── models/             # Model files (git-ignored; some auto-download, some manual — see Setup)
├── .gitignore
└── README.md
```

### File Details

**`main.py`** — Entry point. Manages the OpenCV camera window, renders the on-screen microphone button, handles mouse clicks and keyboard shortcuts, and runs the voice assistant flow in a background thread. State machine: `idle → preparing → listening → processing → result → idle`.

**`detector.py`** — Runs a YOLOv8n model exported to INT8 TFLite through the lightweight `tflite-runtime` interpreter (falls back to `tensorflow.lite` on machines without it). Letterbox preprocessing and box-decode + non-max-suppression postprocessing are reimplemented with NumPy/OpenCV (no ultralytics at runtime). Each detected object is classified Indoor / Outdoor / Unknown and drawn with a color-coded box. Results are spoken.

**`color_detector.py`** — Runs OpenCV K-Means clustering (`k=5`) on the frame, maps each cluster center to a named color via HSV lookup, and renders a color-swatch panel below the image. Results are spoken.

**`ocr.py`** — Flips the captured frame, runs RapidOCR with a Devanagari+Latin recognition model (so it reads Hindi and English), sorts detected text into reading order (top-to-bottom, left-to-right), draws polygon outlines, and renders the extracted text in a panel. Model files auto-download on first run.

**`speech.py`** — Thread-safe TTS wrapper around Piper (neural, ONNX Runtime, cross-platform). A single persistent worker thread owns the voice + audio stream; all `speak()` calls push onto a `queue.Queue` and are processed sequentially. Supports non-blocking (`speak()`) and blocking (`speak_sync()`) calls plus `is_speaking()`. The voice model auto-downloads on first run.

**`voice_input.py`** — Records from the default microphone via `SpeechRecognition`, then transcribes offline with Vosk (no cloud API). The loader supports multiple models at once (each utterance is transcribed through every loaded model and the transcripts merged), so a Hindi model can be added in one line. `parse_command()` maps free-form English **and** Hindi speech to one of three modes by keyword matching.

---

## Setup

### 1. Clone the repo

```bash
git clone <your-repo-url>
cd Percepta
```

### 2. Create and activate a virtual environment

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

> **`onnxruntime` pin:** `requirements.txt` pins `onnxruntime==1.20.1`. Newer builds (1.27+) can fail to load on Windows without the latest Visual C++ redistributable.
>
> **`pyaudio` on Windows:** If `pip install pyaudio` fails, install a prebuilt wheel:
> ```powershell
> pip install pipwin
> pipwin install pyaudio
> ```
>
> **Object detection on Windows:** `tflite-runtime` only installs on Linux (see the marker in `requirements.txt`). On Windows, `detector.py` falls back to `tensorflow.lite`, so install TensorFlow separately if you want object detection on a Windows dev box: `pip install tensorflow`.

### 4. Download the models

Two models **auto-download** on first use — no action needed:
- **OCR** (RapidOCR Devanagari + detection) → `models/`
- **TTS** (Piper `en_US-lessac-medium`) → `models/piper/`

Two models must be placed **manually** into `models/` (they are not auto-downloaded):

| Model | Source | Destination |
|---|---|---|
| Vosk ASR | [alphacephei.com/vosk/models](https://alphacephei.com/vosk/models) — download & unzip `vosk-model-small-en-in-0.4` | `models/vosk-model-small-en-in-0.4/` |
| YOLOv8n TFLite | Export once on a dev machine with ultralytics (below) | `models/yolov8n_int8.tflite` |

To export the YOLO model (run on a machine that has `ultralytics`, not on the Pi):

```bash
yolo export model=yolov8n.pt format=tflite int8=True imgsz=640
# produces yolov8n_full_integer_quant.tflite — copy it to models/yolov8n_int8.tflite
```

> `models/` is git-ignored, so model files are never committed to the repo.

### 5. Run

```powershell
python main.py
```

---

## How to Use

1. The app opens a camera window with a **MIC** button at the bottom center.
2. Click the **MIC** button or press **`V`** to activate the voice assistant.
3. The button turns red and the app says *"Listening. Say object detection, color detection, or text extraction."*
4. Speak your command (English or Hindi).
5. The app captures the current frame, runs the selected analysis, and **speaks the results**.
6. Once the result is fully read out, the MIC button resets to grey — ready for the next command.
7. Press **`Q`** or **`ESC`** to quit.

### Accepted Voice Commands

| Mode | English keywords | Hindi keywords |
|---|---|---|
| Object Detection | object, detect, item, thing, indoor, outdoor | ऑब्जेक्ट, वस्तु, चीज, सामान, पहचान, डिटेक्ट |
| Color Detection | color, colour | रंग, कलर, rang |
| Text Extraction | text, ocr, read, extract, word, letter, writing | टेक्स्ट, ओसीआर, पढ़, शब्द, अक्षर, लिख |

---

## Object Detection — All 80 COCO Classes

YOLOv8n is trained on the [COCO dataset](https://cocodataset.org/) (80 classes). Each detected class is labelled **Indoor**, **Outdoor**, or **Unknown** (e.g. `person`, which appears everywhere).

### Indoor

Furniture & rooms: chair, couch, bed, dining table, toilet, potted plant · Electronics: tv, laptop, mouse, remote, keyboard, cell phone, microwave, oven, toaster, sink, refrigerator · Kitchen & food: bottle, wine glass, cup, fork, knife, spoon, bowl, banana, apple, sandwich, orange, broccoli, carrot, hot dog, pizza, donut, cake · Personal items: tie, handbag, suitcase · Decor & misc: book, clock, vase, scissors, teddy bear, hair drier, toothbrush · Pets: cat, dog

### Outdoor

Vehicles: bicycle, car, motorcycle, airplane, bus, train, truck, boat · Street infrastructure: traffic light, fire hydrant, stop sign, parking meter, bench · Wild & farm animals: bird, horse, sheep, cow, elephant, bear, zebra, giraffe · Sports & recreation: frisbee, skis, snowboard, sports ball, kite, baseball bat, baseball glove, skateboard, surfboard, tennis racket · Accessories: backpack, umbrella

### Unknown

Any class not in the two sets above (e.g. `person`) is reported without an Indoor/Outdoor tag to avoid misleading output.

---

## Color Detection — Named Colors

K-Means finds the 5 most dominant colors; each cluster center is mapped to a name via HSV range lookup:

`Red · Orange · Yellow · Green · Cyan · Blue · Purple · Pink · White · Black · Gray · Brown`

---

## Dependencies

| Package | Purpose |
|---|---|
| `opencv-python` | Camera capture, image processing, UI rendering |
| `tflite-runtime` (Linux) / `tensorflow` (Windows dev) | YOLOv8n TFLite inference |
| `rapidocr-onnxruntime` | Offline OCR (Devanagari + Latin) |
| `onnxruntime` (pinned `1.20.1`) | Runtime for RapidOCR and Piper |
| `piper-tts` | Offline neural text-to-speech |
| `vosk` | Offline speech-to-text |
| `SpeechRecognition` | Microphone capture front-end |
| `pyaudio` | Audio I/O backend |
| `Pillow` | Image format support |
| `numpy` | Array operations |
| `scikit-learn` | Clustering / numeric support |

---

## Requirements

- Python 3.10+
- Windows 10/11 or Linux (incl. Raspberry Pi)
- Webcam
- Microphone
- **No internet connection required at runtime** (all inference is offline; models are fetched once during setup)
