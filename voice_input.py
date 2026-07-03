import json
from pathlib import Path

import speech_recognition as sr
from vosk import KaldiRecognizer, Model, SetLogLevel

# ---------------------------------------------------------------------------
# Vosk (offline Kaldi ASR) replaces the PyTorch + transformers Whisper pipeline.
# Vosk has no PyTorch dependency and its small models (~40-50 MB each) are built
# for ARM/Raspberry Pi, so ASR no longer keeps a PyTorch runtime resident on the
# always-on voice path.
#
# Currently using the small Indian-accented English model only. The loader
# supports several models at once (each utterance is transcribed through every
# loaded model and the transcripts are merged), so re-adding the Hindi model
# later is a one-line change in MODEL_SPECS. parse_command() already matches
# both English and Hindi keywords regardless.
#
# Model (download + unzip once into ./models, from https://alphacephei.com/vosk/models):
#   vosk-model-small-en-in-0.4     ->  models/vosk-model-small-en-in-0.4/   (~36 MB)
#
# The small model fits easily in 512 MB (Vosk is lightweight, no PyTorch). If a
# model folder is missing it is skipped with a warning; at least one is required.
# ---------------------------------------------------------------------------

SetLogLevel(-1)  # silence Vosk's verbose Kaldi logging on stderr

SAMPLE_RATE = 16000
_MODELS_ROOT = Path(__file__).resolve().parent / "models"

# (label, folder) pairs — order does not matter; all present models are used.
# Using the Indian-accented English model only for now. To also recognise Hindi
# commands, add: ("hi", _MODELS_ROOT / "vosk-model-small-hi-0.22")
MODEL_SPECS = [
    ("en-in", _MODELS_ROOT / "vosk-model-small-en-in-0.4"),
]

_recognizer = None
_vosk_models = None


def _get_recognizer():
    global _recognizer
    if _recognizer is None:
        _recognizer = sr.Recognizer()
        _recognizer.energy_threshold = 300
        _recognizer.dynamic_energy_threshold = True
        _recognizer.pause_threshold = 0.8
    return _recognizer


def _get_vosk_models():
    """Load every available Vosk model once. Returns a list of (label, Model)."""
    global _vosk_models
    if _vosk_models is None:
        _vosk_models = []
        for label, path in MODEL_SPECS:
            if not path.exists():
                print(f"[VOICE] WARNING: Vosk '{label}' model not found at {path} — skipping.")
                continue
            print(f"[VOICE] Loading Vosk '{label}' model from {path}...")
            _vosk_models.append((label, Model(str(path))))

        if not _vosk_models:
            expected = "\n  ".join(str(p) for _, p in MODEL_SPECS)
            raise FileNotFoundError(
                "No Vosk models found. Download the small Hindi and English "
                "models from https://alphacephei.com/vosk/models and unzip them "
                f"into 'models/':\n  {expected}"
            )
        print(f"[VOICE] Vosk ready ({len(_vosk_models)} model(s)).")
    return _vosk_models


def _transcribe(raw_audio: bytes) -> str:
    """Run the audio through every loaded model and merge the transcripts."""
    parts = []
    for label, model in _get_vosk_models():
        rec = KaldiRecognizer(model, SAMPLE_RATE)
        rec.AcceptWaveform(raw_audio)
        text = json.loads(rec.FinalResult()).get("text", "").strip()
        if text:
            print(f"[VOICE] ({label}) heard: '{text}'")
            parts.append(text)
    return " ".join(parts).lower()


def listen_for_command(timeout: int = 7, on_ready=None) -> str | None:
    r = _get_recognizer()
    try:
        _get_vosk_models()  # load up front so mic isn't held open during model load
        with sr.Microphone(sample_rate=SAMPLE_RATE) as source:
            print("[VOICE] Adjusting for ambient noise...")
            r.adjust_for_ambient_noise(source, duration=0.5)
            if on_ready:
                on_ready()
            print("[VOICE] Listening...")
            audio = r.listen(source, timeout=timeout, phrase_time_limit=5)

        print("[VOICE] Transcribing with Vosk...")
        raw_audio = audio.get_raw_data(convert_rate=SAMPLE_RATE, convert_width=2)
        text = _transcribe(raw_audio)
        print(f"[VOICE] Merged transcript: '{text}'")
        return text or None

    except sr.WaitTimeoutError:
        print("[VOICE] Timeout - no speech detected.")
        return None
    except Exception as e:
        print(f"[VOICE] Unexpected error: {e}")
        return None


def parse_command(text: str) -> str | None:
    """Return '1' (object), '2' (color), '3' (OCR), or None if unrecognised."""
    if not text:
        return None
    t = text.lower()

    # Check color first to avoid "color detection" matching the generic "detection" branch.
    if any(w in t for w in ["color", "colour", "rang", "रंग", "कलर"]):
        return "2"
    if any(
        w in t
        for w in [
            "text",
            "ocr",
            "read",
            "extract",
            "word",
            "letter",
            "writing",
            "tekst",
            "टेक्स्ट",
            "ओसीआर",
            "पढ़",
            "पढ़",
            "शब्द",
            "अक्षर",
            "लिख",
        ]
    ):
        return "3"
    if any(
        w in t
        for w in [
            "object",
            "detect",
            "item",
            "thing",
            "indoor",
            "outdoor",
            "ऑब्जेक्ट",
            "वस्तु",
            "चीज",
            "सामान",
            "पहचान",
            "डिटेक्ट",
        ]
    ):
        return "1"

    return None
