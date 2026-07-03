import os
import threading
import queue
import urllib.request

import pyaudio
from piper import PiperVoice

# ---------------------------------------------------------------------------
# Cross-platform, offline TTS backed by Piper (neural, ONNX runtime — no
# PyTorch, ARM-friendly). Replaces the Windows-only SAPI/win32com backend so
# this runs on the Raspberry Pi (and still on Windows for dev).
#
# The threading contract is unchanged: a single persistent worker thread owns
# the Piper voice + audio stream, all speak() calls push onto a queue.Queue and
# are processed sequentially, and is_speaking() lets the voice flow wait before
# resetting state. Only the synthesis backend changed (Piper -> pyaudio) — no
# more pythoncom.CoInitialize()/COM.
#
# Voice model: auto-downloaded on first run into ./models/piper from
# https://huggingface.co/rhasspy/piper-voices (both the .onnx and its
# .onnx.json). PiperVoice.load() auto-finds the .json config when it sits next
# to the .onnx with the same name. Swap in any other Piper voice by changing
# _VOICE_NAME and _HF_VOICE_BASE.
# ---------------------------------------------------------------------------

_MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "piper")
_VOICE_NAME = "en_US-lessac-medium"
_HF_VOICE_BASE = (
    "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
    "en/en_US/lessac/medium/"
)
VOICE_MODEL = os.path.join(_MODELS_DIR, _VOICE_NAME + ".onnx")

_tts_queue = queue.Queue()
_count_lock = threading.Lock()
_active_count = 0


def _ensure_voice():
    """Download the Piper voice files on first run; cached locally after."""
    os.makedirs(_MODELS_DIR, exist_ok=True)
    for suffix in (".onnx", ".onnx.json"):
        local_path = os.path.join(_MODELS_DIR, _VOICE_NAME + suffix)
        if not os.path.exists(local_path):
            print(f"Downloading Piper voice file: {_VOICE_NAME + suffix} ...")
            urllib.request.urlretrieve(_HF_VOICE_BASE + _VOICE_NAME + suffix, local_path)


def _load_voice():
    _ensure_voice()
    print("Loading Piper voice model...")
    voice = PiperVoice.load(VOICE_MODEL)
    print("Piper ready.")
    return voice


def _tts_worker():
    """Single persistent thread that owns the Piper voice and audio stream."""
    global _active_count
    voice = None
    pa = None
    stream = None
    stream_rate = None

    while True:
        text, done_event = _tts_queue.get()
        try:
            if voice is None:
                voice = _load_voice()
                pa = pyaudio.PyAudio()

            for chunk in voice.synthesize(text):
                # (Re)open the output stream if the voice's rate/format changes.
                if stream is None or stream_rate != chunk.sample_rate:
                    if stream is not None:
                        stream.stop_stream()
                        stream.close()
                    stream = pa.open(
                        format=pa.get_format_from_width(chunk.sample_width),
                        channels=chunk.sample_channels,
                        rate=chunk.sample_rate,
                        output=True,
                    )
                    stream_rate = chunk.sample_rate
                stream.write(chunk.audio_int16_bytes)
        except Exception as e:
            print(f"[TTS ERROR] {e}")
        finally:
            with _count_lock:
                _active_count -= 1
            if done_event:
                done_event.set()
            _tts_queue.task_done()


_worker = threading.Thread(target=_tts_worker, daemon=True)
_worker.start()


def speak(text: str, blocking: bool = False):
    global _active_count
    print(f"\n[SPEECH] {text}\n")
    with _count_lock:
        _active_count += 1
    done_event = threading.Event() if blocking else None
    _tts_queue.put((text, done_event))
    if blocking and done_event:
        done_event.wait()


def speak_sync(text: str):
    speak(text, blocking=True)


def is_speaking() -> bool:
    with _count_lock:
        return _active_count > 0
