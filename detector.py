import os
import cv2
import numpy as np
from speech import speak

# ---------------------------------------------------------------------------
# YOLOv8n object detection running on INT8 TFLite via the lightweight
# tflite-runtime interpreter (no PyTorch / no ultralytics on the device).
#
# ONE-TIME EXPORT (run on your dev machine, NOT the Pi — needs ultralytics):
#   yolo export model=yolov8n.pt format=tflite int8=True imgsz=640
# That produces 'yolov8n_full_integer_quant.tflite'. Copy it to the Pi as:
#   models/yolov8n_int8.tflite
#
# Because we now run the raw model, the preprocessing (letterbox resize) and
# postprocessing (decode boxes + non-max suppression) that ultralytics used to
# do internally are reimplemented below with numpy + OpenCV.
# ---------------------------------------------------------------------------

# tflite-runtime on the Pi; fall back to full TensorFlow on a dev machine that
# doesn't have tflite-runtime (e.g. Windows).
try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:  # pragma: no cover - dev fallback
    from tensorflow.lite import Interpreter

_MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MODEL_PATH = os.path.join(_MODELS_DIR, "yolov8n_int8.tflite")

INPUT_SIZE = 640          # must match the imgsz used at export time
CONF_THRESHOLD = 0.4
IOU_THRESHOLD = 0.45

# Standard COCO-80 class names, in the order YOLOv8 outputs them. Replaces the
# ultralytics model.names lookup, which is no longer available at runtime.
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]

INDOOR_OBJECTS = {
    # Furniture & rooms
    "chair", "couch", "bed", "dining table", "toilet", "potted plant",
    # Electronics
    "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator",
    # Kitchen & food
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
    "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake",
    # Personal items
    "tie", "handbag", "suitcase",
    # Decor & misc
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
    # Pets (commonly kept indoors)
    "cat", "dog",
}

OUTDOOR_OBJECTS = {
    # Vehicles
    "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    # Street infrastructure
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    # Animals (wild / farm)
    "bird", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
    # Sports & recreation
    "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    # Accessories used outdoors
    "backpack", "umbrella",
}

_interpreter = None
_input_details = None
_output_details = None


def load_model():
    global _interpreter, _input_details, _output_details
    if _interpreter is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"TFLite model not found at {MODEL_PATH}\n\n"
                "Export it once on a dev machine with:\n"
                "  yolo export model=yolov8n.pt format=tflite int8=True imgsz=640\n"
                "then copy the resulting .tflite to models/yolov8n_int8.tflite"
            )
        print("Loading YOLOv8n INT8 TFLite model...")
        _interpreter = Interpreter(model_path=MODEL_PATH)
        _interpreter.allocate_tensors()
        _input_details = _interpreter.get_input_details()
        _output_details = _interpreter.get_output_details()
        print("Model loaded.")
    return _interpreter


def classify_environment(label):
    label_lower = label.lower()
    if label_lower in INDOOR_OBJECTS:
        return "Indoor"
    elif label_lower in OUTDOOR_OBJECTS:
        return "Outdoor"
    return "Unknown"


def _letterbox(image, new_size=INPUT_SIZE, color=(114, 114, 114)):
    """Resize keeping aspect ratio and pad to a square (YOLO-style)."""
    h, w = image.shape[:2]
    scale = min(new_size / h, new_size / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top = (new_size - nh) // 2
    bottom = new_size - nh - top
    left = (new_size - nw) // 2
    right = new_size - nw - left
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right,
                                cv2.BORDER_CONSTANT, value=color)
    return padded, scale, left, top


def _run_inference(image):
    """Preprocess -> invoke interpreter -> return raw output as float32."""
    inp = _input_details[0]
    out = _output_details[0]

    padded, scale, pad_x, pad_y = _letterbox(image, INPUT_SIZE)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    norm = rgb.astype(np.float32) / 255.0  # normalize to [0, 1]

    if inp["dtype"] == np.float32:
        tensor = norm[None]  # NHWC
    else:
        # Quantize the float input into the model's int8/uint8 domain.
        in_scale, in_zp = inp["quantization"]
        tensor = (norm / in_scale + in_zp).astype(inp["dtype"])[None]

    _interpreter.set_tensor(inp["index"], tensor)
    _interpreter.invoke()
    raw = _interpreter.get_tensor(out["index"])

    if out["dtype"] != np.float32:
        # Dequantize the int8/uint8 output back to real values.
        o_scale, o_zp = out["quantization"]
        raw = (raw.astype(np.float32) - o_zp) * o_scale

    return raw, scale, pad_x, pad_y


def _postprocess(raw, scale, pad_x, pad_y):
    """Decode YOLOv8 raw output -> list of (label, conf, x1, y1, x2, y2)."""
    # raw is [1, 84, 8400] (4 box coords + 80 class scores, per anchor).
    preds = np.squeeze(raw, axis=0)
    if preds.shape[0] < preds.shape[1]:  # [84, 8400] -> [8400, 84]
        preds = preds.T

    boxes_xywh = preds[:, :4]
    class_scores = preds[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    confidences = np.max(class_scores, axis=1)

    keep = confidences >= CONF_THRESHOLD
    boxes_xywh = boxes_xywh[keep]
    class_ids = class_ids[keep]
    confidences = confidences[keep]

    if len(boxes_xywh) == 0:
        return []

    # YOLOv8 TFLite coords are normalized to [0, 1] w.r.t. the input square.
    # Guard in case a build emits pixel coords instead.
    if boxes_xywh.max() <= 1.5:
        boxes_xywh = boxes_xywh * INPUT_SIZE

    # center xywh -> corner xyxy (still in the padded 640x640 frame)
    cx, cy, bw, bh = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
    x1 = cx - bw / 2
    y1 = cy - bh / 2

    # Undo letterbox padding + scale back to the original image.
    x1o = (x1 - pad_x) / scale
    y1o = (y1 - pad_y) / scale
    wo = bw / scale
    ho = bh / scale

    # cv2 NMS wants [x, y, w, h] integer boxes.
    nms_boxes = np.stack([x1o, y1o, wo, ho], axis=1).astype(int).tolist()
    idxs = cv2.dnn.NMSBoxes(nms_boxes, confidences.tolist(),
                            CONF_THRESHOLD, IOU_THRESHOLD)
    if len(idxs) == 0:
        return []
    idxs = np.array(idxs).flatten()

    detections = []
    for i in idxs:
        cls_id = int(class_ids[i])
        label = COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else str(cls_id)
        bx, by, bw_, bh_ = nms_boxes[i]
        detections.append((label, float(confidences[i]), bx, by, bx + bw_, by + bh_))
    return detections


def detect_objects(image: np.ndarray) -> np.ndarray:
    load_model()
    raw, scale, pad_x, pad_y = _run_inference(image)
    decoded = _postprocess(raw, scale, pad_x, pad_y)

    annotated = image.copy()
    detections = []

    for label, conf, x1, y1, x2, y2 in decoded:
        env = classify_environment(label)
        detections.append((label, conf, env))

        color = (0, 200, 0) if env == "Indoor" else (200, 100, 0) if env == "Outdoor" else (150, 150, 150)
        cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)

        text = f"{label} ({env}) {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(annotated, (int(x1), int(y1) - th - 8), (int(x1) + tw + 4, int(y1)), color, -1)
        cv2.putText(annotated, text, (int(x1) + 2, int(y1) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    if not detections:
        cv2.putText(annotated, "No objects detected", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        print("No objects detected.")
        speak("No objects detected.")
    else:
        summary = f"Detected: {len(detections)} object(s)"
        cv2.putText(annotated, summary, (10, annotated.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        print(f"\n--- Object Detection Results ({len(detections)} object(s)) ---")
        parts = []
        for label, conf, env in detections:
            line = f"  {label} — {env} object, confidence {conf:.0%}"
            print(line)
            parts.append(f"{label}, {env}")
        print("---\n")

        speech_text = f"Detected {len(detections)} object{'s' if len(detections) > 1 else ''}. " + ". ".join(parts)
        speak(speech_text)

    return annotated
