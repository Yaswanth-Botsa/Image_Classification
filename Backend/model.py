import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import io
from pathlib import Path

# Load model once at startup (resolve path relative to this file)
MODEL_FILENAME = "resnet50_retina_classifier.h5"
model_path = Path(__file__).resolve().parent / MODEL_FILENAME

if not model_path.exists():
    raise FileNotFoundError(
        f"Model file not found: {model_path}.\nPlace '{MODEL_FILENAME}' in the Backend folder or update MODEL_FILENAME in model.py"
    )

model = load_model(str(model_path))

# ← Change this to match your model's training input size
IMG_SIZE = (224, 224)

def predict_image(file_bytes: bytes) -> dict:
    # Open and preprocess image
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    img = img.resize(IMG_SIZE)
    arr = np.array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)  # shape: (1, H, W, 3)

    prediction = model.predict(arr)
    print("Raw prediction output:", prediction)  # helpful for debugging

    # ── Sigmoid output (binary classifier, 1 output neuron) ──
    if prediction.shape[-1] == 1:
        score = float(prediction[0][0])
        if score >= 0.5:
            label = "Retinal Image"
            confidence = score
        else:
            label = "Non-Retinal Image"
            confidence = 1 - score

    # ── Softmax output (2 output neurons) ──
    else:
        classes = ["Non-Retinal Image", "Retinal Image"]
        class_idx = int(np.argmax(prediction[0]))
        label = classes[class_idx]
        confidence = float(prediction[0][class_idx])

    return {
        "label": label,
        "confidence": round(confidence * 100, 2)
    }