import os
import uuid
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
import clip
from PIL import Image
from flask import Flask, flash, render_template, request, url_for
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
MODEL_PATH = BASE_DIR / "model.pkl"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
REAL_THRESHOLD = float(os.getenv("REAL_THRESHOLD", "0.45"))
MAX_UPLOAD_BYTES = 8 * 1024 * 1024

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Missing classifier checkpoint: {MODEL_PATH}. "
        "Place the trained (model, label_encoder) bundle here."
    )

device = "cuda" if torch.cuda.is_available() else "cpu"
model_clip, preprocess = clip.load("ViT-B/32", device=device)
adapter_model, label_encoder = joblib.load(MODEL_PATH)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
app.secret_key = os.getenv("FLASK_SECRET_KEY") or os.urandom(32)


def classify_image(img_path: Path) -> tuple[str, str]:
    image = cv2.imread(str(img_path))
    if image is None:
        return "Invalid image", "gray"

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    if len(faces) == 0:
        return "No face detected", "gray"

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image_rgb)
    image_input = preprocess(pil_image).unsqueeze(0).to(device)

    with torch.inference_mode():
        embedding = model_clip.encode_image(image_input).float().cpu().numpy().reshape(1, -1)

    class_indices = np.asarray(adapter_model.classes_, dtype=int)
    class_names = [
        str(value).strip().lower()
        for value in label_encoder.inverse_transform(class_indices)
    ]
    if "real" not in class_names or "fake" not in class_names:
        raise ValueError("Classifier must be trained with 'real' and 'fake' labels.")

    real_index = class_names.index("real")
    real_probability = float(adapter_model.predict_proba(embedding)[0][real_index])
    if real_probability >= REAL_THRESHOLD:
        return "Prediction: Real", "#06FA67"
    return "Prediction: AI Generated", "#FF0606"


@app.errorhandler(413)
def upload_too_large(_error):
    return "Image exceeds the 8 MB upload limit.", 413


@app.route("/", methods=["GET", "POST"])
def index():
    file_url = None
    result = None
    result_color = None
    delete_file = None

    if request.method == "POST":
        uploaded = request.files.get("file")
        original_name = secure_filename(uploaded.filename or "") if uploaded else ""
        suffix = Path(original_name).suffix.lower()

        if not original_name:
            flash("Please select an image to analyze.", "error")
        elif suffix not in ALLOWED_EXTENSIONS:
            flash("Upload a JPG, JPEG, PNG, or WebP image.", "error")
        else:
            filename = f"{uuid.uuid4().hex}{suffix}"
            image_path = UPLOAD_FOLDER / filename
            uploaded.save(image_path)

            file_url = url_for("static", filename=f"uploads/{filename}")
            try:
                result, result_color = classify_image(image_path)
            finally:
                # The page requests deletion after the preview has loaded.
                delete_file = url_for("delete_uploaded", filename=filename)

    logo_url = url_for("static", filename="logo.png")
    return render_template(
        "index.html",
        file_url=file_url,
        result=result,
        result_color=result_color,
        logo_url=logo_url,
        delete_file=delete_file,
    )


@app.route("/static/uploads/<filename>", methods=["DELETE"])
def delete_uploaded(filename: str):
    if Path(filename).name != filename:
        return "", 400
    path = UPLOAD_FOLDER / filename
    if path.is_file():
        path.unlink()
    return "", 204


if __name__ == "__main__":
    app.run(debug=os.getenv("FLASK_DEBUG") == "1")
