from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import json
import os

app = Flask(__name__)

IMG_SIZE = (224, 224)
MODEL_PATH = "vgg19_lung_disease_finetuned.keras"
CLASS_INDICES_PATH = "class_indices.json"

# -------------------------
# Load model and class map
# -------------------------
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

with open(CLASS_INDICES_PATH, "r") as f:
    class_indices = json.load(f)

# Example: {'COVID19': 0, 'NORMAL': 1, 'PNEUMONIA': 2, 'TUBERCULOSIS': 3}
idx_to_class = {v: k for k, v in class_indices.items()}

pretty_names = {
    "COVID19": "COVID-19",
    "NORMAL": "Normal",
    "PNEUMONIA": "Pneumonia",
    "TUBERCULOSIS": "Tuberculosis",
}

# -------------------------
# Bilingual precautions
# -------------------------
# NOTE: These are general precautions only (no prescriptions/medicines).
health_info = {
    "Normal": {
        "en_title": "General precautions for healthy lungs",
        "en_text": (
            "• Drink enough warm water through the day.\n"
            "• Avoid smoking and second-hand smoke.\n"
            "• Avoid very dusty / polluted places as much as possible.\n"
            "• Do light breathing exercises if comfortable.\n"
            "• If you feel cough, fever, or chest pain later, visit a doctor."
        ),
        "kn_title": "ಆರೋಗ್ಯಕರ ಶ್ವಾಸಕೋಶಗಳಿಗಾಗಿ ಸಾಮಾನ್ಯ ಮುನ್ನೆಚ್ಚರಿಕೆಗಳು",
        "kn_text": (
            "• ದಿನದಿಡೀ ಬೇಕಾದಷ್ಟು ಬೆಚ್ಚಗಿನ ನೀರನ್ನು ಕುಡಿಯಿರಿ.\n"
            "• ಧೂಮಪಾನ ಮತ್ತು ಪರೋಕ್ಷ ಧೂಮಪಾನವನ್ನು ತಪ್ಪಿಸಿ.\n"
            "• ಸಾಧ್ಯವಾದಷ್ಟು ಧೂಳು / ಮಾಲಿನ್ಯ ಜಾಸ್ತಿ ಇರುವ ಸ್ಥಳಗಳನ್ನು ತಪ್ಪಿಸಿ.\n"
            "• ಸಾಧ್ಯವಾದರೆ ಲಘು ಉಸಿರಾಟ ವ್ಯಾಯಾಮಗಳನ್ನು ಮಾಡಿ.\n"
            "• ನಂತರ ಕೆಮ್ಮು, ಜ್ವರ ಅಥವಾ ಎದೆನೋವು ಇದ್ದರೆ ವೈದ್ಯರನ್ನು ಭೇಟಿಮಾಡಿ."
        ),
    },
    "COVID-19": {
        "en_title": "Precautions if respiratory infection is suspected",
        "en_text": (
            "• Wear a mask in crowded or closed places.\n"
            "• Drink warm water or warm fluids (like soup, herbal tea).\n"
            "• Cover your mouth and nose while coughing or sneezing.\n"
            "• Wash your hands regularly with soap or sanitizer.\n"
            "• Avoid close contact with elderly or people with weak immunity.\n"
            "• If you feel breathing difficulty, high fever, or chest pain, go to a doctor or hospital."
        ),
        "kn_title": "ಉಸಿರಾಟದ ಸೋಂಕು ಶಂಕೆಯಿದ್ದರೆ ಕೈಗೊಳ್ಳಬೇಕಾದ ಮುನ್ನೆಚ್ಚರಿಕೆಗಳು",
        "kn_text": (
            "• ಜನಸಮೂಹ ಇರುವ ಅಥವಾ ಮುಚ್ಚಿದ ಜಾಗಗಳಲ್ಲಿ ಮಾಸ್ಕ್ ಧರಿಸಿ.\n"
            "• ಬೆಚ್ಚಗಿನ ನೀರು ಅಥವಾ ಸೂಪ್, ಹರ್ಬಲ್ ಟೀ ಹೀಗಾದ ಬೆಚ್ಚಗಿನ ದ್ರವಗಳನ್ನು ಕುಡಿಯಿರಿ.\n"
            "• ಕೆಮ್ಮುವಾಗ ಅಥವಾ ಶೀತ ತುದಿಯುವಾಗ ಬಾಯಿ ಮತ್ತು ಮೂಗನ್ನು ಮುಚ್ಚಿಕೊಳ್ಳಿ.\n"
            "• ಕೈಗಳನ್ನು ಸಾಬೂನು ಅಥವಾ ಸ್ಯಾನಿಟೈಸರ್ ಬಳಸಿ ನಿಯಮಿತವಾಗಿ ತೊಳೆಯಿರಿ.\n"
            "• ವಯೋವೃದ್ಧರು ಮತ್ತು ದುರ್ಬಲ ರೋಗನಿರೋಧಕ ಶಕ್ತಿ ಇರುವವರ ಜೊತೆ ಹತ್ತಿರದ ಸಂಪರ್ಕ ತಪ್ಪಿಸಿ.\n"
            "• ಉಸಿರಾಟದ ತೊಂದರೆ, ಹೆಚ್ಚು ಜ್ವರ ಅಥವಾ ಎದೆನೋವು ಇದ್ದರೆ ತಕ್ಷಣ ವೈದ್ಯರನ್ನು ಅಥವಾ ಆಸ್ಪತ್ರೆಗೆ ಹೋಗಿ."
        ),
    },
    "Pneumonia": {
        "en_title": "Precautions for lung infection–like symptoms",
        "en_text": (
            "• Take plenty of rest and avoid heavy physical work.\n"
            "• Drink warm water and stay well hydrated.\n"
            "• Avoid cold air directly on your face and chest.\n"
            "• Stay away from smoke, dust, and strong fumes.\n"
            "• Do not ignore high fever, fast breathing, or chest pain – visit a doctor."
        ),
        "kn_title": "ಶ್ವಾಸಕೋಶದ ಸೋಂಕಿನಂತಹ ಲಕ್ಷಣಗಳಿದ್ದರೆ ಮುನ್ನೆಚ್ಚರಿಕೆಗಳು",
        "kn_text": (
            "• ಉತ್ತಮ ವಿಶ್ರಾಂತಿ ಪಡೆಯಿರಿ, ಭಾರಿ ಶಾರೀರಿಕ ಕೆಲಸಗಳನ್ನು ತಪ್ಪಿಸಿ.\n"
            "• ಬೆಚ್ಚಗಿನ ನೀರನ್ನು ಕುಡಿಯುವುದರಿಂದ ದೇಹದಲ್ಲಿ ನೀರಿನ ಪ್ರಮಾಣವನ್ನು ಕಾಪಾಡಿ.\n"
            "• ಮುಖ ಮತ್ತು ಎದೆಗೆ ನೇರವಾಗಿ ತಂಪು ಗಾಳಿ ಬಾರದಂತೆ ನೋಡಿ.\n"
            "• ಧೂಮ, ಧೂಳು ಮತ್ತು ತೀವ್ರ ವಾಸನೆ ಇರುವ ರಾಸಾಯನಿಕಗಳಿಂದ ದೂರವಿರಿ.\n"
            "• ಹೆಚ್ಚು ಜ್ವರ, ವೇಗವಾದ ಉಸಿರಾಟ ಅಥವಾ ಎದೆನೋವುಗಳನ್ನು ನಿರ್ಲಕ್ಷಿಸದೇ ವೈದ್ಯರನ್ನು ಭೇಟಿಮಾಡಿ."
        ),
    },
    "Tuberculosis": {
        "en_title": "Precautions if TB-like problem is suspected",
        "en_text": (
            "• Cover your mouth while coughing, especially in public places.\n"
            "• Keep windows open for fresh air and ventilation.\n"
            "• Do not share personal items like handkerchiefs if you cough a lot.\n"
            "• Eat a nutritious diet and drink enough water.\n"
            "• If you have long-term cough, weight loss, or night sweats, meet a doctor or TB clinic."
        ),
        "kn_title": "ಕ್ಷಯರೋಗ (ಟಿಬಿ) ಶಂಕೆಯಿದ್ದರೆ ಮುನ್ನೆಚ್ಚರಿಕೆಗಳು",
        "kn_text": (
            "• ವಿಶೇಷವಾಗಿ ಸಾರ್ವಜನಿಕ ಸ್ಥಳಗಳಲ್ಲಿ ಕೆಮ್ಮುವಾಗ ಬಾಯಿಯನ್ನು ಮುಚ್ಚಿಕೊಳ್ಳಿ.\n"
            "• ತಾಜಾ ಗಾಳಿ ಬರಲು ಮನೆಯ ಕಿಟಕಿಗಳನ್ನು ತೆರೆದಿಡಿ.\n"
            "• ಬಹಳ ಕೆಮ್ಮುತ್ತಿದ್ದರೆ ರುಮಾಲು ಹಾಗು ವೈಯಕ್ತಿಕ ವಸ್ತುಗಳನ್ನು ಇತರರೊಂದಿಗೆ ಹಂಚಿಕೊಳ್ಳಬೇಡಿ.\n"
            "• ಪೌಷ್ಟಿಕ ಆಹಾರ ಸೇವಿಸಿ ಮತ್ತು ಸಾಕಷ್ಟು ನೀರು ಕುಡಿಯಿರಿ.\n"
            "• ದೀರ್ಘಕಾಲದ ಕೆಮ್ಮು, ತೂಕ ಇಳಿಕೆ, ರಾತ್ರಿ ಬೆವರು ಇತ್ಯಾದಿ ಇದ್ದರೆ ವೈದ್ಯರನ್ನು ಅಥವಾ ಟಿಬಿ ಕೇಂದ್ರವನ್ನು ಸಂಪರ್ಕಿಸಿ."
        ),
    },
}


# -------------------------
# Prediction helper
# -------------------------
def predict_image(image_path: str):
    """Load image from disk, preprocess, and return (label, confidence)."""
    img = load_img(image_path, target_size=IMG_SIZE)
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # shape (1, 224, 224, 3)

    preds = model.predict(img_array)
    class_index = int(np.argmax(preds[0]))
    confidence = float(np.max(preds[0]))

    class_key = idx_to_class[class_index]      # e.g. "COVID19"
    pretty_label = pretty_names.get(class_key, class_key)  # e.g. "COVID-19"

    return pretty_label, confidence


# -------------------------
# Routes
# -------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    info_title_en = info_text_en = None
    info_title_kn = info_text_kn = None

    if request.method == "POST":
        if "image" not in request.files:
            return "No file uploaded!"

        file = request.files["image"]
        if file.filename == "":
            return "No file selected!"

        # Save uploaded image temporarily
        filepath = "uploaded_image.jpg"
        file.save(filepath)

        # Run prediction
        prediction, confidence = predict_image(filepath)

        # Pick precautions for that prediction (both languages)
        info = health_info.get(prediction)
        if info:
            info_title_en = info["en_title"]
            info_text_en = info["en_text"]
            info_title_kn = info["kn_title"]
            info_text_kn = info["kn_text"]

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        info_title_en=info_title_en,
        info_text_en=info_text_en,
        info_title_kn=info_title_kn,
        info_text_kn=info_text_kn,
    )


if __name__ == "__main__":
    app.run(debug=True)
