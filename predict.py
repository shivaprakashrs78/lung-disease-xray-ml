import json
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array

IMG_SIZE = (224, 224)
MODEL_PATH = "vgg19_lung_disease_finetuned.keras"
CLASS_INDICES_PATH = "class_indices.json"

# Load model
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

# Load class indices (folder name -> index)
with open(CLASS_INDICES_PATH, "r") as f:
    class_indices = json.load(f)

# Reverse to get: index -> folder name
idx_to_class = {v: k for k, v in class_indices.items()}

# Pretty display names
pretty_names = {
    "COVID19": "COVID-19",
    "NORMAL": "Normal",
    "PNEUMONIA": "Pneumonia",
    "TUBERCULOSIS": "Tuberculosis",
}


def classify_image(image_path):
    """Load image, preprocess, and predict its class."""
    # Load and resize image
    img = load_img(image_path, target_size=IMG_SIZE)
    img_array = img_to_array(img) / 255.0  # rescale
    img_array = np.expand_dims(img_array, axis=0)  # shape: (1, 224, 224, 3)

    # Predict
    preds = model.predict(img_array)
    predicted_index = int(np.argmax(preds[0]))
    confidence = float(np.max(preds[0]))

    class_key = idx_to_class[predicted_index]          # e.g. "COVID19"
    pretty_label = pretty_names.get(class_key, class_key)

    print(f"\nPredicted class: {pretty_label} ({class_key})")
    print(f"Confidence: {confidence:.2%}")
    print("\nClass probabilities:")

    for idx, prob in enumerate(preds[0]):
        ck = idx_to_class[idx]
        name = pretty_names.get(ck, ck)
        print(f"  {name:12s} ({ck}): {prob:.2%}")

    return pretty_label, confidence


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py path/to/image.png")
        sys.exit(1)

    image_path = sys.argv[1]
    classify_image(image_path)
