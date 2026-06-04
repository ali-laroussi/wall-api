from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np

app = Flask(__name__)

model = load_model("mobilenet_wall_classifier.keras")

def preprocess_image(image):

    image = image.resize((224, 224))

    image = np.array(image)

    image = image.astype(np.float32) / 255.0

    image = np.expand_dims(image, axis=0)

    return image

@app.route("/")
def home():

    return {
        "status": "running"
    }

@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:

        return jsonify({
            "success": False,
            "message": "Image manquante"
        })

    file = request.files["image"]

    image = Image.open(file).convert("RGB")

    image = preprocess_image(image)

    prediction = model.predict(image)

    score = float(prediction[0][0])

    if score > 0.5:

        label = "dirty_wall"

        confidence = score

    else:

        label = "clean_wall"

        confidence = 1 - score

    return jsonify({

        "success": True,

        "prediction": label,

        "confidence": round(confidence * 100, 2)

    })

if __name__ == "__main__":

    app.run(host="0.0.0.0", port=5000)