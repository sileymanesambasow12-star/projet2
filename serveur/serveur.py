from flask import Flask, request, jsonify
import pandas as pd
import os
import traceback

from train import train_models
from models import pred_proba, model_files, get_feature_names

app = Flask(__name__)


@app.route("/")
def home():
    return jsonify({"message": "Serveur Flask actif"})


@app.route("/train", methods=["POST"])
def train_route():
    try:
        csv_file = "pollution.csv"

        if "file" in request.files:
            file = request.files["file"]
            if file and file.filename.strip() != "":
                csv_file = file.filename
                file.save(csv_file)

        results = train_models(csv_file)

        if isinstance(results, dict) and "error" in results:
            return jsonify(results), 400

        return jsonify({
            "message": "Entraînement terminé avec succès",
            "results": results
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/models", methods=["GET"])
def list_models():
    try:
        available_models = []
        for model_name, path in model_files.items():
            if os.path.exists(path):
                available_models.append(model_name)
        return jsonify({"models": available_models})

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/features", methods=["GET"])
def features_route():
    try:
        features = get_feature_names()
        return jsonify({"features": features})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/predict", methods=["POST"])
def predict_route():
    try:
        data = request.get_json()

        if data is None:
            return jsonify({"error": "Aucune donnée JSON reçue"}), 400

        model_name = data.get("model")
        features = data.get("input")

        if not model_name:
            return jsonify({"error": "Le champ 'model' est obligatoire"}), 400

        if not features:
            return jsonify({"error": "Le champ 'input' est obligatoire"}), 400

        df = pd.DataFrame([features])

        prediction, confidence = pred_proba(model_name, df)

        return jsonify({
            "model": model_name,
            "prediction": str(prediction),
            "confidence": None if confidence is None else round(float(confidence), 4)
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)