import os
import pickle
import pandas as pd

model_files = {
    "LR": "models/LR.pkl",
    "RF": "models/RF.pkl",
    "SVM": "models/SVM.pkl",
    "KNN": "models/KNN.pkl",
    "NB": "models/NB.pkl",
    "DTC": "models/DTC.pkl"
}


def load_model(model_name):
    if model_name not in model_files:
        raise ValueError(f"Modèle inconnu : {model_name}")

    path = model_files[model_name]

    if not os.path.exists(path):
        raise FileNotFoundError(f"Fichier modèle introuvable : {path}")

    with open(path, "rb") as f:
        model = pickle.load(f)

    return model


def load_feature_names():
    path = "models/features.pkl"
    if not os.path.exists(path):
        raise FileNotFoundError("Le fichier models/features.pkl est introuvable. Relance l'entraînement.")
    with open(path, "rb") as f:
        return pickle.load(f)


def pred_proba(model_name, data):
    model = load_model(model_name)
    feature_names = load_feature_names()

    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame([data])

    # remettre les colonnes attendues dans le bon ordre
    data = data.reindex(columns=feature_names)

    pred = model.predict(data)[0]

    confidence = None
    if hasattr(model, "predict_proba"):
        probas = model.predict_proba(data)[0]
        confidence = max(probas)

    return pred, confidence


def get_feature_names():
    return load_feature_names()