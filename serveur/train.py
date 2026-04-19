import os
import pickle
import warnings
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

warnings.filterwarnings("ignore")


def train_models(csv_file="pollution.csv"):
    try:
        if not os.path.exists(csv_file):
            return {"error": f"Fichier introuvable : {csv_file}"}

        if not os.path.exists("models"):
            os.makedirs("models")

        data = pd.read_csv(csv_file)

        if data.empty:
            return {"error": "Le fichier CSV est vide."}

        if data.shape[1] < 2:
            return {"error": "Le dataset doit contenir au moins une colonne d'entrée et une colonne cible."}

        X = data.iloc[:, :-1]
        y = data.iloc[:, -1]

        if y.isnull().sum() > 0:
            return {"error": "La colonne cible contient des valeurs manquantes."}

        non_numeric_cols = X.select_dtypes(exclude=["number"]).columns.tolist()
        if non_numeric_cols:
            return {"error": f"Ces colonnes d'entrée ne sont pas numériques : {non_numeric_cols}"}

        # Sauvegarde des noms de colonnes
        feature_names = list(X.columns)
        with open("models/features.pkl", "wb") as f:
            pickle.dump(feature_names, f)

        x_train, x_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )

        classes = sorted(y.dropna().unique().tolist())

        models = {
            "LR": Pipeline([
                ("imputer", SimpleImputer(strategy="mean")),
                ("clf", LogisticRegression(max_iter=1000))
            ]),

            "RF": Pipeline([
                ("imputer", SimpleImputer(strategy="mean")),
                ("clf", RandomForestClassifier(random_state=42))
            ]),

            "SVM": Pipeline([
                ("imputer", SimpleImputer(strategy="mean")),
                ("clf", SVC(probability=True))
            ]),

            "KNN": Pipeline([
                ("imputer", SimpleImputer(strategy="mean")),
                ("clf", KNeighborsClassifier(n_neighbors=5))
            ]),

            "NB": Pipeline([
                ("imputer", SimpleImputer(strategy="mean")),
                ("clf", GaussianNB())
            ]),

            "DTC": Pipeline([
                ("imputer", SimpleImputer(strategy="mean")),
                ("clf", DecisionTreeClassifier(random_state=42))
            ])
        }

        results = []

        for name, model in models.items():
            model.fit(x_train, y_train)
            y_pred = model.predict(x_test)

            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
            recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
            f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

            cm = confusion_matrix(y_test, y_pred, labels=classes)

            with open(os.path.join("models", f"{name}.pkl"), "wb") as f:
                pickle.dump(model, f)

            results.append({
                "Modèle": name,
                "Accuracy": round(accuracy, 4),
                "Précision": round(precision, 4),
                "Rappel": round(recall, 4),
                "F1-score": round(f1, 4),
                "Classes": classes,
                "Matrice de confusion": cm.tolist()
            })

        return results

    except Exception as e:
        return {"error": str(e)}


if __name__ == "__main__":
    resultats = train_models("pollution.csv")
    print(resultats)