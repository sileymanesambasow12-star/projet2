import streamlit as st
import pandas as pd
import requests
import matplotlib.pyplot as plt

API_URL = "http://127.0.0.1:5000"

st.set_page_config(page_title="Projet Classification Air", layout="wide")

menu = st.sidebar.selectbox(
    "Choisir une page",
    ["Accueil", "Apprentissage et comparaison", "Prédiction"]
)


if menu == "Accueil":
    st.title("Projet 2 - Classification de la qualité de l'air")

    st.write("""
    Cette application permet de :
    - entraîner plusieurs modèles de classification,
    - comparer leurs performances,
    - prédire la qualité de l'air en temps réel.
    """)

    uploaded_file = st.file_uploader("Charger le fichier pollution.csv", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.subheader("Aperçu du dataset")
        st.dataframe(df.head())


elif menu == "Apprentissage et comparaison":
    st.title("Apprentissage et comparaison")

    uploaded_file = st.file_uploader("Charger pollution.csv", type=["csv"])

    if st.button("Lancer l'apprentissage"):
        files = {}

        if uploaded_file is not None:
            files["file"] = (uploaded_file.name, uploaded_file.getvalue(), "text/csv")

        response = requests.post(f"{API_URL}/train", files=files if files else None)

        if response.status_code == 200:
            data = response.json()
            st.success(data["message"])

            results = pd.DataFrame(data["results"])
            st.subheader("Tableau des performances")
            st.dataframe(results)

            st.subheader("Graphique Accuracy")
            fig, ax = plt.subplots()
            ax.bar(results["Modèle"], results["Accuracy"])
            plt.xticks(rotation=45)
            st.pyplot(fig)

        else:
            st.error(response.json().get("error", "Erreur inconnue"))



elif menu == "Prédiction":
    st.title("Prédiction en temps réel")

    models_response = requests.get(f"{API_URL}/models")

    if models_response.status_code == 200:
        models_list = models_response.json().get("models", [])
    else:
        models_list = []

    if not models_list:
        st.warning("Aucun modèle trouvé. Lance d'abord l'apprentissage.")
    else:
        selected_model = st.selectbox("Choisir un modèle", models_list)

        st.subheader("Entrer les valeurs des capteurs")

        pm25 = st.number_input("PM2.5", value=0.0)
        no2 = st.number_input("NO2", value=0.0)
        co = st.number_input("CO", value=0.0)

        if st.button("Prédire"):
            payload = {
                "model": selected_model,
                "input": {
                    "PM2.5": pm25,
                    "NO2": no2,
                    "CO": co
                }
            }

            response = requests.post(f"{API_URL}/predict", json=payload)

            if response.status_code == 200:
                result = response.json()
                st.success(f"Prédiction : {result['prediction']}")

                if result["confidence"] is not None:
                    st.info(f"Confiance : {result['confidence'] * 100:.2f}%")
            else:
                st.error(response.json().get("error", "Erreur de prédiction"))