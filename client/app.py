import streamlit as st
import pandas as pd
import requests
import matplotlib.pyplot as plt
import seaborn as sns

API_URL = "http://127.0.0.1:5000"

st.set_page_config(page_title="Projet Classification Air", layout="wide")

menu = st.sidebar.selectbox(
    "Choisir une pages",
    ["Accueil", "Apprentissage automatique", "Prédiction"]
)


if menu == "Accueil":
    st.markdown("""
    <div style='text-align: center;'>
        <h1 style='color: blue;'    >Projet 2 - Classification  des  models  </h1>
        <p style='color:red;'>Analyse des  dataset </p>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader("Charger le fichier pollution.csv", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)

        st.subheader("Aperçu des données")
        st.dataframe(df)

        st.subheader("Informations générales")
        st.write(f"**Nombre de lignes :** {df.shape[0]}")
        st.write(f"**Nombre de colonnes :** {df.shape[1]}")
        st.write(f"**Valeurs manquantes :** {df.isnull().sum().sum()}")

        st.subheader("Statistiques descriptives")
        st.write(df.describe(include="all"))

        st.subheader("Valeurs manquantes par colonne")
        st.write(df.isnull().sum())

        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()

        st.subheader("Histogramme d'une variable")
        if len(numeric_cols) > 0:
            selected_col = st.selectbox(
                "Choisir une variable pour l'histogramme",
                numeric_cols,
                key="hist_col"
            )

            fig1, ax1 = plt.subplots()
            df[selected_col].dropna().hist(ax=ax1, bins=20)
            ax1.set_title(f"Histogramme de {selected_col}")
            ax1.set_xlabel(selected_col)
            ax1.set_ylabel("Fréquence")
            st.pyplot(fig1)
        else:
            st.warning("Aucune colonne numérique trouvée pour l'histogramme.")

        st.subheader("Corrélation entre les variables numériques")
        if len(numeric_cols) > 1:
            data_corr = df[numeric_cols].fillna(df[numeric_cols].mean(numeric_only=True))

            fig2, ax2 = plt.subplots(figsize=(10, 6))
            sns.heatmap(data_corr.corr(), annot=True, cmap="coolwarm", ax=ax2)
            st.pyplot(fig2)
        else:
            st.warning("Pas assez de colonnes numériques pour afficher la corrélation.")

        st.subheader("Analyse automatique")
        if len(numeric_cols) > 0:
            means = df[numeric_cols].mean(numeric_only=True)
            max_col = means.idxmax()
            min_col = means.idxmin()

            st.write(f"Variable avec la moyenne la plus élevée : **{max_col}**")
            st.write(f"Variable avec la moyenne la plus faible : **{min_col}**")

        target_col = df.columns[-1]
        st.write(f"Colonne cible détectée : **{target_col}**")

        st.subheader("Répartition de la variable cible")
        st.write(df[target_col].value_counts(dropna=False))

        fig4, ax4 = plt.subplots()
        df[target_col].value_counts(dropna=False).plot(kind="bar", ax=ax4)
        ax4.set_title("Répartition de la cible")
        ax4.set_xlabel(target_col)
        ax4.set_ylabel("Effectif")
        st.pyplot(fig4)


# =========================
# PAGE APPRENTISSAGE
# =========================
elif menu == "Apprentissage et comparaison":
    st.title("Apprentissage et comparaison des modèles")

    uploaded_file = st.file_uploader("Charger le fichier pollution.csv", type=["csv"])

    if "training_results" not in st.session_state:
        st.session_state.training_results = None

    if st.button("Lancer l'apprentissage"):
        files = {}

        if uploaded_file is not None:
            files["file"] = (
                uploaded_file.name,
                uploaded_file.getvalue(),
                "text/csv"
            )

        try:
            response = requests.post(
                f"{API_URL}/train",
                files=files if files else None,
                timeout=120
            )

            if response.status_code == 200:
                data = response.json()
                st.session_state.training_results = data
                st.success(data["message"])
            else:
                try:
                    st.error(response.json().get("error", "Erreur serveur"))
                except Exception:
                    st.error(f"Erreur HTTP {response.status_code}")

        except requests.exceptions.ConnectionError:
            st.error("Connexion impossible avec Flask. Vérifie que serveur.py est lancé.")
        except requests.exceptions.ChunkedEncodingError:
            st.error("Le serveur Flask a planté pendant l'entraînement.")
        except requests.exceptions.Timeout:
            st.error("Le serveur met trop de temps à répondre.")
        except Exception as e:
            st.error(f"Erreur : {str(e)}")

    if st.session_state.training_results is not None:
        data = st.session_state.training_results
        raw_results = data["results"]

        rows = []
        for item in raw_results:
            rows.append({
                "Modèle": item["Modèle"],
                "Accuracy": item["Accuracy"],
                "Précision": item["Précision"],
                "Rappel": item["Rappel"],
                "F1-score": item["F1-score"]
            })

        results_df = pd.DataFrame(rows)

        st.subheader("Tableau des performances")
        st.dataframe(results_df)

        st.subheader("Comparaison globale des performances")
        metrics_df = results_df.set_index("Modèle")

        fig5, ax5 = plt.subplots(figsize=(10, 6))
        metrics_df.plot(kind="bar", ax=ax5)
        ax5.set_title("Comparaison des algorithmes")
        ax5.set_xlabel("Modèles")
        ax5.set_ylabel("Score")
        plt.xticks(rotation=45)
        st.pyplot(fig5)

        st.subheader("Accuracy")
        fig6, ax6 = plt.subplots()
        ax6.bar(results_df["Modèle"], results_df["Accuracy"])
        ax6.set_title("Accuracy par modèle")
        ax6.set_xlabel("Modèles")
        ax6.set_ylabel("Accuracy")
        plt.xticks(rotation=45)
        st.pyplot(fig6)

        st.subheader("Précision")
        fig7, ax7 = plt.subplots()
        ax7.bar(results_df["Modèle"], results_df["Précision"])
        ax7.set_title("Précision par modèle")
        ax7.set_xlabel("Modèles")
        ax7.set_ylabel("Précision")
        plt.xticks(rotation=45)
        st.pyplot(fig7)

        st.subheader("Rappel")
        fig8, ax8 = plt.subplots()
        ax8.bar(results_df["Modèle"], results_df["Rappel"])
        ax8.set_title("Rappel par modèle")
        ax8.set_xlabel("Modèles")
        ax8.set_ylabel("Rappel")
        plt.xticks(rotation=45)
        st.pyplot(fig8)

        st.subheader("F1-score")
        fig9, ax9 = plt.subplots()
        ax9.bar(results_df["Modèle"], results_df["F1-score"])
        ax9.set_title("F1-score par modèle")
        ax9.set_xlabel("Modèles")
        ax9.set_ylabel("F1-score")
        plt.xticks(rotation=45)
        st.pyplot(fig9)

        st.subheader("Matrices de confusion")

        selected_model_cm = st.selectbox(
            "Choisir un modèle pour afficher sa matrice de confusion",
            [item["Modèle"] for item in raw_results],
            key="cm_model_select"
        )

        selected_item = None
        for item in raw_results:
            if item["Modèle"] == selected_model_cm:
                selected_item = item
                break

        if selected_item is not None:
            cm = pd.DataFrame(
                selected_item["Matrice de confusion"],
                index=selected_item["Classes"],
                columns=selected_item["Classes"]
            )

            fig10, ax10 = plt.subplots(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax10)
            ax10.set_title(f"Matrice de confusion - {selected_model_cm}")
            ax10.set_xlabel("Prédictions")
            ax10.set_ylabel("Valeurs réelles")
            st.pyplot(fig10)


# =========================
# PAGE PRÉDICTION
# =========================
elif menu == "Prédiction":
    st.title("Prédiction en temps réel")

    try:
        models_response = requests.get(f"{API_URL}/models", timeout=30)
        features_response = requests.get(f"{API_URL}/features", timeout=30)

        if models_response.status_code == 200:
            models_list = models_response.json().get("models", [])
        else:
            models_list = []

        if features_response.status_code == 200:
            feature_names = features_response.json().get("features", [])
        else:
            feature_names = []

    except Exception:
        models_list = []
        feature_names = []

    if not models_list:
        st.warning("Aucun modèle trouvé. Lance d'abord l'apprentissage.")
    elif not feature_names:
        st.warning("Impossible de récupérer les variables d'entrée.")
    else:
        selected_model = st.selectbox("Choisir un modèle", models_list)

        st.subheader("Entrer les valeurs des variables")

        input_data = {}

        col1, col2 = st.columns(2)
        for i, feature in enumerate(feature_names):
            with col1 if i % 2 == 0 else col2:
                input_data[feature] = st.number_input(feature, value=0.0)

        if st.button("Prédire"):
            payload = {
                "model": selected_model,
                "input": input_data
            }

            try:
                response = requests.post(
                    f"{API_URL}/predict",
                    json=payload,
                    timeout=30
                )

                if response.status_code == 200:
                    result = response.json()
                    st.success(f"Prédiction : {result['prediction']}")

                    if result["confidence"] is not None:
                        st.info(f"Confiance : {result['confidence'] * 100:.2f}%")
                else:
                    try:
                        st.error(response.json().get("error", "Erreur de prédiction"))
                    except Exception:
                        st.error(f"Erreur HTTP {response.status_code}")

            except Exception as e:
                st.error(f"Erreur : {str(e)}")