import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import streamlit as st

# Charger le dataset nettoyé
df = pd.read_csv("Expresso_churn_dataset.csv")

# Séparer les features et la cible
X = df.drop("CHURN", axis=1)  # Remplacer CHURN par le nom de la colonne cible
y = df["CHURN"]

# Séparer train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Entraîner le modèle
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Afficher métriques
pred = model.predict(X_test)
print(classification_report(y_test, pred))

# Streamlit UI
st.title("Prédiction Churn Expresso")
st.write("Saisir les informations du client pour prédire le churn")

# Créer un formulaire Streamlit pour chaque feature
with st.form("churn_form"):
    inputs = {}
    for col in X.columns:
        inputs[col] = st.text_input(col)
    submitted = st.form_submit_button("Prédire")
    if submitted:
        import numpy as np
        input_df = pd.DataFrame([inputs])
        input_df = input_df.astype(float)
        pred_value = model.predict(input_df)
        st.write("Prédiction churn :", pred_value[0])
