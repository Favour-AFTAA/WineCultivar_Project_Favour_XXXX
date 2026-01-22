import streamlit as st
import joblib
import numpy as np

# Load the trained model
model = joblib.load("model/wine_cultivar_model.pkl")

st.title("Wine Cultivar Origin Prediction System")

st.write("Enter the chemical properties of the wine:")

# Replace these six features with the ones you chose
alcohol = st.number_input("Alcohol", 0.0, 20.0, 12.0)
malic_acid = st.number_input("Malic Acid", 0.0, 10.0, 2.0)
ash = st.number_input("Ash", 0.0, 5.0, 2.0)
alcalinity_of_ash = st.number_input("Alcalinity of Ash", 0.0, 30.0, 19.0)
magnesium = st.number_input("Magnesium", 0.0, 200.0, 100.0)
total_phenols = st.number_input("Total Phenols", 0.0, 10.0, 2.5)

# Prediction button
if st.button("Predict Cultivar"):
    sample = np.array([[alcohol, malic_acid, ash, alcalinity_of_ash, magnesium, total_phenols]])
    prediction = model.predict(sample)[0]
    st.success(f"Predicted Cultivar: {prediction}")
