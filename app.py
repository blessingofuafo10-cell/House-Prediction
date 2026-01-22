import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load trained pipeline
pipeline = joblib.load("model/house_price_model.pkl")

st.title("🏠 House Price Prediction — Random Forest")
st.write("Predict house prices using selected features from the dataset")

# User inputs
OverallQual = st.slider("Overall Quality (1-10)", 1, 10, 5)
GrLivArea = st.number_input("Above Ground Living Area (sq ft)", 100, 10000, 1500)
TotalBsmtSF = st.number_input("Total Basement Area (sq ft)", 0, 5000, 800)
GarageCars = st.slider("Garage Cars", 0, 5, 2)
FullBath = st.slider("Full Bathrooms", 0, 5, 2)
Neighborhood = st.selectbox("Neighborhood", ["CollgCr", "Veenker", "Crawfor", "NoRidge", "Mitchel", "Somerst", "Other"])

# Map unknown Neighborhoods to 'Other'
if Neighborhood not in ["CollgCr", "Veenker", "Crawfor", "NoRidge", "Mitchel", "Somerst"]:
    Neighborhood = 'Other'

# Create input DataFrame
input_df = pd.DataFrame({
    "OverallQual": [OverallQual],
    "GrLivArea": [GrLivArea],
    "TotalBsmtSF": [TotalBsmtSF],
    "GarageCars": [GarageCars],
    "FullBath": [FullBath],
    "Neighborhood": [Neighborhood]
})

if st.button("Predict Price"):
    prediction = pipeline.predict(input_df)[0]
    st.success(f"🏷️ Predicted House Price: ${prediction:,.2f}")
