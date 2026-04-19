import streamlit as st
import numpy as np
import joblib

st.set_page_config(page_title="Beam Deflection Predictor")

st.title("Beam Deflection Predictor")
st.write("Predict deflection using ML models (RF, XGBoost, ANN)")

# ------------------------------------------------------------
# Load models
# ------------------------------------------------------------
#rf = joblib.load("rf_model.pkl")
xgb_model = joblib.load("xgb_model.pkl")
ann = joblib.load("ann_model.pkl")
scaler = joblib.load("scaler.pkl")

# ------------------------------------------------------------
# Sidebar Inputs
# ------------------------------------------------------------
st.sidebar.header("Input Parameters")

E = st.sidebar.number_input("Young's Modulus", value=2.0e11)
nu = st.sidebar.number_input("Poisson Ratio", value=0.3)
width = st.sidebar.number_input("Width (m)", value=0.3)
depth = st.sidebar.number_input("Depth (m)", value=0.5)
load = st.sidebar.number_input("Load (N)", value=1000.0)

# ------------------------------------------------------------
# Prediction
# ------------------------------------------------------------
input_data = np.array([[E, nu, width, depth, load]])
input_scaled = scaler.transform(input_data)

if st.button("Predict Deflection"):

    #rf_pred = rf.predict(input_data)[0]
    xgb_pred = xgb_model.predict(input_scaled)[0]
    ann_pred = ann.predict(input_scaled)[0]

    st.subheader("Predictions")

    #st.write(f"Random Forest: {rf_pred:.6e}")
    st.write(f"XGBoost: {xgb_pred:.6e}")
    st.write(f"ANN: {ann_pred:.6e}")

    st.success("Prediction complete!")
