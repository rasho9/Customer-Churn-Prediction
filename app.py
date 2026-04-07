import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# --- Page Config ---
st.set_page_config(page_title="Customer Churn Predictor", page_icon="📊", layout="centered")

# --- Load Model & Assets ---
@st.cache_resource # Cache taake bar bar load na ho
def load_assets():
    model_path = os.path.join("customer-churn-ml", "model", "model.pkl")
    scaler_path = os.path.join("customer-churn-ml", "model", "scaler.pkl")
    features_path = os.path.join("customer-churn-ml", "model", "features.pkl")
    
    model = pickle.load(open(model_path, "rb"))
    scaler = pickle.load(open(scaler_path, "rb"))
    features = pickle.load(open(features_path, "rb"))
    return model, scaler, features

# UI Styling
st.title("📊 Customer Churn Analysis")
st.markdown("Predict whether a customer will leave or stay based on their profile.")
st.divider()

try:
    model, scaler, features = load_assets()

    # --- User Input Section ---
    st.subheader("Customer Details")
    
    col1, col2 = st.columns(2)

    with col1:
        tenure = st.number_input("Tenure (Months)", min_value=0, max_value=100, value=12)
        monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, value=50.0)
        total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=600.0)
        gender = st.selectbox("Gender", ["Male", "Female"])

    with col2:
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])

    # --- Prediction Logic ---
    if st.button("Predict Churn Status", type="primary", use_container_width=True):
        
        # 1. Create a raw dataframe from inputs
        input_data = pd.DataFrame({
            'tenure': [tenure],
            'MonthlyCharges': [monthly_charges],
            'TotalCharges': [total_charges],
            'gender': [gender],
            'Contract': [contract],
            'InternetService': [internet_service],
            'TechSupport': [tech_support],
            'PaperlessBilling': [paperless]
        })

        # 2. Preprocessing (One-Hot Encoding)
        # Note: Aapko wahi columns chahiye jo training me use huye thay
        input_encoded = pd.get_dummies(input_data)
        
        # Add missing columns with 0
        full_input = pd.DataFrame(columns=features)
        for col in features:
            if col in input_encoded.columns:
                full_input[col] = input_encoded[col]
            else:
                full_input[col] = 0
        
        full_input = full_input.fillna(0)

        # 3. Scaling
        scaled_data = scaler.transform(full_input)

        # 4. Prediction
        prediction = model.predict(scaled_data)[0]
        probability = model.predict_proba(scaled_data)[0][1]

        # --- Display Results ---
        st.divider()
        if prediction == 1:
            st.error(f"### Result: Likely to Churn ⚠️")
            st.write(f"Confidence Level: **{probability*100:.2f}%**")
        else:
            st.success(f"### Result: Likely to Stay ✅")
            st.write(f"Confidence Level: **{(1-probability)*100:.2f}%**")

except FileNotFoundError:
    st.error("❌ Model files not found! Please run `train.py` first to generate .pkl files.")
except Exception as e:
    st.error(f"An error occurred: {e}")

# --- Footer ---
st.sidebar.info("This app uses a Random Forest model to predict customer behavior.")