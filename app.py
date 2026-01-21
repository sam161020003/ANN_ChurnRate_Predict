import streamlit as st
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
import pandas as pd
import pickle

# -----------------------------
# Load model and preprocessing objects
# -----------------------------
model = tf.keras.models.load_model('model.h5')

with open('label_encoder_gender.pkl', 'rb') as file:
    label_encoder_gender = pickle.load(file)

with open('onehot_encoder_geo.pkl', 'rb') as file:
    onehot_encoder_geo = pickle.load(file)

with open('scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)


# -----------------------------
# Streamlit App UI
# -----------------------------
st.set_page_config(page_title="Churn Predictor", page_icon="📉", layout="wide")

st.title("📉 Customer Churn Prediction Dashboard")
st.markdown("Use this tool to estimate the probability of a customer leaving the service.")


# ------------------------------------------
# USER INPUT LAYOUT — Two clean columns
# ------------------------------------------
col1, col2 = st.columns(2)

with col1:
    geography = st.selectbox("🌍 Geography", onehot_encoder_geo.categories_[0])
    gender = st.selectbox("👤 Gender", label_encoder_gender.classes_)
    age = st.slider("🎚 Age", 18, 92)
    credit_score = st.number_input("💳 Credit Score", min_value=0, step=1)
    tenure = st.slider("📅 Tenure (Years)", 0, 10)

with col2:
    balance = st.number_input("🏦 Balance", min_value=0.0)
    estimated_salary = st.number_input("💼 Estimated Salary", min_value=0.0)
    num_of_products = st.slider("🛒 Number of Products", 1, 4)
    has_cr_card = st.selectbox("💳 Has Credit Card?", [0, 1])
    is_active_member = st.selectbox("🔥 Active Member?", [0, 1])


# ------------------------------------------
# DATA PREPARATION
# ------------------------------------------
input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    'Gender': [label_encoder_gender.transform([gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member],
    'EstimatedSalary': [estimated_salary]
})

# One-hot encode Geography
geo_encoded = onehot_encoder_geo.transform([[geography]]).toarray()
geo_encoded_df = pd.DataFrame(geo_encoded, 
                              columns=onehot_encoder_geo.get_feature_names_out(['Geography']))

# Combine features
input_data = pd.concat([input_data.reset_index(drop=True), geo_encoded_df], axis=1)

# Scale
input_scaled = scaler.transform(input_data)


# ------------------------------------------
# PREDICTION
# ------------------------------------------
prediction = model.predict(input_scaled)
prob = float(prediction[0][0])


# ------------------------------------------
# RESULT DISPLAY — With visualization
# ------------------------------------------
st.subheader("📊 Prediction Result")

# Progress bar (visual probability meter)
st.progress(prob)

# Color-coded output
if prob > 0.5:
    st.error(f"⚠ The customer is **LIKELY to churn**.\n**Probability: {prob:.2f}**")
else:
    st.success(f"✅ The customer is **NOT likely to churn**.\n**Probability: {prob:.2f}**")

# Optional customer summary box
with st.expander("📦 Customer Feature Summary"):
    st.dataframe(input_data.T, use_container_width=True)
