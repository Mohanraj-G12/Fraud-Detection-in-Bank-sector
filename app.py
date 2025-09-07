import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import hashlib
import json
import os
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt


# Utility Functions for Auth
USERS_FILE = "users.json"

def load_users():
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, "r") as f:
            return json.load(f)
    return {}

def save_users(users):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f)

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def login_page():
    st.title("🔐 Login - Credit Card Fraud Detection System")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        users = load_users()
        hashed = hash_password(password)
        if username in users and users[username] == hashed:
            st.session_state.logged_in = True
            st.session_state.username = username
            st.success("Login successful. Please reload.")
        else:
            st.error("Invalid credentials.")

    st.info("Don't have an account?")
    if st.button("Go to Register"):
        st.session_state.page = "register"

def register_page():
    st.title("📝 Register - Credit Card Fraud Detection System")
    username = st.text_input("Choose a Username")
    password = st.text_input("Choose a Password", type="password")
    confirm_password = st.text_input("Confirm Password", type="password")

    if st.button("Register"):
        if not username or not password:
            st.error("Username and password are required.")
        elif password != confirm_password:
            st.error("Passwords do not match.")
        else:
            users = load_users()
            if username in users:
                st.error("Username already exists.")
            else:
                users[username] = hash_password(password)
                save_users(users)
                st.success("Registration successful! You can now log in.")
                st.session_state.page = "login"

    if st.button("Back to Login"):
        st.session_state.page = "login"


# Model Prediction
@st.cache_resource
def load_model(model_dir='model_files'):
    try:
        model = tf.keras.models.load_model(os.path.join(model_dir, 'fraud_detection_model.h5'))
        scaler = joblib.load(os.path.join(model_dir, 'scaler.joblib'))
        return model, scaler
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None

def predict_fraud(features, model, scaler):
    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)
    return prediction[0][0]

def main_app():
    st.title(f"💳 Credit Card Fraud Detection System - Welcome {st.session_state.username}")
    model, scaler = load_model()
    if model is None or scaler is None:
        return

    uploaded_file = st.file_uploader("Upload CSV File (optional)", type=["csv"])
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        expected_columns = ['amt', 'lat', 'long', 'city_pop', 'unix_time', 'merch_lat', 'merch_long']
        if not all(col in df.columns for col in expected_columns):
            st.error(f"CSV must contain: {expected_columns}")
            return

        scaled = scaler.transform(df[expected_columns])
        predictions = model.predict(scaled).flatten()

        df['Fraud Probability'] = predictions
        df['Transaction Status'] = df['Fraud Probability'].apply(lambda x: "🚨 FRAUDULENT" if x > 0.3 else "✅ LEGITIMATE")
        df['Risk Level'] = df['Fraud Probability'].apply(lambda x: "High" if x > 0.7 else "Medium" if x > 0.3 else "Low")
        df['Fraud Probability'] = df['Fraud Probability'].apply(lambda x: f"{x:.2%}")

        st.subheader("📊 Results")
        st.dataframe(df)

    else:
        with st.form("manual_form"):
            col1, col2 = st.columns(2)
            with col1:
                amount = st.number_input("Amount", 0.0, 100000.0, 100.0)
                latitude = st.number_input("Latitude", -90.0, 90.0, 40.0)
                longitude = st.number_input("Longitude", -180.0, 180.0, -74.0)
                city_pop = st.number_input("City Population", 0, 1_000_000, 100000)
            with col2:
                unix_time = st.number_input("Unix Time", 0, value=1577836800)
                merch_lat = st.number_input("Merchant Lat", -90.0, 90.0, 40.0)
                merch_long = st.number_input("Merchant Long", -180.0, 180.0, -74.0)

            submitted = st.form_submit_button("Predict")

            if submitted:
                input_df = pd.DataFrame([{
                    'amt': amount, 'lat': latitude, 'long': longitude,
                    'city_pop': city_pop, 'unix_time': unix_time,
                    'merch_lat': merch_lat, 'merch_long': merch_long
                }])
                prob = predict_fraud(input_df, model, scaler)
                st.metric("Fraud Probability", f"{prob:.2%}")
                st.metric("Status", "🚨 FRAUDULENT" if prob > 0.3 else "✅ LEGITIMATE")
                st.metric("Risk Level", "High" if prob > 0.7 else "Medium" if prob > 0.3 else "Low")
                st.dataframe(input_df)

    st.markdown("---")
    st.header("📂 Evaluate Model (Optional)")
    test_file = st.file_uploader("Upload Test Dataset (with `is_fraud` column)", type=["csv"], key="eval")
    if test_file:
        df_test = pd.read_csv(test_file)
        X = df_test[['amt', 'lat', 'long', 'city_pop', 'unix_time', 'merch_lat', 'merch_long']]
        y_true = df_test['is_fraud']
        y_pred_prob = model.predict(scaler.transform(X)).flatten()
        y_pred = (y_pred_prob > 0.3).astype(int)

        report = classification_report(y_true, y_pred, output_dict=True)
        report_df = pd.DataFrame(report).transpose()
        st.subheader("📋 Classification Report")
        st.dataframe(report_df)

        cm = confusion_matrix(y_true, y_pred)
        st.subheader("📉 Confusion Matrix")
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=["Legit", "Fraud"], yticklabels=["Legit", "Fraud"])
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        st.pyplot(fig)


# App Controller
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
if 'page' not in st.session_state:
    st.session_state.page = "login"

if st.session_state.logged_in:
    main_app()
else:
    if st.session_state.page == "login":
        login_page()
    elif st.session_state.page == "register":
        register_page()
