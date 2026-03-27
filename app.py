import streamlit as st
import joblib
import numpy as np


try:
    model = joblib.load("models/best_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
except:
    st.error("Run main.py first!")
    st.stop()

st.title(" Loan Approval Prediction System")


age = st.slider("Age", 18, 65, 30)
income = st.number_input("Income", 10000, 200000, 50000)
loan_amount = st.number_input("Loan Amount", 5000, 50000, 15000)
credit_score = st.slider("Credit Score", 300, 850, 650)

employment = st.selectbox("Employment Status", ["Salaried", "Self-Employed"])
emp_val = 0 if employment == "Salaried" else 1

existing_loans = st.slider("Existing Loans", 0, 5, 1)

if st.button("Predict"):

    data = np.array([[age, income, loan_amount, credit_score, emp_val, existing_loans]])
    data_scaled = scaler.transform(data)

    pred = model.predict(data_scaled)[0]

    if pred == 1:
        st.success(" Loan Approved")
    else:
        st.error(" Loan Rejected")