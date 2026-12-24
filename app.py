import streamlit as st
import joblib
import numpy as np

# Load model and scaler
model = joblib.load('loan_model.pkl')
scaler = joblib.load('scaler.pkl')

# App title and description
st.set_page_config(page_title="Loan Approval Predictor", page_icon="💰")
st.title("🏦 Loan Approval Prediction")
st.write("Enter the applicant's details below to get an instant prediction.")

# Create input fields (order must match training features)
age = st.number_input("Age", min_value=18, max_value=100, value=30)
income = st.number_input("Annual Income ($)", min_value=0, value=50000)
loan_amount = st.number_input("Loan Amount ($)", min_value=0, value=100000)
credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=700)
employment_years = st.number_input("Years of Employment", min_value=0.0, max_value=50.0, value=5.0)
dti = st.number_input("Debt-to-Income Ratio", min_value=0.0, max_value=1.0, value=0.3, format="%.3f")
education = st.selectbox("Education Level", options=[1, 2, 3, 4], 
                         format_func=lambda x: {1:"High School", 2:"Bachelor", 3:"Master", 4:"PhD"}[x])

# Predict button
if st.button("Check Approval Status"):
    # Collect inputs in the correct order
    features = np.array([[age, income, loan_amount, credit_score, employment_years, dti, education]])
    # Scale features
    features_scaled = scaler.transform(features)
    # Predict
    prediction = model.predict(features_scaled)[0]
    proba = model.predict_proba(features_scaled)[0][1]
    
    if prediction == 1:
        st.success(f"✅ Loan Approved (probability: {proba:.2f})")
    else:
        st.error(f"❌ Loan Rejected (probability: {proba:.2f})")

# Optional: show feature importance (coefficients)
if st.checkbox("Show model coefficients"):
    coefs = model.coef_[0]
    feature_names = ['Age', 'Income', 'LoanAmount', 'CreditScore', 'EmploymentYears', 'DebtToIncomeRatio', 'EducationLevel']
    st.write("Logistic Regression Coefficients (scaled features):")
    for name, coef in zip(feature_names, coefs):
        st.write(f"- {name}: {coef:.4f}")