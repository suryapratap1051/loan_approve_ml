import pandas as pd
import joblib
from sklearn.model_selection import train_test_split

# Load model and scaler
model = joblib.load('loan_model.pkl')
scaler = joblib.load('scaler.pkl')

# Load data (same as used in training)
data = pd.read_csv('loan_data.csv')
X = data.drop('Loan_Status', axis=1)
y = data['Loan_Status']

# Split (same random_state to get same test set as in training)
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale test features
X_test_scaled = scaler.transform(X_test)

# Predict and evaluate
y_pred = model.predict(X_test_scaled)
accuracy = (y_pred == y_test).mean()
print(f"Test Accuracy (reloaded model): {accuracy:.4f}")

# Optionally test a single custom input
print("\n--- Testing with a custom applicant ---")
custom_applicant = [[35, 60000, 150000, 720, 8, 0.25, 3]]  # Age, Income, LoanAmount, CreditScore, EmploymentYears, DTI, EducationLevel
custom_scaled = scaler.transform(custom_applicant)
prediction = model.predict(custom_scaled)[0]
probability = model.predict_proba(custom_scaled)[0][1]

status = "Approved" if prediction == 1 else "Rejected"
print(f"Applicant features: {custom_applicant[0]}")
print(f"Prediction: {status} (probability of approval: {probability:.2f})") 