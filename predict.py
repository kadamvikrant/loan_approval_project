"""Predict for one applicant. Edit the values below."""
import joblib
import pandas as pd
from features import add_features

applicant = {
    "ApplicantIncome": 5000, "CoapplicantIncome": 1500,
    "LoanAmount": 130,          # in thousands
    "Loan_Amount_Term": 360,    # months
    "Credit_History": 1, "Dependents": "0", "Education": "Graduate",
    "Self_Employed": "No", "Property_Area": "Semiurban",
}

model = joblib.load("loan_model.joblib")
p = model.predict_proba(add_features(pd.DataFrame([applicant])))[0, 1]
print("Approved" if p >= 0.5 else "Rejected", f"(approval probability {p:.1%})")
