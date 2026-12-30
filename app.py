"""Web app: streamlit run app.py"""
import joblib
import pandas as pd
import streamlit as st
from features import add_features

st.title("Loan Approval Prediction")
a = {
    "ApplicantIncome": st.number_input("Applicant monthly income", 0, value=5000),
    "CoapplicantIncome": st.number_input("Co-applicant monthly income", 0, value=0),
    "LoanAmount": st.number_input("Loan amount (thousands)", 1, value=130),
    "Loan_Amount_Term": st.selectbox("Term (months)", [360, 240, 180, 120]),
    "Credit_History": 1 if st.selectbox("Good credit history?", ["Yes", "No"]) == "Yes" else 0,
    "Dependents": st.selectbox("Dependents", ["0", "1", "2", "3+"]),
    "Education": st.selectbox("Education", ["Graduate", "Not Graduate"]),
    "Self_Employed": st.selectbox("Self employed", ["No", "Yes"]),
    "Property_Area": st.selectbox("Property area", ["Urban", "Semiurban", "Rural"]),
}
if st.button("Predict"):
    if a["ApplicantIncome"] + a["CoapplicantIncome"] == 0:
        st.error("Enter an income above zero.")
    else:
        model = joblib.load("loan_model.joblib")
        p = model.predict_proba(add_features(pd.DataFrame([a])))[0, 1]
        (st.success if p >= 0.5 else st.error)(
            f"{'Approved' if p >= 0.5 else 'Rejected'} (probability {p:.1%})")
