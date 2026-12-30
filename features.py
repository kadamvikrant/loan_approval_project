"""Feature engineering shared by training and prediction."""
import numpy as np

# Gender and Married are deliberately left out to avoid unfair decisions
NUMERIC = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term",
           "Credit_History", "TotalIncome", "EMI_to_Income"]
CATEGORICAL = ["Dependents", "Education", "Self_Employed", "Property_Area"]


def add_features(df):
    df = df.copy()
    df["TotalIncome"] = df["ApplicantIncome"] + df["CoapplicantIncome"]
    emi = df["LoanAmount"] * 1000 / df["Loan_Amount_Term"]
    df["EMI_to_Income"] = emi / df["TotalIncome"].replace(0, np.nan)
    return df
