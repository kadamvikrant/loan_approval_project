"""Create a synthetic loan dataset (same column names as the common Kaggle loan set)."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 1500
df = pd.DataFrame({
    "Gender": rng.choice(["Male", "Female"], n, p=[0.7, 0.3]),
    "Married": rng.choice(["Yes", "No"], n, p=[0.65, 0.35]),
    "Dependents": rng.choice(["0", "1", "2", "3+"], n, p=[0.57, 0.17, 0.17, 0.09]),
    "Education": rng.choice(["Graduate", "Not Graduate"], n, p=[0.78, 0.22]),
    "Self_Employed": rng.choice(["Yes", "No"], n, p=[0.14, 0.86]),
    "ApplicantIncome": rng.lognormal(8.4, 0.5, n).round(),
    "CoapplicantIncome": (rng.lognormal(7.6, 0.5, n) * rng.binomial(1, 0.55, n)).round(),
    "LoanAmount": rng.lognormal(4.85, 0.4, n).round(),  # in thousands
    "Loan_Amount_Term": rng.choice([120, 180, 240, 360], n, p=[0.05, 0.1, 0.05, 0.8]),
    "Credit_History": rng.binomial(1, 0.83, n).astype(float),
    "Property_Area": rng.choice(["Urban", "Semiurban", "Rural"], n),
})

# Approval depends mainly on credit history and repayment burden, plus noise
emi = df.LoanAmount * 1000 / df.Loan_Amount_Term
burden = emi / (df.ApplicantIncome + df.CoapplicantIncome)
score = (-1.0 + 3.0 * df.Credit_History - 8.0 * (burden - 0.07)
         + 0.3 * (df.Education == "Graduate") + 0.3 * (df.Property_Area == "Semiurban"))
prob = 1 / (1 + np.exp(-1.6 * score))
df["Loan_Status"] = np.where(rng.random(n) < prob, "Y", "N")

# Add missing values so preprocessing has real work to do
for col in ["Gender", "Self_Employed", "LoanAmount", "Credit_History"]:
    df.loc[rng.random(n) < 0.04, col] = np.nan

df.to_csv("loan_data.csv", index=False)
print("Saved loan_data.csv", df.shape)
