# Loan Approval Prediction

Binary classification: will a loan application be approved?

## Run
    pip install -r requirements.txt
    python generate_data.py
    python train.py
    python predict.py
    streamlit run app.py

## Workflow
1. Data: 1500 SYNTHETIC records (not real bank data).
2. Features: total income and EMI-to-income ratio (EMI ignores interest).
3. Preprocessing: median / most-frequent imputation, scaling, one-hot encoding.
4. Models: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting,
   tuned with 5-fold GridSearchCV on ROC-AUC.
5. Evaluation: held-out 20% test set, classification report, confusion matrix.

## Using a real dataset
Replace loan_data.csv with one that has the same columns (for example the Kaggle
"Loan Prediction" data) and skip generate_data.py.

## Limitations
For learning only. Real lending needs fairness testing, explainability and regulatory review.
