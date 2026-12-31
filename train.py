"""Compare models, tune the best one, evaluate and save it."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, roc_auc_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from features import CATEGORICAL, NUMERIC, add_features

df = add_features(pd.read_csv("loan_data.csv", dtype={"Dependents": str}))
X = df[NUMERIC + CATEGORICAL]
y = (df["Loan_Status"] == "Y").astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

prep = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), NUMERIC),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
])

models = {
    "Logistic Regression": (LogisticRegression(max_iter=1000), {"model__C": [0.1, 1, 10]}),
    "Decision Tree": (DecisionTreeClassifier(random_state=42), {"model__max_depth": [3, 5, 7]}),
    "Random Forest": (RandomForestClassifier(random_state=42, class_weight="balanced"), {"model__max_depth": [4, 7, None]}),
    "Gradient Boosting": (GradientBoostingClassifier(random_state=42),
                          {"model__learning_rate": [0.03, 0.1], "model__max_depth": [2, 3]}),
}

best_name, best = None, None
for name, (model, grid) in models.items():
    search = GridSearchCV(Pipeline([("prep", prep), ("model", model)]), grid,
                          cv=5, scoring="roc_auc")
    search.fit(X_train, y_train)
    print(f"{name:20s} CV ROC-AUC: {search.best_score_:.3f}")
    if best is None or search.best_score_ > best.best_score_:
        best_name, best = name, search

pred = best.predict(X_test)
print(f"\nBest model: {best_name}")
print(f"Test ROC-AUC: {roc_auc_score(y_test, best.predict_proba(X_test)[:, 1]):.3f}")
print(f"Majority-class baseline accuracy: {max(y_test.mean(), 1 - y_test.mean()):.3f}\n")
print(classification_report(y_test, pred, target_names=["Rejected", "Approved"]))

ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["Rejected", "Approved"])
plt.title(best_name)
plt.savefig("confusion_matrix.png", dpi=120, bbox_inches="tight")
joblib.dump(best.best_estimator_, "loan_model.joblib")
print("Saved loan_model.joblib and confusion_matrix.png")
