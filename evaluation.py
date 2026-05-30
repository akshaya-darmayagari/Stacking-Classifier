import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

# Load compressed artifacts
model = joblib.load("models/stacking_clf_model.pkl")
scaler = joblib.load("models/scaler.pkl")

# Load and split dataset
df = pd.read_csv("data/Churn_Modelling.csv")
df = df.drop(["RowNumber", "CustomerId", "Surname"], axis=1)
df = pd.get_dummies(df, columns=["Geography", "Gender"], drop_first=True)

for col in df.columns:
    if df[col].dtype == "bool":
        df[col] = df[col].astype(int)

X = df.drop("Exited", axis=1)
y = df["Exited"]

_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_test_scaled = scaler.transform(X_test)

# Generate Stacking Predictions
stacking_pred = model.predict(X_test_scaled)

# Helper function to compute metrics
def compute_metrics(actual, predicted):
    return {
        "Accuracy": accuracy_score(actual, predicted),
        "Precision": precision_score(actual, predicted, average="weighted"),
        "Recall": recall_score(actual, predicted, average="weighted"),
        "F1": f1_score(actual, predicted, average="weighted")
    }

# Compute Stacking Metrics
stacking_metrics = compute_metrics(y_test, stacking_pred)

# Compare with Individual Base Learners
base_results = {}
for name, estimator in model.named_estimators_.items():
    base_pred = estimator.predict(X_test_scaled)
    base_results[name] = compute_metrics(y_test, base_pred)

# Display Comparison
print("=================== PERFORMANCE COMPARISON ===================")
for name, metrics in base_results.items():
    print(f"Base Learner: {name.upper()}")
    print(f"  Accuracy: {metrics['Accuracy']:.4f} | Precision: {metrics['Precision']:.4f} | F1: {metrics['F1']:.4f}")
print("--------------------------------------------------------------")
print("STACKING MODEL (Meta-Learner: Logistic Regression)")
print(f"  Accuracy: {stacking_metrics['Accuracy']:.4f} | Precision: {stacking_metrics['Precision']:.4f} | F1: {stacking_metrics['F1']:.4f}")
print("==============================================================")

# Plot Confusion Matrix
cm = confusion_matrix(y_test, stacking_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Retained", "Exited"])
disp.plot(cmap=plt.cm.Oranges)
plt.title("Stacking Classifier: Confusion Matrix")
plt.show()