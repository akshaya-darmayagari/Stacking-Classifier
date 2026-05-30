import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression

# Create folders
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

# 1. Load dataset
df = pd.read_csv("data/Churn_Modelling.csv")

# 2. Preprocessing
df = df.drop(["RowNumber", "CustomerId", "Surname"], axis=1)
df = pd.get_dummies(df, columns=["Geography", "Gender"], drop_first=True)

for col in df.columns:
    if df[col].dtype == "bool":
        df[col] = df[col].astype(int)

# Separate features and target
X = df.drop("Exited", axis=1)
y = df["Exited"]

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Define Diverse Base Learners (Clf)
base_learners = [
    ("dt", DecisionTreeClassifier(max_depth=6, random_state=42)),
    ("rf", RandomForestClassifier(n_estimators=50, max_depth=8, random_state=42)),
    ("ada", AdaBoostClassifier(n_estimators=50, random_state=42))
]

# 5. Define Meta-Learner and Stacking Classifier
meta_learner = LogisticRegression(random_state=42)
stacking_clf = StackingClassifier(
    estimators=base_learners,
    final_estimator=meta_learner,
    cv=5,
    n_jobs=-1
)

print("Training Stacking Classifier...")
stacking_clf.fit(X_train_scaled, y_train)

# 6. Save compressed artifacts using Joblib
joblib.dump(stacking_clf, "models/stacking_clf_model.pkl", compress=3)
joblib.dump(scaler, "models/scaler.pkl", compress=3)

print("Stacking Classifier trained and saved successfully.")