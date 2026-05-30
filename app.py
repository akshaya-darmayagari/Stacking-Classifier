import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

# Page configuration
st.set_page_config(
    page_title="Stacking Classification App",
    page_icon="🌸",
    layout="wide"
)

# Soft Light Orange Theme CSS (Dropdown safe)
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background-color: #fff7ed;
}
[data-testid="stSidebar"] {
    background-color: #ffedd5;
    border-right: 1px solid #fed7aa;
}
h1, h2, h3, h4, h5, h6, .stMarkdown p, label, .stMetricValue, [data-testid="stHeader"] {
    color: #0f172a !important;
    font-family: 'Segoe UI', system-ui, sans-serif;
}
.hero-banner {
    background: linear-gradient(135deg, #ffffff 0%, #fff7ed 100%);
    padding: 35px;
    border-radius: 16px;
    border: 1px solid #fed7aa;
    border-bottom: 4px solid #ea580c;
    box-shadow: 0px 10px 30px rgba(234, 88, 12, 0.05);
    margin-bottom: 30px;
    text-align: center;
}
.hero-banner h1 {
    color: #9a3412 !important;
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 36px;
    font-weight: 700;
    margin-bottom: 5px;
}
.hero-banner p {
    color: #c2410c !important;
    font-size: 15px;
}
div[data-testid="metric-container"] {
    background-color: #ffffff;
    border: 1px solid #fed7aa;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
}
.input-card {
    background-color: #ffffff;
    border: 1px solid #fed7aa;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 20px;
}
.stDataFrame {
    background-color: white !important;
    border-radius: 8px;
}
.stButton > button {
    background: linear-gradient(135deg, #ea580c, #c2410c);
    color: white !important;
    font-weight: 700;
    border-radius: 8px;
    padding: 12px 30px;
    border: none;
    cursor: pointer;
    box-shadow: 0px 4px 15px rgba(234, 88, 12, 0.2);
}
.stButton > button:hover {
    background: linear-gradient(135deg, #c2410c, #9a3412);
    transform: translateY(-1px);
}
</style>
""", unsafe_allow_html=True)

# Hero Banner
st.markdown("""
<div class="hero-banner">
    <h1>BANK CUSTOMER CHURN SYSTEM</h1>
    <p>Ensemble Stacking Classifier (Decision Tree + Random Forest + AdaBoost) • Meta-Learner: Logistic Regression</p>
</div>
""", unsafe_allow_html=True)

# Load Model & Scaler
try:
    model = joblib.load("models/stacking_clf_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    df = pd.read_csv("data/Churn_Modelling.csv")
except FileNotFoundError:
    st.error("Model artifacts not found. Please run model_training.py first.")
    st.stop()

with st.sidebar:
    st.markdown("### Stacking Architecture")
    st.info("**Base Learners:**\n1. Decision Tree\n2. Random Forest\n3. AdaBoost")
    st.info("**Meta-Learner:**\nLogistic Regression")

tab_dashboard, tab_diagnostics, tab_calculator = st.tabs([
    "📊 Executive Summary", 
    "⚙️ Model Diagnostics & Comparison", 
    "🔮 Attrition Predictor"
])

# ========================================
# TAB 1: EXECUTIVE SUMMARY
# ========================================
with tab_dashboard:
    st.subheader("Key Portfolio Indicators")
    churn_rate = df["Exited"].mean() * 100

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Monitored Portfolio", f"{df.shape[0]:,}")
    col2.metric("Predictive Dimensions", df.shape[1] - 4)
    col3.metric("Observed Churn", f"{churn_rate:.2f}%")
    col4.metric("Retention Efficiency", f"{100 - churn_rate:.2f}%")

    st.subheader("Client Log Preview")
    st.dataframe(df.head(), use_container_width=True)

# ========================================
# TAB 2: MODEL DIAGNOSTICS & COMPARISON
# ========================================
with tab_diagnostics:
    st.subheader("Performance Comparison (Stacking vs Base Learners)")

    # Preprocess
    eval_df = df.drop(["RowNumber", "CustomerId", "Surname"], axis=1)
    eval_df = pd.get_dummies(eval_df, columns=["Geography", "Gender"], drop_first=True)
    for col in eval_df.columns:
        if eval_df[col].dtype == "bool":
            eval_df[col] = eval_df[col].astype(int)

    X = eval_df.drop("Exited", axis=1)
    y = eval_df["Exited"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_test_scaled = scaler.transform(X_test)

    # Predictions
    stacking_pred = model.predict(X_test_scaled)
    dt_pred = model.named_estimators_['dt'].predict(X_test_scaled)
    rf_pred = model.named_estimators_['rf'].predict(X_test_scaled)
    ada_pred = model.named_estimators_['ada'].predict(X_test_scaled)

    # Comparison DataFrame
    comparison_data = {
        "Model": ["Decision Tree (Base)", "Random Forest (Base)", "AdaBoost (Base)", "STACKING CLASSIFIER (Meta)"],
        "Accuracy": [
            accuracy_score(y_test, dt_pred),
            accuracy_score(y_test, rf_pred),
            accuracy_score(y_test, ada_pred),
            accuracy_score(y_test, stacking_pred)
        ],
        "Precision (Weighted)": [
            precision_score(y_test, dt_pred, average="weighted"),
            precision_score(y_test, rf_pred, average="weighted"),
            precision_score(y_test, ada_pred, average="weighted"),
            precision_score(y_test, stacking_pred, average="weighted")
        ],
        "Recall (Weighted)": [
            recall_score(y_test, dt_pred, average="weighted"),
            recall_score(y_test, rf_pred, average="weighted"),
            recall_score(y_test, ada_pred, average="weighted"),
            recall_score(y_test, stacking_pred, average="weighted")
        ],
        "F1-Score (Weighted)": [
            f1_score(y_test, dt_pred, average="weighted"),
            f1_score(y_test, rf_pred, average="weighted"),
            f1_score(y_test, ada_pred, average="weighted"),
            f1_score(y_test, stacking_pred, average="weighted")
        ]
    }
    
    st.dataframe(pd.DataFrame(comparison_data), use_container_width=True)

    col_cm, col_info = st.columns(2)
    with col_cm:
        st.subheader("Confusion Matrix (Stacking)")
        fig, ax = plt.subplots(facecolor="#fff7ed")
        cm = confusion_matrix(y_test, stacking_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Retained", "Exited"])
        disp.plot(ax=ax, cmap=plt.cm.Oranges)
        ax.tick_params(colors='#0f172a')
        st.pyplot(fig)
    with col_info:
        st.subheader("Ensemble Dynamics")
        st.write("""
        Stacking coordinates multiple classifiers to form a robust predictive network:
        * **Decision Trees** establish initial decision boundaries.
        * **Random Forests** reduce variance via bagging.
        * **AdaBoost** minimizes error recursively.
        
        The **Logistic Regression Meta-Learner** evaluates base prediction inputs on cross-validated validation sets to form final decisions without overfitting.
        """)

# ========================================
# TAB 3: ATTRITION PREDICTOR
# ========================================
with tab_calculator:
    st.subheader("Evaluate Client Attrition Risks")
    col_dem, col_fin, col_rel = st.columns(3)

    with col_dem:
        st.markdown('<div class="input-card">', unsafe_allow_html=True)
        st.markdown("### 👤 Client Demographics")
        age = st.slider("Age (Years)", 18, 90, 38)
        gender = st.selectbox("Client Gender", ["Female", "Male"])
        geography = st.selectbox("Registered Location", ["France", "Germany", "Spain"])
        st.markdown('</div>', unsafe_allow_html=True)

    with col_fin:
        st.markdown('<div class="input-card">', unsafe_allow_html=True)
        st.markdown("### 💳 Financial Standing")
        credit_score = st.slider("Credit Score", 300, 850, 640)
        balance = st.number_input("Current Account Balance ($)", min_value=0.0, value=65000.0, step=2500.0)
        salary = st.number_input("Estimated Annual Salary ($)", min_value=0.0, value=110000.0, step=5000.0)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_rel:
        st.markdown('<div class="input-card">', unsafe_allow_html=True)
        st.markdown("### 🤝 Bank Relationship")
        tenure = st.slider("Account Age / Tenure (Years)", 0, 10, 4)
        num_products = st.slider("Number of Active Products", 1, 4, 2)
        has_card = st.selectbox("Possesses Bank Credit Card?", ["No", "Yes"])
        is_active = st.selectbox("Registered as Active Member?", ["No", "Yes"])
        st.markdown('</div>', unsafe_allow_html=True)

    if st.button("RUN ATTRITION RISK EVALUATION", use_container_width=True):
        has_card_val = 1 if has_card == "Yes" else 0
        is_active_val = 1 if is_active == "Yes" else 0
        gender_male = 1 if gender == "Male" else 0
        
        geography_germany = 0
        geography_spain = 0
        if geography == "Germany":
            geography_germany = 1
        elif geography == "Spain":
            geography_spain = 1

        raw_row = np.array([[credit_score, age, tenure, balance, num_products, has_card_val, is_active_val, salary, geography_germany, geography_spain, gender_male]])
        scaled_row = scaler.transform(raw_row)
        prediction = model.predict(scaled_row)[0]
        prob = model.predict_proba(scaled_row)[0]
        attrition_probability = prob[1] * 100

        if prediction == 1:
            color_theme = "linear-gradient(90deg, #9a3412, #ea580c)"
            status_tag = "CRITICAL CHURN RISK WARNING"
        else:
            color_theme = "linear-gradient(90deg, #10b981, #059669)"
            status_tag = "SECURE (LOW RISK OF CHURN)"

        st.markdown(f"""
        <div style="background: {color_theme}; padding: 30px; border-radius: 12px; text-align: center; font-size: 26px; font-weight: 700; color: white;">
            Risk Evaluation: {status_tag}<br>Calculated Probability of Churn: {attrition_probability:.2f}%
        </div>
        """, unsafe_allow_html=True)
        st.balloons()