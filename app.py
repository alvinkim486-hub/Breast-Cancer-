"""
Breast Cancer Survival Prediction Dashboard
Run locally with:  streamlit run app.py
"""

import json

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st
from sklearn.metrics import confusion_matrix

st.set_page_config(
    page_title="Breast Cancer Survival Prediction",
    page_icon="🎗️",
    layout="wide",
)

MODEL_DIR = "models"


# --------------------------------------------------------------- #
# Cached loaders
# --------------------------------------------------------------- #
@st.cache_resource
def load_artifacts():
    scaler = joblib.load(f"{MODEL_DIR}/scaler.pkl")
    encoders = joblib.load(f"{MODEL_DIR}/encoders.pkl")
    feature_cols = joblib.load(f"{MODEL_DIR}/feature_cols.pkl")
    models = {
        "XGBoost": joblib.load(f"{MODEL_DIR}/xgboost.pkl"),
        "Random Forest": joblib.load(f"{MODEL_DIR}/random_forest.pkl"),
        "SVM": joblib.load(f"{MODEL_DIR}/svm.pkl"),
        "Logistic Regression": joblib.load(f"{MODEL_DIR}/logistic_regression.pkl"),
        "KNN": joblib.load(f"{MODEL_DIR}/knn.pkl"),
    }
    with open(f"{MODEL_DIR}/metrics.json") as f:
        metrics = json.load(f)
    with open(f"{MODEL_DIR}/raw_categories.json") as f:
        raw_categories = json.load(f)
    with open(f"{MODEL_DIR}/numeric_ranges.json") as f:
        numeric_ranges = json.load(f)
    X_test = pd.read_csv(f"{MODEL_DIR}/X_test.csv")
    y_test = pd.read_csv(f"{MODEL_DIR}/y_test.csv").squeeze()
    background = pd.read_csv(f"{MODEL_DIR}/shap_background.csv")
    return (scaler, encoders, feature_cols, models, metrics,
            raw_categories, numeric_ranges, X_test, y_test, background)


(scaler, encoders, feature_cols, models, metrics, raw_categories,
 numeric_ranges, X_test, y_test, background) = load_artifacts()

categorical_cols = [c for c in raw_categories.keys()]
numeric_cols = [c for c in feature_cols if c not in categorical_cols]


# --------------------------------------------------------------- #
# Sidebar navigation
# --------------------------------------------------------------- #
st.sidebar.markdown("## 🎗️ Breast Cancer")
st.sidebar.markdown("### Survival Prediction Dashboard")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigation",
    ["🏠 Home", "🔮 Make Prediction", "📊 Model Performance",
     "📈 Feature Analysis", "📄 Documentation"],
)
st.sidebar.markdown("---")
st.sidebar.caption("Powered by Machine Learning")
st.sidebar.caption("Educational tool — not a clinical diagnostic device")


# --------------------------------------------------------------- #
# Helper: build a model-ready row from raw user inputs
# --------------------------------------------------------------- #
def encode_input(raw_input: dict) -> pd.DataFrame:
    row = {}
    for col in feature_cols:
        if col in categorical_cols:
            le = encoders[col]
            row[col] = le.transform([str(raw_input[col])])[0]
        else:
            row[col] = raw_input[col]
    df_row = pd.DataFrame([row])[feature_cols]
    scaled = scaler.transform(df_row)
    return pd.DataFrame(scaled, columns=feature_cols)


# ================================================================= #
# HOME
# ================================================================= #
if page == "🏠 Home":
    st.markdown(
        """
        <div style="background: linear-gradient(90deg,#6366f1,#a855f7);
        padding:2rem;border-radius:12px;text-align:center;">
        <h1 style="color:white;">🎗️ Breast Cancer Survival Prediction System</h1>
        <p style="color:#e5e7eb;">AI-Powered Clinical Decision Support Tool</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🎯 About This Tool")
        st.write(
            "This dashboard uses five machine learning models to estimate a "
            "breast cancer patient's survival status based on clinical and "
            "pathological parameters. It is designed to support — not replace — "
            "clinical judgment."
        )
        st.markdown("**Features:**")
        st.markdown(
            "- 🧠 Five ML models (XGBoost, Random Forest, SVM, Logistic "
            "Regression, KNN)\n"
            "- 🔮 Interactive prediction interface\n"
            "- 🔍 Explainable AI (SHAP) for prediction transparency\n"
            "- 📈 Comprehensive model performance comparison\n"
            "- 📄 Full documentation of methodology"
        )
    with col2:
        st.subheader("📊 Quick Stats")
        best = max(metrics, key=lambda m: m["AUC"])
        stats_df = pd.DataFrame({
            "Metric": ["Dataset Size", "Features", "Best Model", "Best Model AUC"],
            "Value": ["4,024 patients", f"{len(feature_cols)} clinical parameters",
                      best["Model"], f"{best['AUC']:.2f}"],
        })
        st.table(stats_df.set_index("Metric"))

        st.subheader("🔬 Clinical Features Used")
        st.markdown("- Age, Race, Marital Status\n- T/N Stage, 6th Stage, Grade, "
                     "Differentiation\n- Tumor Size, A Stage\n- Estrogen / "
                     "Progesterone Status\n- Regional Node Examined / Positive\n"
                     "- Survival Months")


# ================================================================= #
# MAKE PREDICTION
# ================================================================= #
elif page == "🔮 Make Prediction":
    st.header("🔮 Make a Prediction")
    st.caption("Enter patient details, choose a model, and get a survival status prediction.")

    model_choice = st.selectbox("Select model", list(models.keys()), index=0)

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        raw_input = {}

        with c1:
            raw_input["Age"] = st.number_input(
                "Age", min_value=numeric_ranges["Age"]["min"],
                max_value=numeric_ranges["Age"]["max"],
                value=numeric_ranges["Age"]["median"])
            raw_input["Race"] = st.selectbox("Race", raw_categories["Race"])
            raw_input["Marital Status"] = st.selectbox(
                "Marital Status", raw_categories["Marital Status"])
            raw_input["T Stage"] = st.selectbox("T Stage", raw_categories["T Stage"])
            raw_input["N Stage"] = st.selectbox("N Stage", raw_categories["N Stage"])

        with c2:
            raw_input["6th Stage"] = st.selectbox("6th Stage", raw_categories["6th Stage"])
            raw_input["differentiate"] = st.selectbox(
                "Differentiation", raw_categories["differentiate"])
            raw_input["Grade"] = st.selectbox("Grade", raw_categories["Grade"])
            raw_input["A Stage"] = st.selectbox("A Stage", raw_categories["A Stage"])
            raw_input["Tumor Size"] = st.number_input(
                "Tumor Size (mm)", min_value=numeric_ranges["Tumor Size"]["min"],
                max_value=numeric_ranges["Tumor Size"]["max"],
                value=numeric_ranges["Tumor Size"]["median"])

        with c3:
            raw_input["Estrogen Status"] = st.selectbox(
                "Estrogen Status", raw_categories["Estrogen Status"])
            raw_input["Progesterone Status"] = st.selectbox(
                "Progesterone Status", raw_categories["Progesterone Status"])
            raw_input["Regional Node Examined"] = st.number_input(
                "Regional Nodes Examined",
                min_value=numeric_ranges["Regional Node Examined"]["min"],
                max_value=numeric_ranges["Regional Node Examined"]["max"],
                value=numeric_ranges["Regional Node Examined"]["median"])
            raw_input["Reginol Node Positive"] = st.number_input(
                "Regional Nodes Positive",
                min_value=numeric_ranges["Reginol Node Positive"]["min"],
                max_value=numeric_ranges["Reginol Node Positive"]["max"],
                value=numeric_ranges["Reginol Node Positive"]["median"])
            raw_input["Survival Months"] = st.number_input(
                "Survival Months (follow-up so far)",
                min_value=numeric_ranges["Survival Months"]["min"],
                max_value=numeric_ranges["Survival Months"]["max"],
                value=numeric_ranges["Survival Months"]["median"])

        submitted = st.form_submit_button("Predict", use_container_width=True)

    if submitted:
        X_input = encode_input(raw_input)
        model = models[model_choice]
        pred = model.predict(X_input)[0]
        proba = model.predict_proba(X_input)[0]

        label = "Dead" if pred == 1 else "Alive"
        risk = proba[1]

        st.markdown("---")
        r1, r2 = st.columns([1, 2])
        with r1:
            if label == "Alive":
                st.success(f"### Predicted status: {label}")
            else:
                st.error(f"### Predicted status: {label}")
            st.metric("Estimated risk of death", f"{risk:.1%}")
        with r2:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=risk * 100,
                title={"text": "Risk Score (%)"},
                gauge={"axis": {"range": [0, 100]},
                       "bar": {"color": "#a855f7"},
                       "steps": [
                           {"range": [0, 33], "color": "#dcfce7"},
                           {"range": [33, 66], "color": "#fef9c3"},
                           {"range": [66, 100], "color": "#fee2e2"},
                       ]},
            ))
            fig.update_layout(height=250, margin=dict(t=30, b=0))
            st.plotly_chart(fig, use_container_width=True)

        # SHAP explanation (tree models only, for speed/reliability)
        if model_choice in ("XGBoost", "Random Forest"):
            st.subheader("🔍 Why this prediction? (SHAP)")
            explainer = shap.TreeExplainer(model)
            shap_values = explainer(X_input)
            sv = shap_values[0]
            vals = sv.values if sv.values.ndim == 1 else sv.values[:, 1]
            shap_df = pd.DataFrame({
                "Feature": feature_cols, "SHAP value": vals
            }).sort_values("SHAP value", key=abs, ascending=True)
            fig2 = go.Figure(go.Bar(
                x=shap_df["SHAP value"], y=shap_df["Feature"],
                orientation="h",
                marker_color=["#ef4444" if v > 0 else "#22c55e" for v in shap_df["SHAP value"]],
            ))
            fig2.update_layout(
                height=420, margin=dict(l=10, r=10, t=10, b=10),
                xaxis_title="Impact on prediction (red = pushes toward Dead)")
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("SHAP explanations are shown for tree-based models "
                    "(XGBoost / Random Forest). Select one of those above to see it.")


# ================================================================= #
# MODEL PERFORMANCE
# ================================================================= #
elif page == "📊 Model Performance":
    st.header("📊 Model Performance")

    metrics_df = pd.DataFrame(metrics).set_index("Model")
    st.dataframe(metrics_df.style.highlight_max(axis=0, color="#bbf7d0"),
                 use_container_width=True)

    fig = go.Figure()
    for m in ["Accuracy", "Precision", "Recall", "F1 Score", "AUC"]:
        fig.add_trace(go.Bar(name=m, x=metrics_df.index, y=metrics_df[m]))
    fig.update_layout(barmode="group", height=450, yaxis_title="Score",
                       legend_title="Metric")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Confusion Matrix")
    cm_model = st.selectbox("Model", list(models.keys()), key="cm_model")
    cm_key = cm_model.replace(" ", "_").lower()
    cm = np.load(f"{MODEL_DIR}/{cm_key}_cm.npy")
    fig_cm = go.Figure(go.Heatmap(
        z=cm, x=["Pred: Alive", "Pred: Dead"], y=["True: Alive", "True: Dead"],
        text=cm, texttemplate="%{text}", colorscale="Blues"))
    fig_cm.update_layout(height=400)
    st.plotly_chart(fig_cm, use_container_width=True)


# ================================================================= #
# FEATURE ANALYSIS
# ================================================================= #
elif page == "📈 Feature Analysis":
    st.header("📈 Feature Analysis")
    st.caption("Global SHAP importance for XGBoost across the held-out test set.")

    xgb_model = models["XGBoost"]
    explainer = shap.TreeExplainer(xgb_model)
    sample = X_test.sample(min(200, len(X_test)), random_state=42)
    shap_values = explainer(sample)

    mean_abs = np.abs(shap_values.values).mean(axis=0)
    importance_df = pd.DataFrame({
        "Feature": feature_cols, "Mean |SHAP value|": mean_abs
    }).sort_values("Mean |SHAP value|", ascending=True)

    fig = go.Figure(go.Bar(
        x=importance_df["Mean |SHAP value|"], y=importance_df["Feature"],
        orientation="h", marker_color="#6366f1"))
    fig.update_layout(height=500, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Correlation with Status")
    corr_df = pd.concat([X_test.reset_index(drop=True),
                          y_test.reset_index(drop=True)], axis=1)
    corr = corr_df.corr(numeric_only=True)["Status"].drop("Status").sort_values()
    fig2 = go.Figure(go.Bar(x=corr.values, y=corr.index, orientation="h",
                             marker_color="#a855f7"))
    fig2.update_layout(height=500, xaxis_title="Correlation with Status (Dead=1)")
    st.plotly_chart(fig2, use_container_width=True)


# ================================================================= #
# DOCUMENTATION
# ================================================================= #
elif page == "📄 Documentation":
    st.header("📄 Documentation")
    st.markdown(
        """
### Data
Source: SEER breast cancer dataset, 4,024 patient records, 15 clinical
features after cleaning. Target: `Status` (Alive / Dead).

### Preprocessing
- Duplicate rows removed
- Categorical variables label-encoded
- All features standardized (`StandardScaler`)
- Class imbalance (≈85% Alive / 15% Dead) addressed with SMOTE on the
  training split only — the test split stays untouched to give a
  realistic performance estimate

### Models
XGBoost, Random Forest, SVM (RBF kernel), Logistic Regression, and KNN
were each trained on the SMOTE-resampled training data and evaluated on
a held-out 20% test split.

### Explainability
SHAP (SHapley Additive exPlanations) is used to show which features
push a given prediction toward "Alive" or "Dead", both for individual
predictions and in aggregate.

### Limitations
This tool is for **educational and portfolio purposes only**. It is
not validated for clinical use and should never be used to inform real
treatment decisions. Predictions reflect patterns in a historical
dataset, not individualized medical advice.
        """
    )
