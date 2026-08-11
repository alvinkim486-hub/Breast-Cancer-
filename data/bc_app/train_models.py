"""
train_models.py
----------------
Trains all 5 classifiers on the Breast Cancer dataset and saves every
artifact the Streamlit app needs: models, scaler, label encoders,
feature order, and a metrics summary.

Run once locally:  python train_models.py
Outputs go to ./models/
"""

import json
import warnings

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, roc_auc_score, confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

DATA_PATH = "data/Breast_Cancer.csv"
MODEL_DIR = "models"
TARGET = "Status"

# ---------------------------------------------------------------- #
# 1. Load & clean
# ---------------------------------------------------------------- #
df = pd.read_csv(DATA_PATH)
df.columns = [c.strip() for c in df.columns]  # "T Stage " -> "T Stage"
df = df.drop_duplicates().reset_index(drop=True)

categorical_cols = df.select_dtypes(include="object").columns.tolist()
categorical_cols = [c for c in categorical_cols if c != TARGET]

# ---------------------------------------------------------------- #
# 2. Encode categoricals (save each encoder so the app can reuse it)
# ---------------------------------------------------------------- #
encoders = {}
df_enc = df.copy()
for col in categorical_cols + [TARGET]:
    le = LabelEncoder()
    df_enc[col] = le.fit_transform(df_enc[col].astype(str))
    encoders[col] = le

# Status: Alive -> 0, Dead -> 1 (confirm & force this mapping so the
# app can reliably interpret probabilities as "risk of death")
status_classes = list(encoders[TARGET].classes_)
if status_classes != sorted(status_classes) or "Alive" not in status_classes:
    pass  # sklearn LabelEncoder sorts alphabetically: Alive=0, Dead=1 (correct already)

# ---------------------------------------------------------------- #
# 3. Scale numeric features (fit on the FULL feature set, saved for reuse)
# ---------------------------------------------------------------- #
feature_cols = [c for c in df_enc.columns if c != TARGET]
scaler = StandardScaler()
X_all_scaled = pd.DataFrame(
    scaler.fit_transform(df_enc[feature_cols]), columns=feature_cols
)
y_all = df_enc[TARGET]

# ---------------------------------------------------------------- #
# 4. Train/test split, then SMOTE on the TRAIN split only
# ---------------------------------------------------------------- #
X_train, X_test, y_train, y_test = train_test_split(
    X_all_scaled, y_all, test_size=0.2, random_state=42, stratify=y_all
)
X_train_res, y_train_res = SMOTE(random_state=42).fit_resample(X_train, y_train)

# ---------------------------------------------------------------- #
# 5. Train the 5 models
# ---------------------------------------------------------------- #
models = {
    "XGBoost": XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
        random_state=42,
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, max_depth=10, min_samples_leaf=2, random_state=42
    ),
    "SVM": SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42),
    "Logistic Regression": LogisticRegression(
        C=1, penalty="l2", solver="liblinear", max_iter=2000, random_state=42
    ),
    "KNN": KNeighborsClassifier(n_neighbors=7, weights="distance", metric="manhattan"),
}

metrics_summary = []
for name, model in models.items():
    model.fit(X_train_res, y_train_res)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics_summary.append({
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred), 4),
        "Recall": round(recall_score(y_test, y_pred), 4),
        "F1 Score": round(f1_score(y_test, y_pred), 4),
        "AUC": round(roc_auc_score(y_test, y_proba), 4),
    })

    cm = confusion_matrix(y_test, y_pred)
    joblib.dump(model, f"{MODEL_DIR}/{name.replace(' ', '_').lower()}.pkl")
    np.save(f"{MODEL_DIR}/{name.replace(' ', '_').lower()}_cm.npy", cm)
    print(f"Trained {name}: AUC={metrics_summary[-1]['AUC']}  F1={metrics_summary[-1]['F1 Score']}")

# ---------------------------------------------------------------- #
# 6. Save preprocessing objects + metadata
# ---------------------------------------------------------------- #
joblib.dump(scaler, f"{MODEL_DIR}/scaler.pkl")
joblib.dump(encoders, f"{MODEL_DIR}/encoders.pkl")
joblib.dump(feature_cols, f"{MODEL_DIR}/feature_cols.pkl")

# save raw category options (pre-encoding) so the UI can show real labels
raw_categories = {c: sorted(df[c].astype(str).unique().tolist()) for c in categorical_cols}
with open(f"{MODEL_DIR}/raw_categories.json", "w") as f:
    json.dump(raw_categories, f, indent=2)

with open(f"{MODEL_DIR}/metrics.json", "w") as f:
    json.dump(metrics_summary, f, indent=2)

# save a small reference row + ranges for numeric fields (for the input form)
numeric_cols = [c for c in feature_cols if c not in categorical_cols]
numeric_ranges = {
    c: {"min": int(df[c].min()), "max": int(df[c].max()), "median": int(df[c].median())}
    for c in numeric_cols
}
with open(f"{MODEL_DIR}/numeric_ranges.json", "w") as f:
    json.dump(numeric_ranges, f, indent=2)

# save a background sample for SHAP (scaled, matches training feature space)
X_train_res.sample(min(100, len(X_train_res)), random_state=42).to_csv(
    f"{MODEL_DIR}/shap_background.csv", index=False
)
X_test.to_csv(f"{MODEL_DIR}/X_test.csv", index=False)
y_test.to_csv(f"{MODEL_DIR}/y_test.csv", index=False)

print("\nAll models & artifacts saved to ./models/")
print(pd.DataFrame(metrics_summary).to_string(index=False))
