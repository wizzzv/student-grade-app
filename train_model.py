"""
train_model.py - trains the two models used by the app and saves them.

Run it only if you want to re-create the model files:   python train_model.py
(The repository already contains the saved files, so the app does NOT need this script.)

Model 1 "full"  : Linear Regression with G1 and G2   (39 features)
Model 2 "early" : Linear Regression without G1 and G2 (37 features)
Both use the same 80/20 split as the notebooks (random_state = 42).
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import NUM_COLS_EARLY, NUM_COLS_WITH, build_features

RANDOM_STATE = 42

# ---------- 1. Load and prepare the data (same as the notebooks) ----------
raw = pd.read_csv("student-por.csv", sep=";")
df = build_features(raw)
X = df.drop(columns="G3")
y = df["G3"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
print("Train:", X_train.shape, "| Test:", X_test.shape)


# ---------- 2. Train one model and save it ----------
def train_and_save(columns, num_cols, file_name):
    preprocessor = ColumnTransformer([("scale_numeric", StandardScaler(), num_cols)], remainder="passthrough")
    model = Pipeline([("preprocessing", preprocessor), ("model", LinearRegression())])
    model.fit(X_train[columns], y_train)

    predictions = model.predict(X_test[columns])
    result = {
        "file": file_name,
        "columns": list(columns),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "r2": float(r2_score(y_test, predictions)),
    }
    joblib.dump(model, file_name)
    print(f"{file_name}: {len(columns)} features | RMSE {result['rmse']:.3f} | "
          f"MAE {result['mae']:.3f} | R2 {result['r2']:.3f}")
    return result


columns_full = list(X.columns)                                   # 39 columns
columns_early = [c for c in X.columns if c not in ("G1", "G2")]  # 37 columns

info = {
    "full": train_and_save(columns_full, NUM_COLS_WITH, "model_with_g1g2.joblib"),
    "early": train_and_save(columns_early, NUM_COLS_EARLY, "model_early.joblib"),
}

# ---------- 3. Information for the app: starting values and dropdown options ----------
# The app starts with a "typical student": median for numbers, most common value for text.
train_raw = raw.loc[X_train.index].drop(columns="G3")
defaults, options = {}, {}
for col in train_raw.columns:
    if train_raw[col].dtype.kind in "iu":                 # numeric column
        defaults[col] = int(train_raw[col].median())
    else:                                                 # text column
        defaults[col] = str(train_raw[col].mode()[0])
        options[col] = sorted(str(v) for v in train_raw[col].unique())

info["defaults"] = defaults
info["options"] = options
info["n_students"] = int(len(raw))
info["n_train"] = int(len(X_train))
info["n_test"] = int(len(X_test))

with open("app_info.json", "w") as f:
    json.dump(info, f, indent=2)
print("Saved app_info.json")
