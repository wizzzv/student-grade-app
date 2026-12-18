"""
check_predictions.py - proves that the app gives the SAME answers as the notebook.

For every one of the 130 test students we do what the app does:
raw values -> build_features (one student) -> saved model -> prediction,
and compare with the prediction made from the notebook's prepared data.
Run:  python check_predictions.py
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from features import build_features

raw = pd.read_csv("student-por.csv", sep=";")
df = build_features(raw)                                  # notebook way (all students at once)
X, y = df.drop(columns="G3"), df["G3"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

info = json.load(open("app_info.json"))
for key in ["full", "early"]:
    model = joblib.load(info[key]["file"])
    columns = info[key]["columns"]
    notebook_pred = model.predict(X_test[columns])        # prediction from the prepared test table
    worst = 0.0
    for idx in X_test.index:                              # app way: one raw student at a time
        student = raw.loc[[idx]].drop(columns="G3")
        row = build_features(student, columns)
        assert list(row.columns) == columns               # same columns, same order
        assert (row.iloc[0].values == X_test.loc[idx, columns].values).all()   # same numbers
        app_pred = model.predict(row)[0]
        worst = max(worst, abs(app_pred - notebook_pred[list(X_test.index).index(idx)]))
    print(f"{key:5s}: 130 students checked, largest difference app vs notebook = {worst:.2e}")
    assert worst < 1e-9
print("OK - the app prepares data exactly like the notebook.")
