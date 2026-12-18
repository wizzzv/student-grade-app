"""
features.py - data preparation shared by train_model.py and app.py.

Why one shared file?
The model was trained on 39 prepared columns (new features, 0/1 codes, one-hot columns).
The app must prepare the user's input in EXACTLY the same way.
If both files use this one function, they cannot get out of sync.
These are the same steps as in our Week 2 and Week 3 notebooks.
"""
import numpy as np
import pandas as pd

# yes/no columns that become 0/1
YES_NO_COLS = ["schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic"]

# numeric columns that StandardScaler scales (same lists as in the notebooks)
NUM_COLS_WITH = ["age", "traveltime", "studytime", "failures", "famrel", "freetime", "goout", "health",
                 "G1", "G2", "absences_log", "alc_total", "parents_edu"]
NUM_COLS_EARLY = ["age", "traveltime", "studytime", "failures", "famrel", "freetime", "goout", "health",
                  "absences_log", "alc_total", "parents_edu"]


def build_features(raw, feature_columns=None):
    """Turn raw student data (original columns) into model-ready columns.

    raw             : DataFrame with the original columns (one or many students)
    feature_columns : None  -> training mode (all students, same as the notebook)
                      list  -> app mode (one student): return exactly these columns, in this order
    """
    df = raw.copy()

    # Step 1: new features (Week 2)
    df["absences_log"] = np.log1p(df["absences"])      # log(1 + absences)
    df["alc_total"] = df["Dalc"] + df["Walc"]          # weekday + weekend alcohol
    df["parents_edu"] = df["Medu"] + df["Fedu"]        # mother + father education
    df = df.drop(columns=["absences", "Dalc", "Walc", "Medu", "Fedu"])

    # Step 2: yes/no -> 0/1
    for col in YES_NO_COLS:
        df[col] = df[col].map({"no": 0, "yes": 1})

    # Step 3: text columns -> 0/1 columns (one-hot encoding)
    if feature_columns is None:
        # training: drop_first=True removes one category per column (same as the notebook)
        df = pd.get_dummies(df, drop_first=True, dtype=int)
    else:
        # app: with ONE student, get_dummies cannot know which category is "the first one".
        # So we make all dummy columns, then keep only the columns the model knows.
        # A missing column gets 0. That is the same result as drop_first=True.
        df = pd.get_dummies(df, dtype=int)
        df = df.reindex(columns=feature_columns, fill_value=0)

    return df
