"""
Student Grade Predictor - Streamlit web app
Introduction to Machine Learning, KBTU | Team Gradient Decent, project 13

The app loads two models that we trained and saved before (it does NOT train anything):
  - "With G1 / G2"       : Linear Regression, uses the first and second period grades
  - "Early prediction"   : Linear Regression, does NOT use G1 and G2
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from features import build_features

HERE = Path(__file__).parent        # the folder of this file, so paths work everywhere
PASS_MARK = 10                      # in this school system, a grade of 10 or more (out of 20) is a pass

MODE_FULL = "With G1 / G2 (accurate)"
MODE_EARLY = "Early prediction (no G1 / G2)"
MODE_KEY = {MODE_FULL: "full", MODE_EARLY: "early"}   # name in app_info.json

st.set_page_config(page_title="Student Grade Predictor", page_icon="🎓", layout="centered")

# ---------------------------------------------------------------- look & feel
st.markdown("""
<style>
.result {background:#EEF3F2; border-left:8px solid #D9611E; border-radius:12px; padding:18px 24px; margin:14px 0 6px 0;}
.result .label {color:#5F7470; font-size:0.95rem;}
.result .big {color:#0F4C5C; font-size:3.2rem; font-weight:700; line-height:1.1;}
.result .big span {color:#5F7470; font-size:1.3rem; font-weight:400;}
.badge {display:inline-block; margin-top:8px; padding:5px 16px; border-radius:20px; color:#fff; font-weight:700;}
.badge.pass {background:#1B7F5C;}
.badge.fail {background:#C0392B;}
div.stButton > button {width:100%; padding:0.6rem 1rem; font-size:1.1rem; font-weight:600;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- 1. load saved models (once)
@st.cache_resource
def load_models():
    info = json.loads((HERE / "app_info.json").read_text())
    models = {mode: joblib.load(HERE / info[key]["file"]) for mode, key in MODE_KEY.items()}
    return info, models


info, models = load_models()
defaults = info["defaults"]         # starting value of every input = a "typical student"
options = info["options"]           # dropdown choices for text columns

# nicer names for some dropdown values (everything else is shown as it is)
NICE = {"GP": "GP - Gabriel Pereira", "MS": "MS - Mousinho da Silveira", "F": "Female", "M": "Male",
        "U": "Urban", "R": "Rural", "GT3": "More than 3 people", "LE3": "3 people or fewer",
        "T": "Living together", "A": "Living apart"}


def pretty(value):
    return NICE.get(value, value.replace("_", " "))


inputs = {}                          # here we collect everything the user enters


def number(label, key, low, high, help=None):
    inputs[key] = st.number_input(label, min_value=low, max_value=high, value=defaults[key], step=1, help=help)


def scale(label, key, low, high, help=None):
    inputs[key] = st.slider(label, min_value=low, max_value=high, value=defaults[key], help=help)


def choice(label, key):
    inputs[key] = st.selectbox(label, options[key], index=options[key].index(defaults[key]), format_func=pretty)


def yes_no(label, key):
    inputs[key] = st.selectbox(label, ["no", "yes"], index=["no", "yes"].index(defaults[key]))


# ---------------------------------------------------------------- 2. title and mode
st.title("🎓 Student Grade Predictor")
st.write("Predicts the **final grade (G3, from 0 to 20)** of a secondary-school student in a Portuguese "
         "language course, using school, family and lifestyle information. "
         "Model: Linear Regression, trained on 649 real students.")

mode = st.radio("Prediction mode", [MODE_FULL, MODE_EARLY], horizontal=True)
if mode == MODE_FULL:
    st.caption("Uses the grades of the first and second period (G1, G2). This is the most accurate mode.")
else:
    st.info("This mode does not use G1 and G2, so it can be used at the start of the course. "
            "It is much less accurate. Use it only as a rough guide.")

# ---------------------------------------------------------------- 3. inputs
st.subheader("Student information")
left, right = st.columns(2)
with left:
    if mode == MODE_FULL:
        number("G1 - first period grade (0-20)", "G1", 0, 20)
        number("G2 - second period grade (0-20)", "G2", 0, 20)
    scale("Past class failures", "failures", 0, 3, help="0 = none, 3 = three or more")
with right:
    scale("Weekly study time", "studytime", 1, 4, help="1 = under 2 h, 2 = 2-5 h, 3 = 5-10 h, 4 = over 10 h")
    number("School absences", "absences", 0, 32, help="The training data has 0 to 32 absences")
    yes_no("Wants higher education", "higher")

with st.expander("More details (optional - a typical student is pre-filled)"):
    a, b = st.columns(2)
    with a:
        choice("School", "school")
        choice("Sex", "sex")
        scale("Age", "age", 15, 22)
        choice("Home address", "address")
        choice("Family size", "famsize")
        choice("Parents' status", "Pstatus")
        scale("Mother's education", "Medu", 0, 4, help="0 = none, 1 = primary, 2 = lower secondary, 3 = secondary, 4 = higher")
        scale("Father's education", "Fedu", 0, 4, help="0 = none, 1 = primary, 2 = lower secondary, 3 = secondary, 4 = higher")
        choice("Mother's job", "Mjob")
        choice("Father's job", "Fjob")
        choice("Reason for choosing this school", "reason")
        choice("Guardian", "guardian")
        scale("Travel time to school", "traveltime", 1, 4, help="1 = under 15 min, 4 = over 1 hour")
    with b:
        yes_no("Extra educational support from school", "schoolsup")
        yes_no("Family educational support", "famsup")
        yes_no("Extra paid classes", "paid")
        yes_no("Extracurricular activities", "activities")
        yes_no("Attended nursery school", "nursery")
        yes_no("Internet at home", "internet")
        yes_no("In a romantic relationship", "romantic")
        scale("Family relationship quality", "famrel", 1, 5, help="1 = very bad, 5 = excellent")
        scale("Free time after school", "freetime", 1, 5, help="1 = very low, 5 = very high")
        scale("Going out with friends", "goout", 1, 5, help="1 = very low, 5 = very high")
        scale("Alcohol on weekdays", "Dalc", 1, 5, help="1 = very low, 5 = very high")
        scale("Alcohol on weekends", "Walc", 1, 5, help="1 = very low, 5 = very high")
        scale("Current health", "health", 1, 5, help="1 = very bad, 5 = very good")

# ---------------------------------------------------------------- 4. predict
if st.button("Predict final grade", type="primary"):
    model_info = info[MODE_KEY[mode]]
    student = pd.DataFrame([inputs])                                     # the user's values: 1 row
    row = build_features(student, model_info["columns"])                 # same preparation as in training
    grade = float(models[mode].predict(row)[0])                          # the saved model predicts
    grade = round(min(max(grade, 0.0), 20.0), 1)                         # a grade must be between 0 and 20

    passed = grade >= PASS_MARK
    badge = '<div class="badge pass">✓ Likely PASS</div>' if passed else '<div class="badge fail">✗ Likely FAIL</div>'
    st.markdown(f'<div class="result"><div class="label">Predicted final grade (G3)</div>'
                f'<div class="big">{grade:.1f}<span> / 20</span></div>{badge}</div>', unsafe_allow_html=True)
    st.progress(grade / 20)

    typical_error = model_info["mae"]
    st.caption(f"Typical error of this mode: about ±{typical_error:.1f} points "
               f"(average error on {info['n_test']} test students). Pass mark: {PASS_MARK}.")
    if abs(grade - PASS_MARK) <= typical_error:
        st.info("The prediction is close to the pass mark, so the Pass / Fail label may easily be wrong.")
    if mode == MODE_EARLY:
        st.warning("Early mode explains only about 19% of the differences between students (R² = 0.19).")

# ---------------------------------------------------------------- 5. about the model
with st.expander("About the model"):
    full, early = info["full"], info["early"]
    st.markdown(f"""
**Data:** UCI Student Performance data (Portuguese course), {info['n_students']} students, 80% for training and 20% for testing.

**Model:** Linear Regression. Numbers are scaled, text columns are converted to 0/1 columns.

| Mode | Test RMSE | Test MAE | R² |
|---|---|---|---|
| With G1 / G2 | {full['rmse']:.2f} | {full['mae']:.2f} | {full['r2']:.2f} |
| Early (no G1 / G2) | {early['rmse']:.2f} | {early['mae']:.2f} | {early['r2']:.2f} |

**Does well:** with G1 and G2 the prediction is usually within about 1 point.

**Limitations:** students with a final grade of 0 are very hard to predict, and without G1 and G2 the model is weak.
This is a student project, not a tool for real decisions about people.
""")

st.caption("Team Gradient Decent · Project 13 · Introduction to Machine Learning, KBTU · "
           "Data: Cortez & Silva (2008), UCI Machine Learning Repository")
