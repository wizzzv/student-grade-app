# 🎓 Student Grade Predictor

Streamlit web app that predicts the final grade (G3, 0–20) of a secondary-school student
and shows a Pass / Fail label (pass mark: 10).
Project 13, team **Gradient Decent**, Introduction to Machine Learning, KBTU.

**Live app:** [_Streamlit link_](https://student-grade-predictor-app.streamlit.app/)

## What the app does
- Two modes (switch at the top):
  - **With G1 / G2 (accurate):** Linear Regression, test RMSE 1.21, MAE 0.77, R² 0.85.
  - **Early prediction (no G1 / G2):** Linear Regression, test RMSE 2.82, MAE 2.12, R² 0.19.
- The user enters student information and presses **Predict final grade**.
- The app loads the saved models. It never trains anything.

## Files
| File | Purpose |
|---|---|
| `app.py` | The web app (screen, inputs, Predict button, result) |
| `features.py` | Data preparation, shared by training and the app |
| `model_with_g1g2.joblib`, `model_early.joblib` | The two saved models (scaler + Linear Regression) |
| `app_info.json` | Column lists, typical starting values, dropdown options, test metrics |
| `train_model.py` | Re-creates the model files from `student-por.csv` (not needed to run the app) |
| `check_predictions.py` | Checks that the app gives the same predictions as the notebook |
| `requirements.txt` | Libraries for Streamlit Cloud |
| `student-por.csv` | UCI Student Performance data (Portuguese course) |

## Run on your computer (this is also the exam backup)
```
python -m venv venv
venv\Scripts\activate            # Windows      (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```
If `pip` cannot install the exact versions in `requirements.txt` (for example, old Python), install the
latest ones (`pip install streamlit pandas scikit-learn joblib`) and run `python train_model.py` once.
It re-creates the model files with your versions. Then use the same versions in `requirements.txt`.

## Deploy on Streamlit Community Cloud
1. Put all files of this folder in a **public** GitHub repository.
2. Open share.streamlit.io, sign in with GitHub, press **Create app**.
3. Choose the repository, branch `main`, main file `app.py`.
4. In *Advanced settings* choose Python 3.12 or 3.13, then **Deploy**.
5. Open the link on a phone (no login must be needed) and test both modes.

## Model
- We compared three models: Linear Regression, KNN and a Decision Tree.
  Linear Regression was the best (test RMSE 1.207, vs 1.389 for the Decision Tree and 1.592 for KNN).
- Each saved model is a scikit-learn Pipeline: StandardScaler + Linear Regression.
- Data split: 80/20, random_state=42 (519 train / 130 test students).

| Model | Features | RMSE | MAE | R² |
|---|---|---|---|---|
| With G1 / G2 | 39 | 1.207 | 0.766 | 0.851 |
| Early (no G1 / G2) | 37 | 2.818 | 2.123 | 0.186 |

`check_predictions.py` confirms the app gives the same predictions as the notebook (difference < 1e-14).

## Data
Cortez, P. and Silva, A. (2008). Using data mining to predict secondary school student performance.
UCI Machine Learning Repository, *Student Performance* data set.
