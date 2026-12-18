import numpy as np
import pandas as pd
import warnings
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, MaxAbsScaler, MinMaxScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, recall_score, precision_score

warnings.filterwarnings("ignore")

df = pd.read_csv("Epileptic Seizure Recognition.csv")
if "Unnamed" in df.columns:
    df = df.drop(columns="Unnamed")
X = df[[f"X{i}" for i in range(1, 179)]].values.astype(float)
y = (df["y"].values == 1).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

configs = {
    "None (baseline)": None,
    "StandardScaler (colonly)": StandardScaler(),
    "MaxAbsScaler (colonly)": MaxAbsScaler(),
    "Equilibration (colonly)": MaxAbsScaler(),
    "Normalisation [-1,1] (colonly)": MinMaxScaler(feature_range=(-1, 1)),
}

rows = []
for name, scaler in configs.items():
    f1s, recs, precs = [], [], []
    for tr, va in cv.split(X_train, y_train):
        steps = [] if scaler is None else [("scaler", scaler)]
        model = make_pipeline(*[s for _, s in steps], MLPClassifier(
            hidden_layer_sizes=(100,), max_iter=500, random_state=42))
        model.fit(X_train[tr], y_train[tr])
        pred = model.predict(X_train[va])
        f1s.append(f1_score(y_train[va], pred))
        recs.append(recall_score(y_train[va], pred))
        precs.append(precision_score(y_train[va], pred, zero_division=0))
    rows.append({"config": name,
                 "cv_f1_mean": round(np.mean(f1s), 3),
                 "cv_f1_sd": round(np.std(f1s), 3),
                 "cv_recall": round(np.mean(recs), 3),
                 "cv_precision": round(np.mean(precs), 3)})
    print(f"{name:<32} F1 = {np.mean(f1s):.3f} ± {np.std(f1s):.3f} | "
          f"recall = {np.mean(recs):.3f} | precision = {np.mean(precs):.3f}", flush=True)

pd.DataFrame(rows).to_csv("mlp_cv_check.csv", index=False)
print("Saved mlp_cv_check.csv")
