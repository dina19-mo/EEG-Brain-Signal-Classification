"""
UCI Epileptic Seizure Recognition: scaling techniques experiment.

Run from the folder that contains "Epileptic Seizure Recognition.csv".
Requires: numpy, pandas, scikit-learn, matplotlib.
"""
import warnings
warnings.filterwarnings("ignore")

# # EEG Seizure Detection: Scaling Techniques on the UCI Dataset
#
# This notebook reproduces the main UCI experiment.
#
# - **Dataset:** UCI Epileptic Seizure Recognition (Bonn-derived). 11,500 segments, 178 features each. Seizure = class 1 (20%).
# - **Split:** stratified 80/20, `random_state=42` → 9,200 train / 2,300 test.
# - **Rule:** every scaler is **fitted on the training set only** and then applied to the test set.
# - **Models:** SVM (RBF, balanced), k-NN (k=5), MLP (100 hidden neurons), Logistic Regression.
# - **Scalers:** 4 standard sklearn scalers (column-wise) + 10 lecture techniques, each in four modes: *row only*, *column only*, *rows then columns*, *columns then rows*.
#
# Place `Epileptic Seizure Recognition.csv` in the same folder as this notebook.

# ## 1. Imports and data

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score, precision_score, roc_auc_score, accuracy_score

df = pd.read_csv("Epileptic Seizure Recognition.csv")
if "Unnamed" in df.columns:
    df = df.drop(columns="Unnamed")

feature_cols = [f"X{i}" for i in range(1, 179)]
X = df[feature_cols].values.astype(float)
y = (df["y"].values == 1).astype(int)     # seizure = 1, non-seizure = 0

print("Shape:", X.shape)
print("Seizure share:", round(y.mean(), 3))
print("Missing values:", int(df.isna().sum().sum()))
print(print("Duplicate rows:", int(df.duplicated().sum())))

# ## 2. Train / test split
#
# Stratified 80/20 split with `random_state=42`. The test set is never used to fit any scaler or model.

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

print("Train:", X_train.shape, "seizures:", y_train.sum())
print(print("Test: ", X_test.shape,  "seizures:", y_test.sum()))

# ## 3. Lecture scaling techniques (row-wise and column-wise)
#
# Each technique divides values by a statistic. Row-wise (rowcol) computes the factor per segment first, then per column. Column-only (colonly) computes one factor per time point across all segments.

def factor_vector(M, method):
    """One scaling factor per row of M, computed from that row's nonzero absolute values."""
    f = np.ones(M.shape[0])
    for i, row in enumerate(M):
        v = np.abs(row[row != 0])
        if v.size == 0:
            continue
        if method == "equilibration":
            f[i] = 1.0 / v.max()
        elif method == "arithmetic":
            f[i] = v.size / v.sum()
        elif method == "geometric":
            f[i] = 1.0 / np.sqrt(v.max() * v.min())
        elif method == "debuchet1":
            f[i] = np.sqrt(np.sum(1.0 / v) / v.sum())
        elif method == "debuchet2":
            f[i] = (np.sum((1.0 / v) ** 2) / np.sum(v ** 2)) ** 0.25
        elif method == "lp1":
            f[i] = 1.0 / np.median(v)
        elif method == "lp2":
            f[i] = 1.0 / np.exp(np.mean(np.log(v)))
        else:
            raise ValueError(method)
    return f

def row_pass(M, method):
    r = factor_vector(M, method)
    return M * r[:, None]

def ibm_fit(A, eps=10.0, max_passes=4):
    """IBM MPSX: up to 4 geometric passes (stop when the criterion < eps), then one equilibration pass."""
    X_ = A.copy()
    stages = []
    for _ in range(max_passes):
        XR = row_pass(X_, "geometric")
        s = factor_vector(XR.T, "geometric")
        X_ = XR * s
        stages.append(("geometric", s))
        nnz = np.count_nonzero(X_)
        crit = (np.sum(X_ ** 2) - np.sum(np.abs(X_)) ** 2 / nnz) / nnz
        if crit < eps:
            break
    XR = row_pass(X_, "equilibration")
    s = factor_vector(XR.T, "equilibration")
    stages.append(("equilibration", s))
    return stages

def ibm_transform(A, stages):
    X_ = A.copy()
    for method, s in stages:
        X_ = row_pass(X_, method) * s
    return X_

def fit_rowcol(A, method):
    """Fit on training data. Returns the parameters needed to transform test data."""
    if method in ("norm01", "norm11"):
        lo, hi = (0.0, 1.0) if method == "norm01" else (-1.0, 1.0)
        XR = norm_rows(A, lo, hi)
        mn, mx = XR.min(axis=0), XR.max(axis=0)
        return ("norm", mn, mx, lo, hi)
    if method == "ibm":
        return ("ibm", ibm_fit(A))
    XR = row_pass(A, method)
    s = factor_vector(XR.T, method)
    return ("factor", method, s)

def norm_rows(A, lo, hi):
    mn = A.min(axis=1, keepdims=True); mx = A.max(axis=1, keepdims=True)
    rng = np.where(mx - mn == 0, 1.0, mx - mn)
    return (A - mn) / rng * (hi - lo) + lo

def transform_rowcol(A, params):
    kind = params[0]
    if kind == "norm":
        _, mn, mx, lo, hi = params
        XR = norm_rows(A, lo, hi)
        rng = np.where(mx - mn == 0, 1.0, mx - mn)
        return (XR - mn) / rng * (hi - lo) + lo
    if kind == "ibm":
        return ibm_transform(A, params[1])
    _, method, s = params
    return row_pass(A, method) * s

# ## 4. Column-only techniques
#
# Column-only applies one factor per time point (column), computed from the training data. Note the equivalences: Equilibration column-only is identical to `MaxAbsScaler`, and Normalisation [0,1] column-only is identical to `MinMaxScaler`.

def fit_colonly(A, method):
    if method in ("norm01", "norm11"):
        lo, hi = (0.0, 1.0) if method == "norm01" else (-1.0, 1.0)
        return ("norm", A.min(0), A.max(0), lo, hi)
    if method == "ibm":
        X_ = A.copy(); stages = []
        for _ in range(4):
            s = factor_vector(X_.T, "geometric"); X_ = X_ * s; stages.append(s)
            nnz = np.count_nonzero(X_)
            if (np.sum(X_ ** 2) - np.sum(np.abs(X_)) ** 2 / nnz) / nnz < 10:
                break
        s = factor_vector(X_.T, "equilibration"); stages.append(s)
        return ("ibm", stages)
    return ("factor", factor_vector(A.T, method))

def transform_colonly(A, params):
    kind = params[0]
    if kind == "norm":
        _, mn, mx, lo, hi = params
        rng = np.where(mx - mn == 0, 1.0, mx - mn)
        return (A - mn) / rng * (hi - lo) + lo
    if kind == "ibm":
        X_ = A.copy()
        for s in params[1]:
            X_ = X_ * s
        return X_
    return A * params[1]

# ## 4b. Row-only and columns-then-rows
#
# Four modes are now tested for each lecture technique:
#
# - **rowonly:** each segment is scaled by its own statistic. No column step, so nothing is fitted.
# - **colonly:** one factor per time point, fitted on the training data.
# - **rowcol (rows then columns):** row factors first, then column factors fitted on the training data.
# - **colrow (columns then rows):** column factors fitted on the training data first, then row factors per segment.

def row_op(M, method):
    """Stateless row-wise scaling (one factor per segment)."""
    if method in ("norm01", "norm11"):
        lo, hi = (0.0, 1.0) if method == "norm01" else (-1.0, 1.0)
        return norm_rows(M, lo, hi)
    if method == "ibm":
        X_ = M.copy()
        for _ in range(4):
            X_ = row_pass(X_, "geometric")
            nnz = np.count_nonzero(X_)
            if (np.sum(X_ ** 2) - np.sum(np.abs(X_)) ** 2 / nnz) / nnz < 10:
                break
        return row_pass(X_, "equilibration")
    return row_pass(M, method)

def transform_rowonly(A, method):
    return row_op(A, method)

def transform_colrow(A, params, method):
    return row_op(transform_colonly(A, params), method)

# ## 5. Build every configuration
#
# Each configuration is a function that is fitted on `X_train` and applied to both sets. Standard sklearn scalers are included for comparison.

LECTURE = {
    "Normalisation [0,1]": "norm01",
    "Normalisation [-1,1]": "norm11",
    "Equilibration": "equilibration",
    "Arithmetic mean": "arithmetic",
    "Geometric mean": "geometric",
    "de Buchet p=1": "debuchet1",
    "de Buchet p=2": "debuchet2",
    "IBM MPSX": "ibm",
    "Lp-norm p=1": "lp1",
    "Lp-norm p=2": "lp2",
}
STANDARD = {
    "StandardScaler": StandardScaler,
    "MinMaxScaler": MinMaxScaler,
    "RobustScaler": RobustScaler,
    "MaxAbsScaler": MaxAbsScaler,
}

def make_transformers():
    """Return {config name: (Xtr_scaled, Xte_scaled)} for every configuration plus the baseline."""
    out = {"None (baseline)": (X_train, X_test)}
    for name, sc in STANDARD.items():
        s = sc().fit(X_train)
        out[f"{name} (colonly)"] = (s.transform(X_train), s.transform(X_test))
    for name, key in LECTURE.items():
        # rows then columns
        p = fit_rowcol(X_train, key)
        out[f"{name} (rowcol)"] = (transform_rowcol(X_train, p), transform_rowcol(X_test, p))
        # columns only
        p = fit_colonly(X_train, key)
        out[f"{name} (colonly)"] = (transform_colonly(X_train, p), transform_colonly(X_test, p))
        # rows only (stateless)
        out[f"{name} (rowonly)"] = (transform_rowonly(X_train, key), transform_rowonly(X_test, key))
        # columns then rows
        pc = fit_colonly(X_train, key)
        out[f"{name} (colrow)"] = (transform_colrow(X_train, pc, key), transform_colrow(X_test, pc, key))
    return out

configs = make_transformers()
print(print("Configurations:", len(configs)))

# ## 6. Models and evaluation
#
# Settings used in the study:
#
# - **SVM:** RBF kernel, C=1, gamma='scale', `class_weight='balanced'`
# - **k-NN:** k=5 (no class weight option)
# - **MLP:** one hidden layer with 100 neurons, `max_iter=500`, `random_state=42`
# - **Logistic Regression:** `max_iter=1000`, no class weight in the all-technique comparison
#
# The primary metric is F1 on the test set. AUC is also reported.

def models():
    return {
        "SVM (balanced)": SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced"),
        "k-NN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "MLP (100)": MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000),
    }

def evaluate(model, Xtr, Xte):
    t_start = time.process_time()
    model.fit(Xtr, y_train)
    cpu_time = time.process_time() - t_start

    train_pred = model.predict(Xtr)
    pred = model.predict(Xte)
    if hasattr(model, "decision_function"):
        score = model.decision_function(Xte)
    else:
        score = model.predict_proba(Xte)[:, 1]

    test_f1 = f1_score(y_test, pred)
    train_f1 = f1_score(y_train, train_pred)
    return {
        "F1": test_f1,
        "Recall": recall_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "AUC": roc_auc_score(y_test, score),
        "Accuracy": accuracy_score(y_test, pred),
        "Train_F1": train_f1,
        "Overfit_Gap": train_f1 - test_f1,
        "CPU_Time": cpu_time,
    }

results = []
for idx, (cfg_name, (Xtr, Xte)) in enumerate(configs.items(), 1):
    for m_name, m in models().items():
        r = evaluate(m, Xtr, Xte)
        results.append({"config": cfg_name, "model": m_name, **r})
    print(f"[{idx}/{len(configs)}] {cfg_name}", flush=True)

res = pd.DataFrame(results)
print(len(res), "rows")
print(res.head())

# ## 7. Comparison tables

f1_table = res.pivot(index="config", columns="model", values="F1").round(3)
print(f1_table)

best = res.loc[res.groupby("model")["F1"].idxmax(), ["model", "config", "F1", "Recall", "Precision"]]
print("Best configuration per model (test F1):")
print(best.round(3))

res.to_csv("uci_test_results.csv", index=False)
print(print("Saved uci_test_results.csv"))

# ## 8. Amplitude check
#
# The central finding: row-wise scaling erases the seizure/normal amplitude gap, column-wise scaling keeps it. The spread ratio below is std(seizure segment) ÷ std(non-seizure segment) for one typical pair of **test** segments, using each configuration's fitted parameters.

peak = np.abs(X_test).max(1)
si = np.where(y_test == 1)[0]; ni = np.where(y_test == 0)[0]
s_i = si[np.argsort(peak[si])[len(si) // 2]]
n_i = ni[np.argsort(peak[ni])[len(ni) // 2]]

rows = []
for name, (_, Xte_c) in configs.items():
    ss, sn = Xte_c[s_i].std(), Xte_c[n_i].std()
    rows.append((name, ss / sn if sn > 0 else np.nan))
spread = pd.DataFrame(rows, columns=["config", "spread_ratio"]).round(3)
print(spread)

# Plot one seizure and one non-seizure test segment: raw, after row+column Equilibration, and after column-only Equilibration.

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
panels = [
    ("Raw", X_test),
    ("Equilibration (rowcol)", configs["Equilibration (rowcol)"][1]),
    ("Equilibration (colonly)", configs["Equilibration (colonly)"][1]),
]
for ax, (title, M) in zip(axes, panels):
    ax.plot(M[s_i], color="tab:red", label="Seizure")
    ax.plot(M[n_i], color="tab:blue", label="Non-seizure")
    ax.set_title(title); ax.set_xlabel("time point"); ax.legend()
plt.tight_layout()
print(plt.savefig("uci_amplitude_check.png", dpi=110, bbox_inches="tight"))

# ## Notes
#
# - The scalers here are fitted on the **full training set** (`X_train`) only. The test set is transformed with those parameters and never used for fitting.
# - The amplitude plot in Section 8 uses the full dataset for display only. The F1 numbers come from the held-out test set.
# - Results in `uci_test_results.csv` should be close to the study's test-set tables. Small differences can come from the MLP solver and library versions.

# ## 9. Verification of the Logistic Regression result (columns then rows, Normalisation)
#
# Logistic Regression reaches AUC about 0.986 with columns-then-rows Normalisation, which contradicts the earlier finding that LR stays near chance. This section checks that the result is not caused by leakage, a bug, or the split.
#
# Checks:
# 1. Output range sanity.
# 2. Test-set score when the scaler is fitted on the training data only.
# 3. 5-fold cross-validation on the training data only, with the scaler refitted inside each fold.
# 4. Label-permutation null (20 shuffles of the training labels).
# 5. Ablation: raw data and column min-max alone.
# 6. Ablation: column min-max then row min-max, versus row min-max alone.

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

class ColRowNorm(BaseEstimator, TransformerMixin):
    """Column min-max fitted on training data, then per-row min-max (row step is stateless)."""
    def fit(self, A, y=None):
        self.mn_ = A.min(0); self.mx_ = A.max(0)
        return self
    def transform(self, A):
        rng = np.where(self.mx_ - self.mn_ == 0, 1.0, self.mx_ - self.mn_)
        C = (A - self.mn_) / rng
        rmn = C.min(1, keepdims=True); rmx = C.max(1, keepdims=True)
        rr = np.where(rmx - rmn == 0, 1.0, rmx - rmn)
        return (C - rmn) / rr

def lr_model():
    return LogisticRegression(max_iter=2000)

def rown(A):
    mn = A.min(1, keepdims=True); mx = A.max(1, keepdims=True)
    r = np.where(mx - mn == 0, 1, mx - mn)
    return (A - mn) / r

print("=== 1. Output range (training data) ===")
T = ColRowNorm().fit(X_train).transform(X_train)
print("min over all values:", round(T.min(), 3), " max over all values:", round(T.max(), 3))
print(print("every row min = 0:", np.allclose(T.min(1), 0), "| every row max = 1:", np.allclose(T.max(1), 1)))

print("=== 2. Held-out test, scaler fitted on training data only ===")
t = ColRowNorm().fit(X_train)
m = lr_model().fit(t.transform(X_train), y_train)
s = m.decision_function(t.transform(X_test))
print(print(f"Test AUC = {roc_auc_score(y_test, s):.3f}   Test F1 = {f1_score(y_test, m.predict(t.transform(X_test))):.3f}"))

print("=== 3. 5-fold CV on the training data only (scaler refitted inside each fold) ===")
pipe = make_pipeline(ColRowNorm(), lr_model())
cv = StratifiedKFold(5, shuffle=True, random_state=42)
print("CV AUC per fold:", np.round(cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc"), 3))
print(print("CV F1  per fold:", np.round(cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1"), 3)))

print("=== 4. Label-permutation null: 20 shuffles of the training labels ===")
rng = np.random.default_rng(1)
Ttr, Tte = t.transform(X_train), t.transform(X_test)
null_aucs = []
for _ in range(20):
    yp = rng.permutation(y_train)
    mp = lr_model().fit(Ttr, yp)
    null_aucs.append(roc_auc_score(y_test, mp.decision_function(Tte)))
null_aucs = np.array(null_aucs)
print(f"Null AUC: mean {null_aucs.mean():.3f}, sd {null_aucs.std():.3f}, min {null_aucs.min():.3f}, max {null_aucs.max():.3f}")
print(print("Note: a single permutation can be far from 0.5 (the features are strongly correlated). Use the distribution."))

print("=== 5. Ablation: raw data and column min-max alone ===")
from sklearn.preprocessing import MinMaxScaler
mm = MinMaxScaler().fit(X_train)
for name, a_tr, a_te in [("raw", X_train, X_test),
                         ("column min-max only", mm.transform(X_train), mm.transform(X_test))]:
    mdl = lr_model().fit(a_tr, y_train)
    print(f"{name:<22} Test AUC = {roc_auc_score(y_test, mdl.decision_function(a_te)):.3f}")

print("=== 6. Ablation: row min-max alone versus column min-max then row min-max ===")
mm = MinMaxScaler().fit(X_train)
C_tr, C_te = mm.transform(X_train), mm.transform(X_test)
m_cr = lr_model().fit(rown(C_tr), y_train)
print(f"column min-max then row min-max: Test AUC = {roc_auc_score(y_test, m_cr.decision_function(rown(C_te))):.3f}")
m_r = lr_model().fit(rown(X_train), y_train)
print(print(f"row min-max only:                Test AUC = {roc_auc_score(y_test, m_r.decision_function(rown(X_test))):.3f}"))

# ### Note: limitation of the random split (UCI)
#
# The UCI dataset contains many 1-second segments that come from the same recordings. The 80/20 split used here is random, so segments from the same recording can appear in both training and test sets. This can inflate the reported performance, especially for models that pick up recording-specific patterns. The dataset does not include patient identifiers, so a patient-level split cannot be done on UCI. Results from the UCI experiment should be read with this limitation in mind, and the external validation on the Siena dataset (which has patient IDs and a leave-one-patient-out design) is the stronger test of generalisation.
