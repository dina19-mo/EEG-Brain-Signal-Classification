import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import f1_score

# 1) Test-set numbers from the results file
r = pd.read_csv("uci_test_results.csv", keep_default_na=False)
m = r[r.model == "MLP (100)"]
base = m[m.config == "None (baseline)"].F1.iloc[0]
col = m[m.config.str.contains("colonly")]
best = col.loc[col.F1.idxmax()]
print(f"[Test] baseline F1 = {base:.3f}")
print(f"[Test] best column-only F1 = {best.F1:.3f} ({best.config})")
print(f"[Test] column-only F1: median = {col.F1.median():.3f}, min = {col.F1.min():.3f}, n = {len(col)}")

# 2) Cross-validation on the training set only (scaler refitted inside each fold)
df = pd.read_csv("Epileptic Seizure Recognition.csv")
if "Unnamed" in df.columns:
    df = df.drop(columns="Unnamed")
X = df[[f"X{i}" for i in range(1, 179)]].values.astype(float)
y = (df["y"].values == 1).astype(int)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def mlp():
    return MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=42)

def cv(scale, leaky=False):
    f1s = []
    if leaky:
        Z = scale().fit_transform(Xtr) if scale else Xtr
    for tr, va in skf.split(Xtr, ytr):
        if leaky:
            A, B = Z[tr], Z[va]
        elif scale:
            s = scale().fit(Xtr[tr]); A, B = s.transform(Xtr[tr]), s.transform(Xtr[va])
        else:
            A, B = Xtr[tr], Xtr[va]
        f1s.append(f1_score(ytr[va], mlp().fit(A, ytr[tr]).predict(B)))
    return np.mean(f1s), np.std(f1s)

mm = lambda: MinMaxScaler(feature_range=(-1, 1))
for name, sc, leaky in [("baseline (no scaling)", None, False),
                        ("Normalisation [-1,1] columns-only, scaler fitted per fold", mm, False),
                        ("Normalisation [-1,1] columns-only, LEAKY (fitted on all train)", mm, True)]:
    mu, sd = cv(sc, leaky)
    print(f"[CV] {name}: F1 = {mu:.3f} ± {sd:.3f}")

print("\nIf the per-fold CV gain is close to the leaky CV value, leakage is not explaining the result.")
