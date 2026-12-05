"""Module 3: train the era classifier on MERT embeddings and evaluate it on unseen artists.

Datasets (artist-level train/val/test from work/era/<ds>_era.csv):
  m4a  Music4All, 5 classes 60s70s / 80s / 90s / 2000s / 2010s   (main model, if mert_m4a.npz exists)
  fma  FMA, 3 classes pre2000 / 2000s / 2010s                      (always; also the cross-dataset test)
Models per dataset:
  probe   logistic regression on one MERT layer (layer chosen on val)
  mlp     1-hidden-layer MLP on that layer
  prod    logistic regression on hand-crafted production features only (LTAS, roll-off, width, LUFS,
          crest, noise) -- does the era signal reduce to recording quality?
  chance  1 / n_classes
Cross-dataset: the Music4All model's predictions are folded to 3 classes (60s70s/80s/90s -> pre2000)
and scored on all FMA clips (different source, never seen in training).
The best Music4All model (else FMA) is applied to the RRI segments -> work/m3/era_probs.csv.

Usage (mir env): python scripts/m3_era.py          (train + apply)
                 python scripts/m3_era.py apply    (apply the saved model to new RRI segments only)
"""
import json, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

ORDER = {"fma": ["pre2000", "2000s", "2010s"], "m4a": ["60s70s", "80s", "90s", "2000s", "2010s"]}
COL = {"fma": "track_id", "m4a": "id"}
YEAR = {"fma": [1990, 2005, 2015], "m4a": [1972, 1985, 1995, 2005, 2015]}
FOLD = np.array([0, 0, 0, 1, 2])           # m4a class -> fma class


def load(ds):
    meta = pd.read_csv(f"work/era/{ds}_era.csv").set_index(COL[ds])
    Z = np.load(f"work/era/mert_{ds}.npz")
    ids = Z[COL[ds]]
    y = meta.loc[ids, "era"].map(ORDER[ds].index).values
    return Z["X"], y, meta.loc[ids, "split"].values, ids


def probe():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced"))


def within1(y, p):
    return float(np.mean(np.abs(y - p) <= 1))


def train(ds):
    X, y, sp, ids = load(ds)
    tr, va, te = sp == "train", sp == "val", sp == "test"
    val = {L: balanced_accuracy_score(y[va], probe().fit(X[tr, L], y[tr]).predict(X[va, L])) for L in range(X.shape[1])}
    L = max(val, key=val.get)
    models = {"probe": probe().fit(X[tr | va, L], y[tr | va]),
              "mlp": make_pipeline(StandardScaler(), MLPClassifier((256,), alpha=1e-2, early_stopping=True, max_iter=500,
                                                                   random_state=0)).fit(X[tr | va, L], y[tr | va])}
    out = dict(n={s: int((sp == s).sum()) for s in ["train", "val", "test"]}, layer=L,
               val_per_layer={k: round(v, 3) for k, v in val.items()}, chance=1 / len(ORDER[ds]))
    for n, m in models.items():
        p = m.predict(X[te, L])
        out[n] = dict(bal_acc=balanced_accuracy_score(y[te], p), within1=within1(y[te], p),
                      confusion=confusion_matrix(y[te], p).tolist())
    pf = Path(f"work/era/prod_{ds}.csv")
    if pf.exists():
        P = pd.read_csv(pf)
        cols = [c for c in P.columns if c.startswith("ltas_")] + ["rolloff", "width", "lufs", "crest", "noise"]
        P = P.replace([np.inf, -np.inf], np.nan).dropna(subset=cols)      # silent clips: LUFS = -inf
        qy = P.era.map(ORDER[ds].index).values
        qtr, qte = P.split.isin(["train", "val"]).values, (P.split == "test").values
        p = probe().fit(P[cols].values[qtr], qy[qtr]).predict(P[cols].values[qte])
        out["prod"] = dict(bal_acc=balanced_accuracy_score(qy[qte], p), within1=within1(qy[qte], p),
                           confusion=confusion_matrix(qy[qte], p).tolist())
    best = max(models, key=lambda n: out[n]["bal_acc"])
    out["best"] = best
    clf = models[best]; clf.layer = L; clf.ds = ds
    return out, clf


def apply_all(clf, main):
    """Era probabilities for every RRI segment set that has MERT embeddings (bench and D3)."""
    for W in [Path("work/m3"), Path("work/m3_d3")]:
        if not (W / "mert_rri.npz").exists():
            continue
        R = np.load(W / "mert_rri.npz")
        pr = clf.predict_proba(R["X"][:, clf.layer])
        E = pd.DataFrame(pr, columns=ORDER[main]); E.insert(0, "key", R["key"])
        E["exp_year"] = pr @ np.array(YEAR[main])
        E.to_csv(W / "era_probs.csv", index=False)
        E[["s", "m", "c"]] = E.key.str.split("|", expand=True)
        print(W, f"era model = {main}\n", E.groupby("m")[ORDER[main] + ["exp_year"]].mean().round(2).to_string())


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "apply":     # reuse the saved model
    c = pickle.load(open("work/era/era_clf.pkl", "rb"))
    apply_all(c, c.ds)
    sys.exit()

res, clfs = {}, {}
for ds in ["fma", "m4a"]:
    if Path(f"work/era/mert_{ds}.npz").exists():
        res[ds], clfs[ds] = train(ds)
        print(ds, json.dumps({k: v for k, v in res[ds].items() if k != "val_per_layer"}, default=float))

if "m4a" in clfs and "fma" in clfs:          # cross-dataset: Music4All model on FMA
    X, y, sp, _ = load("fma")
    c = clfs["m4a"]
    p = FOLD[c.predict(X[:, c.layer])]
    res["m4a_on_fma"] = dict(n=len(y), bal_acc=balanced_accuracy_score(y, p), confusion=confusion_matrix(y, p).tolist())
    print("m4a -> fma", res["m4a_on_fma"])
for f, ds in [("work/era/clap_zeroshot.json", "clap_zeroshot_fma")]:
    if Path(f).exists():
        res[ds] = json.load(open(f))
json.dump(res, open("work/era/era_clf_results.json", "w"), indent=1, default=float)

main = "m4a" if "m4a" in clfs else "fma"
clf = clfs[main]
pickle.dump(clf, open("work/era/era_clf.pkl", "wb"))
apply_all(clf, main)
