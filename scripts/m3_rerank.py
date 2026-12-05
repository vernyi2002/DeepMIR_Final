"""Module 3 as a fix: best-of-N reranking that keeps B's harmony but not B's era (no training).

Each D3 song has several repaint candidates (M1 x 5 seeds; H1/H2/H4 x 5 seeds hear 1/2/4 bars of B). We pick one
per song with a score built from Module 3's own measurements, then check that the pick is better than a random
candidate on measurements the score never saw.

Per candidate (A0 = mean over the 5 M0 seeds of that song, same denominator floor as scripts/m3_rri.py):
    rri_x   = [d_x(A0,B) - d_x(A,B)] / max(d_x(A0,B), eps_x)
    shift   = year_ft(A) - year_ft(A0)          (< 0: A sounds older than the text-only generation)
Selection score (uses only key + chroma and the fine-tuned era model `ft`):
    score   = mean(rri_key, rri_chroma) - lam * max(0, -shift) / 10
Held-out evaluation (never used to pick):
    rri_progr  chord-progression reuse (composition, not in the score)
    rri_prod   mean of the 5 hand-made production RRIs (LTAS, roll-off, width, LUFS, crest; no MERT)
    shift_ft2  era shift by a second era model (trained with pitch/stretch augmentation, other seed)
    shift_lp   era shift by the linear probe on frozen MERT (M1 only; the probe was not run on H1-H4)
Baseline = the expected value of a random pick (pool mean); also "oracle" picks and a best-of-N curve.
Gains are per song (pick - pool mean), mean +- s.e.m. over songs, Wilcoxon signed-rank vs 0.

Usage (mir env): python scripts/m3_rerank.py            -> work/m3_d3/rerank*.{csv,json,png}
                 M3_CLEAN=1 python scripts/m3_rerank.py  -> clean 20-song set (suffix _clean)
"""
import itertools, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
sys.path.insert(0, "scripts")
from d3_gen import META, SONGS

W = Path("work/m3_d3")
CLEAN = os.environ.get("M3_CLEAN") == "1"
SUF = "_clean" if CLEAN else ""
COMP_SEL, PROD = ["key", "chroma"], ["ltas", "rolloff", "width", "lufs", "crest"]
POOLS = {"M1": ["M1"], "repaint": ["M1", "H1", "H2", "H4"]}
LAMS = [0, 0.5, 1, 2, 4]
LAM = 1                                                       # the reported setting

D = pd.read_csv(W / "rri_dist_ft.csv")
if CLEAN:                                                     # same rule as scripts/m3_tests.py
    def bad(k):
        info = json.load(open(f"work/chorus/{k}/B_info.json"))
        ly = Path(f"work/chorus/{k}/chorus_lyrics.txt")
        return (info.get("cut_fallback", False) or META[k].get("voiced", 1) < 0.2
                or (ly.exists() and not ly.read_text().strip()))
    DROP = [k for k in SONGS if Path(f"work/chorus/{k}/B_info.json").exists() and bad(k)]
    D = D[~D.song.isin(DROP)]
    print("clean run, dropped:", DROP)
yr = {n: pd.read_csv(W / f"era_probs{s}.csv").set_index("key").exp_year
      for n, s in [("ft", "_ft"), ("ft2", "_ft2"), ("lp", "")]}

# ---------- per-candidate RRI and era shift ---------------------------------------------------------
eps = {x: 0.1 * np.nanmedian(D[f"sh_{x}"]) for x in COMP_SEL + ["progr"] + PROD}
A0 = D[D.method == "M0"].groupby("song").mean(numeric_only=True)
C = D[D.method.isin(POOLS["repaint"])].copy()
for x in eps:
    b = C.song.map(A0[x])
    C[f"rri_{x}"] = (b - C[x]) / np.maximum(b, eps[x])
C["rri_sel"] = C[[f"rri_{x}" for x in COMP_SEL]].mean(1)
C["rri_prod"] = C[[f"rri_{x}" for x in PROD]].mean(1)
key = C.song + "|" + C.method + "|" + C.cand
for n, Y in yr.items():
    a0 = {k: np.nanmean([Y.get(f"{k}|M0|cand{c}", np.nan) for c in range(1, 6)]) for k in C.song.unique()}
    C[f"shift_{n}"] = key.map(Y).astype(float) - C.song.map(a0)
C["older"] = np.maximum(0, -C.shift_ft) / 10
SEL = ["rri_sel", "shift_ft"]                                 # used by the score (in-sample)
HELD = ["rri_progr", "rri_prod", "shift_ft2", "shift_lp"]     # held out
C.to_csv(W / f"rerank_cands{SUF}.csv", index=False)


def wil(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return float(wilcoxon(x).pvalue) if len(x) > 5 and np.any(x != 0) else np.nan


sem = lambda x: float(np.nanstd(x, ddof=1) / np.sqrt(np.sum(~np.isnan(x))))


def pick(q, rule, lam=LAM):
    if rule == "score":
        s = q.rri_sel - lam * q.older
    elif rule == "comp_only":
        s = q.rri_sel
    elif rule == "era_only":
        s = q.shift_ft
    return q.loc[s.idxmax()]


# ---------- 1. picks vs random, per pool and rule --------------------------------------------------
rows, out = [], {}
for pool, ms in POOLS.items():
    P = C[C.method.isin(ms)]
    for rule in ["score", "comp_only", "era_only"]:
        g = []
        for k, q in P.groupby("song"):
            p = pick(q, rule)
            g.append({"song": k, "group": META[k]["group"], "picked": f"{p.method}/{p.cand}",
                      **{c: p[c] - q[c].mean() for c in SEL + HELD}, **{f"{c}_pick": p[c] for c in SEL + HELD},
                      **{f"{c}_pool": q[c].mean() for c in SEL + HELD}})
        G = pd.DataFrame(g)
        G.to_csv(W / f"rerank_{pool}_{rule}{SUF}.csv", index=False)
        r = {"pool": pool, "rule": rule, "n_songs": len(G), "n_cands": int(P.groupby("song").size().median())}
        for c in SEL + HELD:
            r[c] = [float(G[c].mean()), sem(G[c].values), wil(G[c])]
            r[c + "_pick"], r[c + "_pool"] = float(G[c + "_pick"].mean()), float(G[c + "_pool"].mean())
        if pool == "repaint":
            r["picked_method_share"] = G.picked.str.split("/").str[0].value_counts(normalize=True).round(2).to_dict()
        rows.append(r)
out["picks"] = rows
for r in rows:
    print(f"\n== pool {r['pool']} ({r['n_cands']} cands/song), rule {r['rule']}: gain over random pick "
          f"[mean, sem, p]  (pick / pool mean)")
    for c in SEL + HELD:
        tag = "in-sample" if c in SEL else "HELD-OUT "
        print(f"  {tag} {c:10s} {r[c][0]:+7.3f} +- {r[c][1]:.3f}  p={r[c][2]:.4f}   "
              f"({r[c + '_pick']:+.3f} / {r[c + '_pool']:+.3f})")
    if "picked_method_share" in r:
        print("  picked from:", r["picked_method_share"])

# ---------- 2. lambda sweep (repaint pool): the trade-off curve ------------------------------------
sweep = []
P = C[C.method.isin(POOLS["repaint"])]
for lam in LAMS:
    picks = pd.DataFrame([pick(q, "score", lam) for _, q in P.groupby("song")])
    sweep.append({"lam": lam, **{c: float(picks[c].mean()) for c in SEL + HELD}})
sweep.append({"lam": "era_only", **{c: float(pd.DataFrame([pick(q, "era_only") for _, q in P.groupby("song")])[c].mean())
                                    for c in SEL + HELD}})
pool_means = {c: float(P.groupby("song")[c].mean().mean()) for c in SEL + HELD}
m1_means = {c: float(C[C.method == "M1"].groupby("song")[c].mean().mean()) for c in SEL + HELD}
out["sweep"], out["pool_mean"], out["M1_mean"] = sweep, pool_means, m1_means
print("\n== lambda sweep (repaint pool, mean over songs of the picked candidate)\n",
      pd.DataFrame(sweep).round(3).to_string(index=False))

# ---------- 3. best-of-N curve (exact expectation over all subsets of the M1 seeds; sampled for the pool) --
rng = np.random.default_rng(0)
curve = []
for pool, Ns in [("M1", [1, 2, 3, 4, 5]), ("repaint", [1, 2, 5, 10, 20])]:
    P = C[C.method.isin(POOLS[pool])]
    for N in Ns:
        acc = {c: [] for c in SEL + HELD}
        for k, q in P.groupby("song"):
            idx = list(range(len(q)))
            subs = (list(itertools.combinations(idx, N)) if pool == "M1"
                    else [rng.choice(idx, N, replace=False) for _ in range(200)])
            ps = pd.DataFrame([pick(q.iloc[list(s)], "score") for s in subs])
            for c in acc:
                acc[c].append(ps[c].mean())
        curve.append({"pool": pool, "N": N, **{c: float(np.mean(v)) for c, v in acc.items()},
                      **{c + "_sem": sem(np.array(v)) for c, v in acc.items()}})
CV = pd.DataFrame(curve)
CV.to_csv(W / f"rerank_curve{SUF}.csv", index=False)
out["curve"] = curve
json.dump(out, open(W / f"rerank{SUF}.json", "w"), indent=1, default=float)

# ---------- figure ------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
P = C[C.method.isin(POOLS["repaint"])]
ax[0].scatter(P.shift_ft, P.rri_sel, s=8, c="0.75", label="all repaint candidates")
pk = pd.DataFrame([pick(q, "score") for _, q in P.groupby("song")])
ax[0].scatter(pk.shift_ft, pk.rri_sel, s=22, c="C3", label=f"picked (λ={LAM})")
ax[0].axvline(0, c="k", lw=.6); ax[0].axhline(0, c="k", lw=.6)
ax[0].set(xlabel="era shift vs A0 (years, ft model)", ylabel="harmony RRI (key + chroma)",
          title="each dot = one generated song")
ax[0].legend(fontsize=8)
for c, lab, col in [("rri_progr", "chord-progression RRI", "C0"), ("rri_prod", "production RRI", "C1")]:
    q = CV[CV.pool == "repaint"]
    ax[1].errorbar(q.N, q[c], q[c + "_sem"], marker="o", label=lab, c=col, capsize=3)
ax[1].set(xscale="log", xticks=[1, 2, 5, 10, 20], xticklabels=[1, 2, 5, 10, 20], xlabel="candidates N (best of N)",
          ylabel="held-out RRI", title="held-out: harmony up, copied sound not up")
ax[1].axhline(0, c="k", lw=.6); ax[1].legend(fontsize=8)
for c, lab, col in [("shift_ft", "ft (used to pick)", "0.5"), ("shift_ft2", "ft2 (held-out model)", "C2")]:
    q = CV[CV.pool == "repaint"]
    ax[2].errorbar(q.N, q[c], q[c + "_sem"], marker="o", label=lab, c=col, capsize=3,
                   ls="--" if c == "shift_ft" else "-")
ax[2].set(xscale="log", xticks=[1, 2, 5, 10, 20], xticklabels=[1, 2, 5, 10, 20], xlabel="candidates N (best of N)",
          ylabel="era shift vs A0 (years)", title="A sounds less old as N grows")
ax[2].axhline(0, c="k", lw=.6); ax[2].legend(fontsize=8)
fig.tight_layout(); fig.savefig(W / f"rerank{SUF}.png", dpi=150)
print("wrote", W / f"rerank{SUF}.png")
