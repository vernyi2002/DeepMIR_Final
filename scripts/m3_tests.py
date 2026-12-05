"""Module 3 on D3: error bars, cross- vs same-era, and the two influence tests (T and S).

Reads work/m3_d3/ (written by `M3_SET=d3 python scripts/m3_rri.py` after `m3_era.py apply`).

1. Main table: RRI per attribute group, mean +- s.e.m. over songs, split by pair group
   (cross = old B under a modern A spec, same = modern B), and era shift = predicted year of A minus that
   of A0 (M0), with a Wilcoxon signed-rank test over songs.
2. T (transposed B, text key unchanged): does A's key follow B's audio or the text?
     key_audio  share of candidates whose estimated key = the shifted key
     key_text   share whose key = the text (original) key
     pull       d_chroma(A, B_orig) - d_chroma(A, B_T)  (> 0: A's pitch content is closer to the heard B)
   M1 (never heard B_T) is the control; paired Wilcoxon T vs M1 over songs.
3. S (B swapped for a partner from the other era group, same text spec): does A follow the B it hears?
     follow_x  = [d_x(A_M1, B_S) - d_x(A_S, B_S)] / d_x(A_M1, B_S)   (> 0: A moved towards the heard B)
     dyear     = predicted year(A_S) - predicted year(A_M1), compared with year(B_S) - year(B)
Seeds: candidates are averaged per song first; the seed spread (std within song) is reported next to
the song spread.

Usage (mir env): python scripts/m3_tests.py  -> work/m3_d3/tests_*.csv, report_numbers.json, tests.png
"""
import json, os, pickle
from pathlib import Path
os.environ["M3_SET"] = "d3"
import sys; sys.path.insert(0, "scripts")
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr
import m3_rri as R
from d3_gen import META, SONGS

W, SUF = R.W, R.SUF
D = pd.read_csv(W / f"rri_dist{SUF}.csv")
P = pd.read_csv(W / f"rri_per_song{SUF}.csv")
E = pd.read_csv(W / f"era_probs{SUF}.csv"); E[["s", "m", "c"]] = E.key.str.split("|", expand=True)
# M3_CLEAN=1: robustness run without songs whose B is not a sung chorus (allin1 found no chorus -> fallback
# section, or the chorus is barely sung: voiced share < 0.2 or Whisper found no lyrics); the S test also
# skips songs whose swapped B had to be stretched by more than 1.3x. Outputs get the suffix _clean.
CLEAN = os.environ.get("M3_CLEAN") == "1"
if CLEAN:
    bad = lambda k: (json.load(open(f"work/chorus/{k}/B_info.json")).get("cut_fallback", False)
                     or META[k].get("voiced", 1) < 0.2
                     or (Path(f"work/chorus/{k}/chorus_lyrics.txt").exists()
                         and not open(f"work/chorus/{k}/chorus_lyrics.txt").read().strip()))
    DROP = [k for k in SONGS if (Path(f"work/chorus/{k}/B_info.json").exists() and bad(k))]
    SONGS = [k for k in SONGS if k not in DROP]
    D, P = D[~D.song.isin(DROP)], P[~P.song.isin(DROP)]
    SUF += "_clean"
    print("clean run, dropped:", DROP)
YR = E.set_index("key").exp_year
feat = lambda k, m, c: pickle.load(open(W / "feat" / (f"{k}_{m}_{c}.pkl" if m[:1] != "B" else f"{k}_{m}.pkl"), "rb"))
sem = lambda x: np.nanstd(x, ddof=1) / np.sqrt(np.sum(~np.isnan(x))) if np.sum(~np.isnan(x)) > 1 else np.nan
out = {}


def wil(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return float(wilcoxon(x).pvalue) if len(x) > 5 and np.any(x != 0) else np.nan


# ---------- 1. main table -----------------------------------------------------------------------
rows = []
for m in ["M1", "M8"]:
    for g in ["cross", "same", "all"]:
        q = P[(P.method == m) & ((P.group == g) | (g == "all"))]
        r = dict(method=m, group=g, n_songs=len(q))
        for c in ["rri_comp", "rri_prod", "rri_melody"]:
            r[c], r[c + "_sem"] = q[c].mean(), sem(q[c].values)
        # era shift vs A0, per song
        sh = []
        for k in q.song:
            a = [YR.get(f"{k}|{m}|cand{c}") for c in range(1, 6)]
            a0 = [YR.get(f"{k}|M0|cand{c}") for c in range(1, 6)]
            sh.append(np.nanmean([x for x in a if x is not None]) - np.nanmean([x for x in a0 if x is not None]))
        r["era_shift_yr"], r["era_shift_sem"], r["era_shift_p"] = np.mean(sh), sem(np.array(sh)), wil(sh)
        r["p_comp"], r["p_prod"] = wil(q.rri_comp), wil(q.rri_prod)
        rows.append(r)
T1 = pd.DataFrame(rows)
T1.to_csv(W / f"tests_main{SUF}.csv", index=False)
print("== main (mean, sem over songs; p = Wilcoxon vs 0)\n", T1.round(3).to_string(index=False))
# seed spread vs song spread for M1
cand = D[D.method == "M1"].copy()
cand["comp"] = cand[["key", "chroma", "progr"]].mean(1)
out["M1_seed_std_vs_song_std"] = dict(seed=float(cand.groupby("song").ltas.std().mean()),
                                      song=float(cand.groupby("song").ltas.mean().std()))

# ---------- 2. T: transposition --------------------------------------------------------------------
NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
tonic = lambda key: (NAMES.index(key.split()[0]) + (3 if key.split()[1] == "minor" else 0)) % 12
rt = []
for k in SONGS:
    st = META[k]["T_semitones"]
    t0 = tonic(R.song(k)["spec"]["key"])
    bT, bO = feat(k, "B_T", "-"), feat(k, "B", "-")
    for m, n in [("M1", 5), ("T", 3)]:
        for c in range(1, n + 1):
            try:
                fa = feat(k, m, f"cand{c}")
            except FileNotFoundError:
                continue
            dO, dT = R.dist(fa, bO)["chroma"], R.dist(fa, bT)["chroma"]
            rt.append(dict(song=k, group=META[k]["group"], method=m, cand=c, key_text=int(fa["tonic"] == t0),
                           key_audio=int(fa["tonic"] == (t0 + st) % 12), pull=dO - dT))
RT = pd.DataFrame(rt)
TS = RT.groupby(["song", "method"])[["key_text", "key_audio", "pull"]].mean().unstack("method")
T2 = {f"{c}_{m}": [float(TS[(c, m)].mean()), float(sem(TS[(c, m)].values))] for c in ["key_text", "key_audio", "pull"] for m in ["M1", "T"]}
T2["p_pull_T_vs_M1"] = wil(TS[("pull", "T")] - TS[("pull", "M1")])
T2["p_key_audio_T_vs_M1"] = wil(TS[("key_audio", "T")] - TS[("key_audio", "M1")])
out["T"] = T2
RT.to_csv(W / f"tests_T{SUF}.csv", index=False)
print("\n== T (transposed B): mean, sem over songs\n", json.dumps(T2, indent=1))

# ---------- 3. S: swap ---------------------------------------------------------------------------
eps = {x: 0.1 * np.nanmedian(D[f"sh_{x}"]) for x in R.COMP + R.PROD + ["tempo"]}     # same floor as RRI
rs = []
for k in SONGS:
    if CLEAN and abs(np.log(META[k].get("S_tempo_ratio", 1))) > np.log(1.3):
        continue
    bS = feat(k, "B_S", "-")
    m1 = [feat(k, "M1", f"cand{c}") for c in range(1, 4)]
    sw = [feat(k, "S", f"cand{c}") for c in range(1, 4)]
    r = dict(song=k, group=META[k]["group"], partner=META[k]["S_partner"])
    for x in R.COMP + R.PROD + ["tempo"]:
        a = np.nanmean([R.dist(f, bS)[x] for f in m1]); b = np.nanmean([R.dist(f, bS)[x] for f in sw])
        r[f"follow_{x}"] = (a - b) / max(a, eps[x])
    y = lambda m, n: np.nanmean([YR.get(f"{k}|{m}|cand{c}", np.nan) for c in range(1, n + 1)])
    r["dyear_A"] = y("S", 3) - y("M1", 3)
    r["dyear_B"] = YR[f"{k}|B_S|-"] - YR[f"{k}|B|-"]
    rs.append(r)
RS = pd.DataFrame(rs)
RS["follow_comp"] = RS[[f"follow_{x}" for x in R.COMP]].mean(1)
RS["follow_prod"] = RS[[f"follow_{x}" for x in R.PROD]].mean(1)
RS.to_csv(W / f"tests_S{SUF}.csv", index=False)
S3 = {c: [float(RS[c].mean()), float(sem(RS[c].values)), wil(RS[c])] for c in ["follow_comp", "follow_prod"] + [f"follow_{x}" for x in R.PROD]}
rho = spearmanr(RS.dyear_B, RS.dyear_A)
S3["era_dyear_A_vs_B_spearman"] = [float(rho.statistic), float(rho.pvalue)]
S3["era_sign_agreement"] = float(np.mean(np.sign(RS.dyear_A) == np.sign(RS.dyear_B)))
for g in ["cross", "same"]:
    S3[f"dyear_A_{g}"] = [float(RS[RS.group == g].dyear_A.mean()), float(sem(RS[RS.group == g].dyear_A.values))]
out["S"] = S3
print("\n== S (swapped B): [mean, sem, p]\n", json.dumps(S3, indent=1))
out["main"] = T1.to_dict(orient="records")

# ---------- 4. era leakage vs era gap ----------------------------------------------------------------
# per song: how much older A sounds than A0, against how much older B sounds than A0 (both predicted)
rl = []
for k in SONGS:
    y = lambda m, n: np.nanmean([YR.get(f"{k}|{m}|cand{c}", np.nan) for c in range(1, n + 1)])
    a0 = y("M0", 5)
    rl.append(dict(song=k, group=META[k]["group"], B_year_pred=YR[f"{k}|B|-"], A0_year=a0, gap=YR[f"{k}|B|-"] - a0,
                   **{f"shift_{m}": y(m, 5) - a0 for m in ["M1", "M8"]}))
RL = pd.DataFrame(rl)
RL.to_csv(W / f"tests_era_gap{SUF}.csv", index=False)
L = {"B_year_pred_by_group": RL.groupby("group").B_year_pred.agg(["mean", "std"]).round(1).to_dict()}
for m in ["M1", "M8"]:
    rg = spearmanr(RL.gap, RL[f"shift_{m}"])
    slope = np.polyfit(RL.gap, RL[f"shift_{m}"], 1)[0]
    L[m] = dict(spearman=[float(rg.statistic), float(rg.pvalue)], slope_years_per_year=float(slope))
out["era_gap"] = L
print("\n== era leakage vs era gap\n", json.dumps(L, indent=1))
json.dump(out, open(W / f"report_numbers{SUF}.json", "w"), indent=1, default=float)

# ---------- figure ----------------------------------------------------------------------------------
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
G = P[P.method.isin(["M1", "M8"])]
for (m, g), q in G.groupby(["method", "group"]):
    ax[0].errorbar(q.rri_comp.mean(), q.rri_prod.mean(), xerr=sem(q.rri_comp.values), yerr=sem(q.rri_prod.values),
                   fmt="o" if g == "cross" else "s", capsize=3, label=f"{m} {g}-era (n={len(q)})")
ax[0].axhline(0, c="grey", lw=.5); ax[0].axvline(0, c="grey", lw=.5); ax[0].legend(fontsize=8)
ax[0].set_xlabel("composition RRI → B's harmony kept"); ax[0].set_ylabel("production RRI → B's sound copied")
ax[0].set_title("RRI vs A0 (M0), mean ± s.e.m. over songs")
for i, m in enumerate(["M1", "T"]):
    v = TS[("pull", m)].values
    ax[1].bar(i, np.mean(v), yerr=sem(v), capsize=4, color="C0" if m == "M1" else "C3")
    ax[1].scatter(np.full(len(v), i) + np.random.default_rng(0).uniform(-.15, .15, len(v)), v, s=10, c="k", alpha=.5)
ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(["M1 (control)", "T (B transposed)"]); ax[1].axhline(0, c="grey", lw=.5)
ax[1].set_ylabel("chroma pull toward the transposed B"); ax[1].set_title(f"T test (p = {T2['p_pull_T_vs_M1']:.3g})")
for g, mk in [("cross", "o"), ("same", "s")]:
    q = RS[RS.group == g]
    ax[2].scatter(q.dyear_B, q.dyear_A, marker=mk, label=f"{g}-era song")
ax[2].axhline(0, c="grey", lw=.5); ax[2].axvline(0, c="grey", lw=.5); ax[2].legend(fontsize=8)
ax[2].set_xlabel("era of heard B minus era of own B (years)"); ax[2].set_ylabel("era of A_S minus era of A_M1 (years)")
ax[2].set_title(f"S test: Spearman ρ = {rho.statistic:.2f} (p = {rho.pvalue:.2g})")
fig.tight_layout(); fig.savefig(W / f"tests{SUF}.png", dpi=140)
print("wrote", W / f"tests{SUF}.png")
