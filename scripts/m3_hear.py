"""Module 3: how much of B should the model hear? Curves over the H levels of scripts/d3_hear.py.

x = bars of B in the repaint context (H0, H1, H2, H4, then M1 = the whole chorus); y = composition RRI
(B's harmony kept), production RRI (B's sound copied), melody RRI and era shift (predicted year of A minus
that of A0 = M0). All are per song (seeds averaged first), mean +- s.e.m. over songs. Paired Wilcoxon
tests against H0 (same repaint process, no B) and between neighbouring levels.
With M3_CLEAN=1 the songs whose B is not a sung chorus are left out (same rule as m3_tests.py).

Needs: scripts/m3_era_ft.py apply, then M3_SET=d3 M3_ERA=ft python scripts/m3_rri.py.
Usage (mir env): M3_ERA=ft python scripts/m3_hear.py  -> work/m3_d3/hear{_ft}{_clean}.{csv,json,png}
"""
import json, os
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

ERA = os.environ.get("M3_ERA", "")
SUF = f"_{ERA}" if ERA else ""
W = Path("work/m3_d3")
META = {s["key"]: s for s in json.load(open("work/d3/songs.json"))}
LV = ["H0", "H1", "H2", "H4", "M1"]
P = pd.read_csv(W / f"rri_per_song{SUF}.csv")
E = pd.read_csv(W / f"era_probs{SUF}.csv"); E[["s", "m", "c"]] = E.key.str.split("|", expand=True)
yr = E[E.m.isin(LV + ["M0"])].groupby(["s", "m"]).exp_year.mean().unstack()
P = P[P.method.isin(LV)].copy()
P["era_shift"] = [yr.loc[k, m] - yr.loc[k, "M0"] for k, m in zip(P.song, P.method)]
if os.environ.get("M3_CLEAN") == "1":
    def bad(k):
        f, l = Path(f"work/chorus/{k}/B_info.json"), Path(f"work/chorus/{k}/chorus_lyrics.txt")
        return f.exists() and (json.load(open(f)).get("cut_fallback", False) or META[k].get("voiced", 1) < 0.2
                               or (l.exists() and not l.read_text().strip()))
    drop = [k for k in META if bad(k)]
    P = P[~P.song.isin(drop)]; SUF += "_clean"
    print("clean run, dropped:", drop)
sem = lambda x: np.nanstd(x, ddof=1) / np.sqrt(np.sum(~np.isnan(x)))
wil = lambda x: float(wilcoxon(x[~np.isnan(x)]).pvalue) if np.sum(~np.isnan(x)) > 5 else np.nan
Y = ["rri_comp", "rri_prod", "rri_melody", "era_shift"]

piv = {y: P.pivot(index="song", columns="method", values=y)[LV] for y in Y}
rows = []
for g in ["all", "cross", "same"]:
    for m in LV:
        r = dict(group=g, level=m)
        for y in Y:
            v = piv[y].loc[[k for k in piv[y].index if g == "all" or META[k]["group"] == g], m].values
            r[y], r[y + "_sem"] = float(np.nanmean(v)), float(sem(v))
            if m != "H0":
                base = piv[y].loc[[k for k in piv[y].index if g == "all" or META[k]["group"] == g], "H0"].values
                r[y + "_p_vs_H0"] = wil(v - base)
        r["n_songs"] = int(piv["rri_comp"].loc[[k for k in piv["rri_comp"].index if g == "all" or META[k]["group"] == g], m].notna().sum())
        rows.append(r)
T = pd.DataFrame(rows)
T.to_csv(W / f"hear{SUF}.csv", index=False)
steps = {f"{a}->{b}": {y: wil(piv[y][b].values - piv[y][a].values) for y in Y} for a, b in zip(LV[:-1], LV[1:])}
json.dump(dict(table=rows, neighbour_p=steps), open(W / f"hear{SUF}.json", "w"), indent=1, default=float)
print(T[T.group == "all"].round(3).to_string(index=False))
print("neighbouring levels, paired Wilcoxon p:\n", pd.DataFrame(steps).round(4).to_string())

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 4, figsize=(18, 4.2))
x = np.arange(len(LV))
names = {"rri_comp": "composition RRI\n(B's harmony kept)", "rri_prod": "production RRI\n(B's sound copied)",
         "rri_melody": "melody RRI\n(B's tune copied)", "era_shift": "era shift vs A0 (years)\n(< 0: A sounds older)"}
for a, y in zip(ax, Y):
    for g, st in [("all", dict(c="k", lw=2, marker="o")), ("cross", dict(c="C3", lw=1, marker="s", alpha=.7)),
                  ("same", dict(c="C0", lw=1, marker="^", alpha=.7))]:
        q = T[T.group == g]
        a.errorbar(x + {"all": 0, "cross": -.08, "same": .08}[g], q[y], yerr=q[y + "_sem"], capsize=3,
                   label=f"{g} (n={q.n_songs.iloc[0]})", **st)
    a.axhline(0, c="grey", lw=.5); a.set_xticks(x); a.set_xticklabels(["0", "1", "2", "4", "all\n(M1)"])
    a.set_xlabel("bars of B the model hears"); a.set_ylabel(names[y])
ax[0].legend(fontsize=8)
fig.suptitle("How much of the old chorus should the model hear? (vs A0 = text-only generation; mean ± s.e.m. over songs)")
fig.tight_layout(); fig.savefig(W / f"hear{SUF}.png", dpi=140)
print("wrote", W / f"hear{SUF}.png")
