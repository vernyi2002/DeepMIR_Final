"""Module 3: era over time. Where in the song does A start to sound old?

Slides a WIN-second window (hop HOP s) over every whole D3 output (M0 = text-only A0, M1, H1/H2/H4, M8) and over
the chorus B on its canvas, and predicts a year per window with the fine-tuned era model (scripts/m3_era_ft.py).
Windows are labelled by where they sit: A_pre (ends before B), B, A_post (starts after B), mix (straddles a seam).
The model was trained on 30 s clips; `check` in the plot step compares the mean of the short windows over A with
the 30 s-window year of the same A (work/m3_d3/era_probs_ft.csv).

  compute (ACE-Step venv, GPU):
    PYTHONPATH=.cache/pylib ~/ACE-Step-1.5/.venv/bin/python scripts/m3_era_time.py compute  -> work/m3_d3/era_time.csv
  plot (mir env; reads rerank_cands*.csv from scripts/m3_rerank.py for the reranked pick):
    [M3_CLEAN=1] python scripts/m3_era_time.py plot  -> work/m3_d3/era_time{,_clean}.{png,json}
"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "scripts")
from d3_gen import META, OUT, SONGS, song

W = Path("work/m3_d3")
WIN, HOP = 10.0, 2.0
METHODS = ["M0", "M1", "H1", "H2", "H4", "M8"]
MODEL = "work/era/ft/LPFT_L8_c30_s1"


def compute():
    import torch, librosa
    from multi_methods import load, fit, SR as S48
    from m3_predict_year import EraPredictor, SR, YEAR
    net = EraPredictor(MODEL).net
    L, H = int(WIN * SR), int(HOP * SR)

    @torch.no_grad()
    def years(y):
        st = np.arange(0, len(y) - L + 1, H)
        X = torch.tensor(np.stack([y[s:s + L] for s in st]), device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = torch.cat([net(X[i:i + 16]) for i in range(0, len(X), 16)]).float()
        return st / SR, torch.softmax(lg, 1).cpu().numpy() @ YEAR

    rows = []
    for k in SONGS:
        s = song(k)
        c0, c1 = s["c0"], s["c1"]
        region = lambda t0: ("A_pre" if t0 + WIN <= c0 else "A_post" if t0 >= c1
                             else "B" if c0 <= t0 and t0 + WIN <= c1 else "mix")
        files = [("B", "-", s["canvas"])] + [(m, f.stem, f) for m in METHODS
                                             for f in sorted((OUT / k / m).glob("cand*.wav"))]
        for m, c, f in files:
            y = librosa.resample(fit(load(f), int(s["total"] * S48)).mean(0), orig_sr=S48, target_sr=SR)
            for t0, yr in zip(*years(y)):
                r = region(t0)
                if m == "B" and r != "B":
                    continue
                rows.append(dict(song=k, group=META[k]["group"], method=m, cand=c, t0=t0, t=t0 + WIN / 2,
                                 bars=(t0 + WIN / 2 - c0) / s["bar"], bars_end=(t0 + WIN / 2 - c1) / s["bar"],
                                 region=r, year=yr))
        print(k, len(rows), flush=True)
    pd.DataFrame(rows).to_csv(W / "era_time.csv", index=False)


def plot():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from scipy.stats import wilcoxon
    CLEAN = os.environ.get("M3_CLEAN") == "1"
    SUF = "_clean" if CLEAN else ""
    T = pd.read_csv(W / "era_time.csv")
    C = pd.read_csv(W / f"rerank_cands{SUF}.csv")
    keep = sorted(C.song.unique())                         # the clean drop list is applied by m3_rerank.py
    T = T[T.song.isin(keep)]
    out = {"win_s": WIN, "hop_s": HOP, "n_songs": len(keep)}

    # check: short-window mean over A vs the 30 s-window year of the same A
    E = pd.read_csv(W / "era_probs_ft.csv").set_index("key").exp_year
    a = T[T.region.isin(["A_pre", "A_post"]) & (T.method != "B")].groupby(["song", "method", "cand"]).year.mean()
    ref = np.array([E.get(f"{k}|{m}|{c}", np.nan) for k, m, c in a.index])
    out["check_r_short_vs_30s"] = float(np.corrcoef(a.values[~np.isnan(ref)], ref[~np.isnan(ref)])[0, 1])
    print("short-window vs 30 s year over A: r =", round(out["check_r_short_vs_30s"], 3))

    # the reranked pick (lam = 1, repaint pool) per song, as a pseudo-method "pick"
    sc = C.rri_sel - np.maximum(0, -C.shift_ft) / 10
    P = C.loc[sc.groupby(C.song).idxmax(), ["song", "method", "cand"]]
    pk = T.merge(P, on=["song", "method", "cand"]).assign(method="pick")
    T = pd.concat([T, pk])

    # per song: years relative to that song's A0 (mean over M0 seeds and A windows), on a bar grid before B
    a0 = T[(T.method == "M0") & T.region.isin(["A_pre", "A_post"])].groupby("song").year.mean()
    T["rel"] = T.year - T.song.map(a0)
    T["bin"] = np.floor(T.bars).astype(int)
    pre = T[T.region == "A_pre"]
    G = pre.groupby(["method", "song", "bin"]).rel.mean().reset_index()   # seeds first
    Bk = T[T.method == "B"].groupby("song").rel.mean()

    # near vs far from B: last 4 bars before B vs the first windows of the song (intro), per song
    stat = {}
    for m in ["M1", "pick", "M8"]:
        q = pre[pre.method.isin([m, "M0"])].groupby(["song", "method"]).apply(
            lambda d: pd.Series({"near": d[d.bars >= d.bars.max() - 4].rel.mean(),
                                 "far": d[d.bars <= d.bars.min() + 4].rel.mean()}), include_groups=False).unstack("method")
        near = q[("near", m)] - q[("near", "M0")]
        far = q[("far", m)] - q[("far", "M0")]
        stat[m] = dict(shift_near_B=[float(near.mean()), float(near.std(ddof=1) / np.sqrt(len(near)))],
                       shift_far_from_B=[float(far.mean()), float(far.std(ddof=1) / np.sqrt(len(far)))],
                       p_near_vs_far=float(wilcoxon(near - far).pvalue))
    out["near_far"] = stat
    out["B_rel_year_by_group"] = {g: float(Bk[[k for k in Bk.index if META[k]["group"] == g]].mean())
                                  for g in ["cross", "same"]}
    print(json.dumps(stat, indent=1))
    json.dump(out, open(W / f"era_time{SUF}.json", "w"), indent=1)

    # figure: (a) mean curve over cross-era songs, (b) one example song
    style = {"M0": ("A0 (text only)", "0.45", "-"), "M1": ("M1 repaint (random seed)", "C0", "-"),
             "pick": ("M1/H reranked pick", "C3", "-"), "M8": ("M8 cover", "C1", "--")}
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
    for g, x in [("cross", ax[0])]:
        songs = [k for k in keep if META[k]["group"] == g]
        for m, (lab, col, ls) in style.items():
            q = G[(G.method == m) & G.song.isin(songs)].groupby("bin").rel
            n = q.count(); mu, se = q.mean()[n >= 5], (q.std() / np.sqrt(n))[n >= 5]
            x.plot(mu.index + .5, mu, c=col, ls=ls, label=lab, marker="o", ms=3)
            x.fill_between(mu.index + .5, mu - se, mu + se, color=col, alpha=.15, lw=0)
        bm = Bk[songs].mean()
        x.plot([0, 2.5], [bm, bm], c="C4", lw=4, solid_capstyle="butt")
        x.axvline(0, c="k", lw=.8); x.text(0.2, bm + 1, f"B itself\n({bm:+.0f} yr)", va="bottom", fontsize=8)
        x.axhline(0, c="k", lw=.5, ls=":")
        x.set(xlim=(-16.5, 2.5), xlabel="bars before the chorus B starts (window centre)",
              ylabel="predicted year minus A0 (years)",
              title=f"Cross-era songs ({len(songs)}): sections closer to B sound older")
        x.legend(fontsize=8, loc="lower left")
    # example: the cross-era song with the largest A0-B gap
    cross = [k for k in keep if META[k]["group"] == "cross"]
    ex = Bk[cross].idxmin()
    s = song(ex)
    x = ax[1]
    for m, (lab, col, ls) in style.items():                # only windows fully inside one A section
        for i, r in enumerate(["A_pre", "A_post"]):
            q = T[(T.song == ex) & (T.method == m) & (T.region == r)]
            if m == "M1":
                for c, d in q.groupby("cand"):
                    x.plot(d.t, d.year, c=col, lw=.5, alpha=.35)
            mu = q.groupby("t").year.mean()
            x.plot(mu.index, mu, c=col, ls=ls, lw=2, label=lab if i == 0 else None, marker="o", ms=2.5)
    qb = T[(T.song == ex) & (T.method == "B")]
    x.plot(qb.t, qb.year, c="C4", lw=2, marker="o", ms=2.5, label="B (original chorus)")
    x.axvspan(s["c0"], s["c1"], color="C4", alpha=.1)
    for name, t0, t1 in s["reg"]["regions"] + [["chorus B", s["c0"], s["c1"]]]:
        x.axvline(t0, c="0.85", lw=.6)
        x.text((t0 + t1) / 2, 1967, name, ha="center", fontsize=8, color="0.3")
    x.set(xlabel=f"time in song (s); each point = {WIN:.0f} s window centre", ylabel="predicted year",
          ylim=(1965, 2018), xlim=(0, s["total"]),
          title=f"Example: {META[ex]['artist']} – {META[ex]['title']} ({META[ex]['year']})")
    x.legend(fontsize=7, loc="upper right")
    fig.tight_layout(); fig.savefig(W / f"era_time{SUF}.png", dpi=150)
    out["example_song"] = ex
    json.dump(out, open(W / f"era_time{SUF}.json", "w"), indent=1)
    print("wrote", W / f"era_time{SUF}.png", "example", ex)


if __name__ == "__main__":
    {"compute": compute, "plot": plot}[sys.argv[1]]()
