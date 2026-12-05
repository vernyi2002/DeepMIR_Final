"""Module 3 slide figures (large fonts, one message per figure) -> work/slides/*.png.

Uses the clean D3 set (20 songs, M3_CLEAN rule) and the fine-tuned era model throughout.
Needs: m3_tests.py and m3_hear.py run with M3_ERA=ft M3_CLEAN=1.
Usage (mir env): python scripts/m3_slides.py
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})
OUT = Path("work/slides"); OUT.mkdir(parents=True, exist_ok=True)
W = Path("work/m3_d3")
DROP = ["d3_34171", "d3_12988", "d3_15619", "d3_10552"]      # the M3_CLEAN rule of m3_tests.py
sem = lambda x: np.nanstd(x, ddof=1) / np.sqrt(np.sum(~np.isnan(x)))
C = {"comp": "#2b7bba", "mel": "#7a7a7a", "prod": "#d7301f", "era": "#8c510a"}

# 1. era model ------------------------------------------------------------------------------------------
runs = [json.load(open(f"work/era/ft/LPFT_L8_c30_s{s}/result.json"))["test"] for s in range(3)]
base = json.load(open("work/era/era_clf_results.json"))["m4a"]
names = ["chance", "production\nfeatures", "MERT probe\n(frozen)", "MERT\nfine-tuned"]
acc = [20, 100 * base["prod"]["bal_acc"], 100 * base["probe"]["bal_acc"], 100 * np.mean([r["bal_acc"] for r in runs])]
err = [0, 0, 0, 100 * np.std([r["bal_acc"] for r in runs])]
fig, ax = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw=dict(width_ratios=[1.2, 1]))
b = ax[0].bar(names, acc, yerr=err, capsize=5, color=["#cccccc", "#9ecae1", "#4292c6", "#08519c"])
for r, v in zip(b, acc):
    ax[0].text(r.get_x() + r.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontweight="bold")
ax[0].set_ylabel("balanced accuracy, 5 decades (%)"); ax[0].set_ylim(0, 68)
ax[0].set_title("Era classifier on unseen artists (Music4All)")
cm = np.array(runs[1]["confusion"], float); cm /= cm.sum(1, keepdims=True)
lab = ["60s/70s", "80s", "90s", "2000s", "2010s"]
ax[1].imshow(cm, cmap="Blues", vmin=0, vmax=1)
for i in range(5):
    for j in range(5):
        ax[1].text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=12, color="w" if cm[i, j] > .5 else "k")
ax[1].set_xticks(range(5)); ax[1].set_xticklabels(lab, rotation=30); ax[1].set_yticks(range(5)); ax[1].set_yticklabels(lab)
ax[1].set_xlabel("predicted"); ax[1].set_ylabel("true"); ax[1].set_title("Fine-tuned: mistakes are mostly\nneighbouring decades (83% within ±1)")
fig.tight_layout(); fig.savefig(OUT / "1_era_model.png"); plt.close(fig)

# 2. what leaks (per attribute) ----------------------------------------------------------------------------
P = pd.read_csv(W / "rri_per_song_ft.csv"); P = P[~P.song.isin(DROP)]
attrs = [("key", "key", "comp"), ("chroma", "chroma", "comp"), ("progr", "chord\nprogression", "comp"),
         ("melody", "melody", "mel"), ("ltas", "spectrum\n(LTAS)", "prod"), ("rolloff", "roll-off", "prod"),
         ("width", "stereo\nwidth", "prod"), ("lufs", "loudness", "prod"), ("crest", "dynamics\n(crest)", "prod"),
         ("era", "era\n(classifier)", "era")]
fig, ax = plt.subplots(figsize=(15, 5.5))
x = np.arange(len(attrs))
for o, m, hatch in [(-.2, "M1", ""), (.2, "M8", "//")]:
    v = [P[P.method == m][f"rri_{a}"].values for a, _, _ in attrs]
    mu, se = [np.nanmean(t) for t in v], [sem(t) for t in v]
    ax.bar(x + o, mu, .38, yerr=se, capsize=3, color=[C[c] for _, _, c in attrs], hatch=hatch, edgecolor="k",
           alpha=.9 if m == "M1" else .45, label=m)
    for i, t in enumerate(v):
        t = t[~np.isnan(t)]
        p = wilcoxon(t).pvalue if len(t) > 5 and np.any(t) else 1
        if p < .05:
            ax.text(i + o, mu[i] + np.sign(mu[i]) * (se[i] + .03) - (.06 if mu[i] < 0 else 0), "*" if p >= .001 else "**",
                    ha="center", fontsize=16)
ax.axhline(0, c="k", lw=.8); ax.set_xticks(x); ax.set_xticklabels([n for _, n, _ in attrs])
ax.set_ylabel("RRI vs A0\n(> 0: A moved toward B)")
ax.set_title("What leaks from the old chorus B into the new sections A?  (20 songs; * p<.05, ** p<.001)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(fc="w", ec="k", label="M1 repaint (solid)"), Patch(fc="w", ec="k", hatch="//", label="M8 cover (hatched)"),
                   Patch(fc=C["comp"], label="composition"), Patch(fc=C["mel"], label="melody"),
                   Patch(fc=C["prod"], label="production"), Patch(fc=C["era"], label="era")], ncol=6, fontsize=12, loc="upper center",
          frameon=False)
ax.set_ylim(-1.0, 1.08)
fig.tight_layout(); fig.savefig(OUT / "2_what_leaks.png"); plt.close(fig)

# 3. era leakage vs era gap -----------------------------------------------------------------------------
G = pd.read_csv(W / "tests_era_gap_ft_clean.csv")
fig, ax = plt.subplots(figsize=(7.5, 6))
for m, c in [("M1", "#2b7bba"), ("M8", "#d7301f")]:
    s, i = np.polyfit(G.gap, G[f"shift_{m}"], 1)
    r = spearmanr(G.gap, G[f"shift_{m}"])
    ax.scatter(G.gap, G[f"shift_{m}"], c=c, s=50, alpha=.8)
    xx = np.linspace(G.gap.min(), G.gap.max(), 2)
    ax.plot(xx, s * xx + i, c=c, lw=2, label=f"{m}: takes {100 * s:.0f}% of the gap (ρ={r.statistic:.2f})")
lim = [G.gap.min() - 2, 3]
ax.plot(lim, lim, "k--", lw=1, label="A fully copies B's era"); ax.axhline(0, c="grey", lw=.6)
ax.set_xlabel("era gap: B minus A0 (years, predicted)"); ax.set_ylabel("era shift: A minus A0 (years)")
ax.set_title("The older B sounds, the older A becomes"); ax.legend(fontsize=11, loc="upper left")
fig.tight_layout(); fig.savefig(OUT / "3_era_gap.png"); plt.close(fig)

# 4. swap test ---------------------------------------------------------------------------------------------
S = pd.read_csv(W / "tests_S_ft_clean.csv")
r = spearmanr(S.dyear_B, S.dyear_A)
fig, ax = plt.subplots(figsize=(7.5, 6))
for g, mk, c in [("cross", "o", "#d7301f"), ("same", "s", "#2b7bba")]:
    q = S[S.group == g]
    ax.scatter(q.dyear_B, q.dyear_A, marker=mk, c=c, s=60,
               label={"cross": "old B → swapped for a modern one", "same": "modern B → swapped for an old one"}[g])
ax.axhline(0, c="grey", lw=.6); ax.axvline(0, c="grey", lw=.6)
ax.set_xlabel("era of the swapped-in B minus own B (years)"); ax.set_ylabel("era of A: swapped minus original (years)")
ax.set_title(f"Swap test: same text, different B\nA follows the B it hears (ρ = {r.statistic:.2f}, p = {r.pvalue:.1g})")
ax.legend(fontsize=11, loc="upper left")
fig.tight_layout(); fig.savefig(OUT / "4_swap_test.png"); plt.close(fig)

# 5. how much of B ------------------------------------------------------------------------------------------
H = pd.read_csv(W / "hear_ft_clean.csv"); H = H[H.group == "all"]
fig, ax = plt.subplots(1, 3, figsize=(16, 5))
xl = ["0", "1", "2", "4", "all\n(M1)"]
for a, (y, t, c) in zip(ax, [("rri_comp", "harmony kept from B\n(composition RRI)", C["comp"]),
                             ("rri_prod", "old sound copied\n(production RRI)", C["prod"]),
                             ("era_shift", "A sounds older by\n(years vs A0)", C["era"])]):
    v, e = H[y].values * (-1 if y == "era_shift" else 1), H[y + "_sem"].values
    a.errorbar(range(5), v, yerr=e, c=c, lw=3, marker="o", ms=9, capsize=4)
    a.fill_between(range(5), v - e, v + e, color=c, alpha=.12)
    a.axhline(0, c="grey", lw=.6); a.set_xticks(range(5)); a.set_xticklabels(xl)
    a.set_xlabel("bars of B the model hears"); a.set_title(t)
ax[0].annotate("saturates\nat 2 bars", (2, H.rri_comp.values[2]), (2.4, .07), arrowprops=dict(arrowstyle="->"), fontsize=13)
ax[1].annotate("1 bar already\nbrings it in", (1, H.rri_prod.values[1]), (1.6, -.05), arrowprops=dict(arrowstyle="->"), fontsize=13)
fig.suptitle("How much of the old chorus should the model hear?  (20 songs × 5 seeds, mean ± s.e.m.)", fontsize=17)
fig.tight_layout(); fig.savefig(OUT / "5_how_much_B.png"); plt.close(fig)
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
