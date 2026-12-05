"""Module 3: Relative Reference Influence (RRI) of the old chorus B on the generated sections A.

For every candidate outputs/multi/<song>/<method>/cand*.wav, A = everything outside the chorus region
(intro/verse/pre + outro) and B = the original chorus as placed on the canvas. For each attribute x a
distance d_x(A, B) >= 0 is computed (0 = identical on x). The no-reference baseline A0 is method M0
(text2music with the same text spec, no audio context; B is only spliced in afterwards), so

    RRI_x(method, song) = [ mean_seeds d_x(A0, B) - mean_seeds d_x(A, B) ] / mean_seeds d_x(A0, B)

> 0: B moved A towards itself on x; ~0: no influence; < 0: A moved away from B.
Shuffled-B anchor: spec_x = mean_{B' != B} d_x(A, B') - d_x(A, B)   (> 0: A is closer to *its* B).
Note the text spec already gives A0 B's key and tempo, so key/tempo RRI = influence beyond the text.

Attributes
  composition  key       circle-of-fifths distance of estimated keys / 6
               chroma    1 - cosine of mean CQT chroma (pitch-class content, not transposition-invariant)
               progr     1 - best 4 s diagonal CENS similarity, best of 12 transpositions (chord-sequence reuse)
  rhythm       tempo     |log2| of octave-folded tempo ratio
  melody       melody    subsequence-DTW cost of B's vocal interval contour inside A's vocal contour
  production   ltas      mean |dB| gap of level-normalised 1/3-octave spectra
               rolloff   |log2| ratio of 85 % spectral roll-off
               width     |dB| gap of side/mid energy ratio
               lufs      |LUFS| gap (pyloudnorm)
               crest     |dB| gap of median 1 s crest factor
  era          era       L1 gap of era-classifier probabilities (only if <work dir>/era_probs.csv exists)

D3 tests (M3_SET=d3): candidates of T and S are cut with their own canvas regions and also compared with
the B they actually heard (h_x = d_x(A, B_T) or d_x(A, B_S)); scripts/m3_tests.py analyses them.

Usage (mir env): python scripts/m3_rri.py                -> work/m3/   (bench: outputs/multi)
                 M3_SET=d3 python scripts/m3_rri.py      -> work/m3_d3/ (D3: outputs/d3)
                 M3_ERA=ft ...  use era_probs_ft.csv (fine-tuned MERT); outputs get the suffix _ft
  rri_dist.csv (per candidate), rri_per_song.csv, rri_summary.csv, rri_main.png
"""
import os, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd, librosa, pyloudnorm
sys.path.insert(0, "scripts")
from multi_methods import load, fit, demucs_split, SR as SR48
SET = os.environ.get("M3_SET", "multi")
ERA = os.environ.get("M3_ERA", "")          # "ft": era probabilities of the fine-tuned MERT
SUF = f"_{ERA}" if ERA else ""
if SET == "d3":
    from d3_gen import SONGS, OUT, song, META
else:
    from multi_methods import SONGS, OUT, song
    META = {}

SR = 22050
W = Path("work/m3" if SET == "multi" else f"work/m3_{SET}"); (W / "feat").mkdir(parents=True, exist_ok=True)
COMP, PROD = ["key", "chroma", "progr"], ["ltas", "rolloff", "width", "lufs", "crest"]
ATTRS = COMP + ["tempo", "melody"] + PROD + ["era"]
MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
meter = pyloudnorm.Meter(SR)


# ---------- features of one segment -------------------------------------------------------------
def key_tonic(chroma):
    sc = [(np.corrcoef(chroma, np.roll(t, i))[0, 1], (i + (3 if m else 0)) % 12)
          for i in range(12) for m, t in [(0, MAJ), (1, MIN)]]
    return max(sc)[1]                       # relative-major tonic


def contour(voc):
    f0, v, _ = librosa.pyin(voc, fmin=70, fmax=800, sr=SR, hop_length=1024)
    m = librosa.hz_to_midi(np.where(v, f0, np.nan))
    m = m[~np.isnan(m)]
    return np.clip(np.diff(m), -12, 12) if len(m) > 20 else np.zeros(0)   # intervals: transposition-free


def feats(y2, voc):
    y = y2.mean(0)
    ch = librosa.feature.chroma_cqt(y=y, sr=SR)
    S = np.abs(librosa.stft(y, n_fft=4096, hop_length=1024)) ** 2
    f = librosa.fft_frequencies(sr=SR, n_fft=4096)
    bands = 2 ** np.arange(np.log2(50), np.log2(10000), 1 / 3)
    lt = np.array([S[(f >= b) & (f < b * 2 ** (1 / 3))].mean() for b in bands]) + 1e-12
    mid, side = (y2[0] + y2[1]) / 2, (y2[0] - y2[1]) / 2
    fr = librosa.util.frame(y, frame_length=SR, hop_length=SR)
    return dict(
        chroma=ch.mean(1), tonic=key_tonic(ch.mean(1)),
        cens=librosa.feature.chroma_cens(y=y, sr=SR, hop_length=2205),
        tempo=float(np.atleast_1d(librosa.beat.beat_track(y=y, sr=SR)[0])[0]),
        melody=contour(voc),
        ltas=10 * np.log10(lt / lt.sum()),
        rolloff=float(np.median(librosa.feature.spectral_rolloff(S=np.sqrt(S), sr=SR, roll_percent=.85))),
        width=10 * np.log10(np.sum(side ** 2) / (np.sum(mid ** 2) + 1e-12) + 1e-6),
        lufs=meter.integrated_loudness(y2.T),
        crest=float(np.median(20 * np.log10(np.abs(fr).max(0) / (np.sqrt((fr ** 2).mean(0)) + 1e-9)))))


# ---------- distances --------------------------------------------------------------------------
def progr_sim(A, B, W=40):
    best = 0.0
    for sh in range(12):
        S = np.roll(B, sh, 0).T @ A
        for d in range(-S.shape[0] + W, S.shape[1] - W + 1):
            g = np.diagonal(S, d)
            if len(g) >= W:
                best = max(best, np.convolve(g, np.ones(W) / W, "valid").max())
    return best


def melody_dist(a, b):
    if len(a) < 10 or len(b) < 10:
        return np.nan
    D, wp = librosa.sequence.dtw(b[None], a[None], subseq=True, metric="cityblock")
    return float(D[-1].min() / len(b))


def fold(r):
    while r > 1.41: r /= 2
    while r < 0.71: r *= 2
    return r


def dist(fa, fb, era=None):
    d = dict(
        key=min((fa["tonic"] - fb["tonic"]) * 7 % 12, (fb["tonic"] - fa["tonic"]) * 7 % 12) / 6,
        chroma=1 - float(fa["chroma"] @ fb["chroma"] / np.linalg.norm(fa["chroma"]) / np.linalg.norm(fb["chroma"])),
        progr=1 - progr_sim(fa["cens"], fb["cens"]),
        tempo=abs(np.log2(fold(fa["tempo"] / fb["tempo"]))),
        melody=melody_dist(fa["melody"], fb["melody"]),
        ltas=float(np.mean(np.abs(fa["ltas"] - fb["ltas"]))),
        rolloff=abs(np.log2(fa["rolloff"] / fb["rolloff"])),
        width=abs(fa["width"] - fb["width"]),
        lufs=abs(fa["lufs"] - fb["lufs"]),
        crest=abs(fa["crest"] - fb["crest"]))
    d["era"] = float(np.abs(fa["era"] - fb["era"]).sum()) if "era" in fa and "era" in fb else np.nan
    return d


# ---------- era embedding (optional) -------------------------------------------------------------
def add_era(F):
    """Era-classifier probabilities per segment, written by scripts/m3_era.py."""
    p = W / f"era_probs{SUF}.csv"
    if not p.exists():
        return
    E = pd.read_csv(p, index_col="key").drop(columns="exp_year")
    for (k, m, c), f in F.items():
        key = f"{k}|{m}|{c}"
        if key in E.index:
            f["era"] = E.loc[key].values.astype(float)


# ---------- main ---------------------------------------------------------------------------------
def cached(name, fn):
    p = W / "feat" / f"{name}.pkl"
    if p.exists():
        return pickle.load(open(p, "rb"))
    f = fn()
    pickle.dump(f, open(p, "wb"))
    return f


def seg(y2, s):
    i0, i1 = int(s["c0"] * SR), int(s["c1"] * SR)
    return y2[:, i0:i1], np.concatenate([y2[:, :i0], y2[:, i1:]], 1)


def main():
    F = {}
    for k in SONGS:
        s = song(k)
        def fB():
            y2 = librosa.resample(fit(load(s["canvas"]), int(s["total"] * SR48)), orig_sr=SR48, target_sr=SR)
            B2, _ = seg(y2, s)
            voc, _ = librosa.load(f"work/chorus/{k}/htdemucs/chorus/vocals.wav", sr=SR)
            return feats(B2, voc)
        F[(k, "B", "-")] = cached(f"{k}_B", fB)
        if SET == "d3":                       # the B heard in the T and S tests
            for v in ["T", "S"]:
                sv = song(k, v)
                def fBv(sv=sv):
                    y2 = librosa.resample(fit(load(sv["canvas"]), int(sv["total"] * SR48)), orig_sr=SR48, target_sr=SR)
                    B2, _ = seg(y2, sv)
                    return feats(B2, np.zeros(B2.shape[1]))
                F[(k, f"B_{v}", "-")] = cached(f"{k}_B_{v}", fBv)
        for f in sorted(OUT.glob(f"{k}/*/cand*.wav")):
            m = f.parent.name
            if m == "K":
                continue
            s = song(k, m) if m in ("T", "S") and SET == "d3" else song(k)
            def fA(f=f, s=s):
                y2 = fit(librosa.resample(load(f), orig_sr=SR48, target_sr=SR), int(s["total"] * SR))
                voc, _ = demucs_split(f)
                voc = librosa.resample(voc.mean(0), orig_sr=SR48, target_sr=SR)
                voc = np.pad(voc, (0, max(0, y2.shape[1] - len(voc))))[:y2.shape[1]]
                _, A2 = seg(y2, s)
                _, Av = seg(voc[None], s)
                return feats(A2, Av[0])
            F[(k, m, f.stem)] = cached(f"{k}_{m}_{f.stem}", fA)
            print("feat", k, m, f.stem, flush=True)
    add_era(F)

    rows = []
    for (k, m, c), fa in F.items():
        if m.startswith("B"):
            continue
        d = dist(fa, F[(k, "B", "-")])
        dsh = [dist(fa, F[(o, "B", "-")]) for o in SONGS if o != k]
        heard = {f"h_{x}": v for x, v in dist(fa, F[(k, f"B_{m}", "-")]).items()} if m in ("T", "S") and SET == "d3" else {}
        rows.append(dict(song=k, method=m, cand=c, group=META.get(k, {}).get("group", ""), **d, **heard,
                         **{f"sh_{x}": np.nanmean([e[x] for e in dsh]) for x in ATTRS}))
    D = pd.DataFrame(rows)
    D.to_csv(W / f"rri_dist{SUF}.csv", index=False)

    # seeds first, then RRI per song, then mean/std over songs
    P = D.groupby(["song", "method"]).mean(numeric_only=True).reset_index()
    base = P[P.method == "M0"].set_index("song")
    # denominator floor: 10 % of the typical distance between unrelated A-B pairs, so an attribute that
    # A0 already matches (e.g. tempo, given in the text spec) does not blow up
    eps = {x: 0.1 * np.nanmedian(D[f"sh_{x}"]) if D[f"sh_{x}"].notna().any() else 1e-6 for x in ATTRS}
    R = []
    for _, r in P.iterrows():
        b = base.loc[r.song]
        R.append(dict(song=r.song, method=r.method, group=META.get(r.song, {}).get("group", ""),
                      **{f"rri_{x}": (b[x] - r[x]) / max(b[x], eps[x]) for x in ATTRS},
                      **{f"spec_{x}": r[f"sh_{x}"] - r[x] for x in ATTRS}))
    R = pd.DataFrame(R)
    R["rri_comp"] = R[[f"rri_{x}" for x in COMP]].mean(1)
    R["rri_prod"] = R[[f"rri_{x}" for x in PROD]].mean(1)
    R.to_csv(W / f"rri_per_song{SUF}.csv", index=False)
    S = R.drop(columns=["song", "group"]).groupby("method").agg(["mean", "std"]).round(3)
    S.to_csv(W / f"rri_summary{SUF}.csv")
    cols = [f"rri_{x}" for x in ATTRS if R[f"rri_{x}"].notna().any()] + ["rri_comp", "rri_prod"]
    print(R.groupby("method")[cols].mean().round(2).to_string())
    print(R.groupby("method")[[f"spec_{x}" for x in ATTRS if R[f"spec_{x}"].notna().any()]].mean().round(3).to_string())
    plot(R)


def plot(R):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    G = R.groupby("method")[["rri_comp", "rri_prod"]].agg(["mean", "sem"])
    fig, ax = plt.subplots(figsize=(6, 5))
    for m, r in G.iterrows():
        ax.errorbar(r[("rri_comp", "mean")], r[("rri_prod", "mean")], xerr=r[("rri_comp", "sem")],
                    yerr=r[("rri_prod", "sem")], fmt="o", capsize=3)
        ax.annotate(m, (r[("rri_comp", "mean")], r[("rri_prod", "mean")]), textcoords="offset points", xytext=(6, 4))
    ax.axhline(0, c="grey", lw=.5); ax.axvline(0, c="grey", lw=.5)
    ax.set_xlabel("composition RRI (key, chroma, progression)  → B's harmony kept")
    ax.set_ylabel("production RRI (LTAS, roll-off, width, LUFS, crest)  → B's sound copied")
    ax.set_title(f"Reference influence of B on A (mean ± s.e.m. over {R.song.nunique()} songs)")
    fig.tight_layout(); fig.savefig(W / f"rri_main{SUF}.png", dpi=150)


if __name__ == "__main__":
    main()
