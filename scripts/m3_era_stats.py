"""Module 3: production statistics per era on the FMA era set (also the targets for Module 2's aging).

Per clip (30 s FMA preview, stereo, 22.05 kHz): level-normalised 1/3-octave LTAS, 85 % roll-off,
stereo width (side/mid dB), integrated LUFS, median 1 s crest factor, noise floor (10th-percentile
100 ms RMS relative to the median, dB).

Usage (mir env): python scripts/m3_era_stats.py fma|m4a
  -> work/era/prod_<ds>.csv (one row per clip), work/era/era_stats_<ds>.csv, work/era/era_stats_<ds>.png
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, librosa, pyloudnorm
from joblib import Parallel, delayed

SR = 22050
BANDS = 2 ** np.arange(np.log2(50), np.log2(10000), 1 / 3)


def prod(path):
    try:
        y2, _ = librosa.load(path, sr=SR, mono=False)
    except Exception:
        return None
    y2 = np.atleast_2d(y2)
    if y2.shape[0] == 1:
        y2 = np.repeat(y2, 2, 0)
    if y2.shape[1] < 5 * SR:
        return None
    y = y2.mean(0)
    S = np.abs(librosa.stft(y, n_fft=4096, hop_length=1024)) ** 2
    f = librosa.fft_frequencies(sr=SR, n_fft=4096)
    lt = np.array([S[(f >= b) & (f < b * 2 ** (1 / 3))].mean() for b in BANDS]) + 1e-12
    mid, side = (y2[0] + y2[1]) / 2, (y2[0] - y2[1]) / 2
    fr = librosa.util.frame(y, frame_length=SR, hop_length=SR)
    r = librosa.feature.rms(y=y, frame_length=2205, hop_length=2205)[0] + 1e-9
    d = dict(rolloff=float(np.median(librosa.feature.spectral_rolloff(S=np.sqrt(S), sr=SR, roll_percent=.85))),
             width=float(10 * np.log10(np.sum(side ** 2) / (np.sum(mid ** 2) + 1e-12) + 1e-6)),
             lufs=float(pyloudnorm.Meter(SR).integrated_loudness(y2.T)),
             crest=float(np.median(20 * np.log10(np.abs(fr).max(0) / (np.sqrt((fr ** 2).mean(0)) + 1e-9)))),
             noise=float(20 * np.log10(np.percentile(r, 10) / np.median(r))),
             mono=int(np.allclose(y2[0], y2[1], atol=1e-4)))
    d.update({f"ltas_{int(b)}": v for b, v in zip(BANDS, 10 * np.log10(lt / lt.sum()))})
    return d


DS = sys.argv[1] if len(sys.argv) > 1 else "fma"
M4A = Path.home() / "datasets/music4all/music4all/audios"
ORDER = {"fma": ["pre2000", "2000s", "2010s"], "m4a": ["60s70s", "80s", "90s", "2000s", "2010s"]}[DS]


def main():
    df = pd.read_csv(f"work/era/{DS}_era.csv")
    paths = ([Path(f"data/fma_era/{t:06d}.mp3") for t in df.track_id] if DS == "fma"
             else [M4A / f"{t}.mp3" for t in df.id])
    keep = [p.exists() for p in paths]
    df = df[keep].reset_index(drop=True)
    res = Parallel(n_jobs=16, batch_size=8)(delayed(prod)(p) for p, k in zip(paths, keep) if k)
    P = pd.concat([df, pd.DataFrame([r or {} for r in res])], axis=1).dropna(subset=["lufs"])
    P.to_csv(f"work/era/prod_{DS}.csv", index=False)
    cols = ["rolloff", "width", "lufs", "crest", "noise", "mono"]
    S = P.groupby("era")[cols].agg(["median", "mean", "std"]).round(2)
    S.to_csv(f"work/era/era_stats_{DS}.csv")
    print(P.era.value_counts().to_string())
    print(S.to_string())
    plot(P)


def plot(P):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = ORDER
    lt = [c for c in P.columns if c.startswith("ltas_")]
    fig, ax = plt.subplots(2, 3, figsize=(13, 7))
    for e in order:
        ax[0, 0].semilogx(BANDS, P[P.era == e][lt].median(), label=e)
    ax[0, 0].set_title("median LTAS (dB, level-normalised)"); ax[0, 0].legend(); ax[0, 0].set_xlabel("Hz")
    for a, c, lab in zip(ax.flat[1:], ["rolloff", "width", "lufs", "crest", "noise"],
                         ["85% roll-off (Hz)", "stereo width side/mid (dB)", "integrated LUFS",
                          "crest factor (dB)", "noise floor rel. median (dB)"]):
        a.boxplot([P[P.era == e][c].dropna() for e in order], labels=order, showfliers=False)
        a.set_title(lab)
    fig.tight_layout(); fig.savefig(f"work/era/era_stats_{DS}.png", dpi=130)


if __name__ == "__main__":
    main()
