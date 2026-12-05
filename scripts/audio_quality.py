"""Check a song (or a cut of it) for distortion / noise, per 1 s frame.

Measures, per frame:
  clip_pct   share of samples at >= 0.99 full scale (hard clipping)
  crest_dB   peak / RMS; low crest = squashed or saturated
  flatness   spectral flatness (0 tonal ... 1 white noise)
  hf_ratio   energy above 8 kHz / total (hiss, fuzz, distortion harmonics)
and compares the cut region with the rest of the song (z-scores against the song's own frames).

Usage (mir env):
    python scripts/audio_quality.py "data/B_era/Pitchman - Route 13 (1993).mp3" 193.26 218.26 [--plot out.png]
"""
import argparse, json
import numpy as np, librosa

p = argparse.ArgumentParser()
p.add_argument("song")
p.add_argument("start", type=float)
p.add_argument("end", type=float)
p.add_argument("--json")
args = p.parse_args()

SR = 44100
y, _ = librosa.load(args.song, sr=SR, mono=False)
y = np.atleast_2d(y)
mono = y.mean(0)
F = SR
n = len(mono) // F
rows = []
for i in range(n):
    x = mono[i * F:(i + 1) * F]
    xs = y[:, i * F:(i + 1) * F]
    rms = np.sqrt(np.mean(x ** 2)) + 1e-9
    if rms < 1e-3:
        continue
    S = np.abs(librosa.stft(x, n_fft=2048, hop_length=512)) ** 2
    f = librosa.fft_frequencies(sr=SR, n_fft=2048)
    rows.append(dict(t=i,
                     clip_pct=float((np.abs(xs) >= 0.99).mean() * 100),
                     crest_dB=float(20 * np.log10(np.abs(x).max() / rms)),
                     flatness=float(np.median(librosa.feature.spectral_flatness(S=S))),
                     hf_ratio=float(S[f > 8000].sum() / S.sum())))
keys = ["clip_pct", "crest_dB", "flatness", "hf_ratio"]
A = {k: np.array([r[k] for r in rows]) for k in keys}
t = np.array([r["t"] for r in rows])
inside = (t >= args.start) & (t < args.end - 1)
out = {}
for k in keys:
    mu, sd = A[k][~inside].mean(), A[k][~inside].std() + 1e-9
    out[k] = dict(cut=round(float(A[k][inside].mean()), 4), rest=round(float(mu), 4),
                  z=round(float((A[k][inside].mean() - mu) / sd), 2))
# Where is the song noisiest? 10 s blocks ranked by hf_ratio + flatness z
z = sum((A[k] - A[k].mean()) / (A[k].std() + 1e-9) for k in ["flatness", "hf_ratio"]) - \
    (A["crest_dB"] - A["crest_dB"].mean()) / (A["crest_dB"].std() + 1e-9)
blocks = {}
for ti, zi in zip(t, z):
    blocks.setdefault(int(ti // 10) * 10, []).append(zi)
worst = sorted(((round(float(np.mean(v)), 2), b) for b, v in blocks.items()), reverse=True)[:3]
res = dict(song=args.song, cut=[args.start, args.end], duration=round(len(mono) / SR, 1),
           metrics=out, noisiest_10s_blocks=[dict(start=b, noise_z=s) for s, b in worst],
           curve=dict(t=t.tolist(), noise_z=[round(float(v), 2) for v in z]))
print(json.dumps({k: v for k, v in res.items() if k != "curve"}, indent=1))
if args.json:
    json.dump(res, open(args.json, "w"))
