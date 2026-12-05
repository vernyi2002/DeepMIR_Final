"""Score repaint candidates: chorus kept, verse lyrics, A-vs-B production gap, seam jumps.

Usage (mir env): python scripts/eval_cross_era.py outputs/route13 work/canvas/canvas_route13.wav specs/A_lyrics_route13.txt
"""
import json, re, sys
from pathlib import Path
import numpy as np, librosa, jiwer, whisper

out, canvas, lyr_path = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
reg = json.load(open(canvas.replace(".wav", "_regions.json")))
(c0, c1), = reg["chorus_at"]
SR = 22050
ref, _ = librosa.load(canvas, sr=SR)
lyr = open(lyr_path).read()
verse_ref = lyr.split("[verse]")[1].split("[pre-chorus]")[0]
norm = lambda s: re.sub(r"[^a-z' ]", " ", s.lower()).split()
model = whisper.load_model("medium")

def seg(y, a, b): return y[int(a * SR):int(b * SR)]
def db(x): return float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9))
def centroid(x): return float(np.median(librosa.feature.spectral_centroid(y=x, sr=SR)))

rows = []
for f in sorted(out.glob("cand*.wav")):
    y, _ = librosa.load(f, sr=SR)
    a, b = seg(y, c0 + .5, c1 - .5), seg(ref, c0 + .5, c1 - .5)
    corr = float(np.corrcoef(a[:len(b)], b[:len(a)])[0, 1])
    v_s, v_e = [r[1:] for r in reg["regions"] if r[0] == "verse"][0]
    hyp = model.transcribe(seg(y, v_s, v_e), language="en", condition_on_previous_text=False)["text"]
    wer = jiwer.wer(" ".join(norm(verse_ref)), " ".join(norm(hyp)) or "x")
    A = np.concatenate([seg(y, 0, c0), seg(y, c1, len(y) / SR)])
    B = seg(y, c0, c1)
    rms = librosa.feature.rms(y=y, hop_length=512)[0]
    t = librosa.frames_to_time(np.arange(len(rms)), sr=SR, hop_length=512)
    def jump(s):  # loudness step across the seam: 1 s before vs 1 s after
        lo, hi = rms[(t > s - 1) & (t < s)], rms[(t > s) & (t < s + 1)]
        return round(float(20 * np.log10((hi.mean() + 1e-9) / (lo.mean() + 1e-9))), 1)
    tempo = lambda x: round(float(np.atleast_1d(librosa.beat.beat_track(y=x, sr=SR)[0])[0]), 1)
    rows.append(dict(cand=f.stem, chorus_corr=round(corr, 3), verse_WER=round(wer, 2),
                     verse_heard=hyp.strip()[:70], A_dB=round(db(A), 1), B_dB=round(db(B), 1),
                     A_centroid=round(centroid(A)), B_centroid=round(centroid(B)),
                     tempo_A=tempo(seg(y, 0, c0)), tempo_B=tempo(B),
                     seam_in_dB=jump(c0), seam_out_dB=jump(c1)))
for r in rows: print(json.dumps(r))
json.dump(rows, open(out / "eval.json", "w"), indent=2)
