"""Suggest chorus candidates in a song and export them as clips to listen to.

Method: beat-synchronous Laplacian structural segmentation (McFee & Ellis 2014).
Sections are clustered into labels; the chorus is usually the label that
repeats most often and is loudest. Boundaries are snapped to beats.

Usage:
    python scripts/find_chorus.py "data/B/Jonathan Coulton - Code Monkey.mp3" work/chorus_candidates
    (optional 3rd arg: number of section types k, default 5)
"""
import json
import sys
from pathlib import Path

import numpy as np
import scipy
import scipy.ndimage
import sklearn.cluster
import librosa
import soundfile as sf

audio_path = Path(sys.argv[1])
out_root = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("work/chorus_candidates")
K = int(sys.argv[3]) if len(sys.argv) > 3 else 5
out_dir = out_root / audio_path.stem
out_dir.mkdir(parents=True, exist_ok=True)

SR = 22050
y_full, sr_full = librosa.load(audio_path, sr=44100, mono=False)
y = librosa.to_mono(y_full) if y_full.ndim > 1 else y_full
y = librosa.resample(y, orig_sr=44100, target_sr=SR)

# --- Beats -------------------------------------------------------------------
tempo, beats = librosa.beat.beat_track(y=y, sr=SR, trim=False)
tempo = float(np.atleast_1d(tempo)[0])
beat_times = librosa.frames_to_time(beats, sr=SR)

# --- Features ----------------------------------------------------------------
BINS_PER_OCTAVE = 36
C = librosa.amplitude_to_db(
    np.abs(librosa.cqt(y=y, sr=SR, bins_per_octave=BINS_PER_OCTAVE, n_bins=7 * BINS_PER_OCTAVE)),
    ref=np.max)
Csync = librosa.util.sync(C, beats, aggregate=np.median)
mfcc = librosa.feature.mfcc(y=y, sr=SR)
Msync = librosa.util.sync(mfcc, beats)
rms = librosa.feature.rms(y=y)[0]
Rsync = librosa.util.sync(rms[np.newaxis, :], beats)[0]

# --- Recurrence + path graph (Laplacian segmentation) ------------------------
R = librosa.segment.recurrence_matrix(Csync, width=3, mode="affinity", sym=True)
df = librosa.segment.timelag_filter(scipy.ndimage.median_filter)
Rf = df(R, size=(1, 7))

path_distance = np.sum(np.diff(Msync, axis=1) ** 2, axis=0)
sigma = np.median(path_distance)
path_sim = np.exp(-path_distance / sigma)
R_path = np.diag(path_sim, k=1) + np.diag(path_sim, k=-1)

deg_path = np.sum(R_path, axis=1)
deg_rec = np.sum(Rf, axis=1)
mu = deg_path.dot(deg_path + deg_rec) / np.sum((deg_path + deg_rec) ** 2)
A = mu * Rf + (1 - mu) * R_path

L = scipy.sparse.csgraph.laplacian(A, normed=True)
evals, evecs = scipy.linalg.eigh(L)
evecs = scipy.ndimage.median_filter(evecs, size=(9, 1))
Cnorm = np.cumsum(evecs ** 2, axis=1) ** 0.5
X = evecs[:, :K] / (Cnorm[:, K - 1:K] + 1e-9)
labels = sklearn.cluster.KMeans(n_clusters=K, n_init=10, random_state=0).fit_predict(X)

# --- Segments ----------------------------------------------------------------
# Feature column i covers beat_times[i-1]..beat_times[i] (sync adds a leading segment)
n = len(labels)
col_times = np.concatenate([[0.0], beat_times, [len(y) / SR]])[: n + 1]
bounds = [0] + [i for i in range(1, n) if labels[i] != labels[i - 1]] + [n]
segments = []
for a, b in zip(bounds[:-1], bounds[1:]):
    t0, t1 = float(col_times[a]), float(col_times[min(b, len(col_times) - 1)])
    segments.append({"label": int(labels[a]), "start": t0, "end": t1,
                     "dur": t1 - t0, "n_beats": b - a,
                     "loudness": float(np.mean(Rsync[a:b]))})
segments = [s for s in segments if s["dur"] >= 4.0]   # drop tiny fragments

# --- Score labels: repeated, long enough, loud --------------------------------
song_loud = np.mean(Rsync)
scores = []
for lab in sorted({s["label"] for s in segments}):
    segs = [s for s in segments if s["label"] == lab and s["dur"] >= 8.0]
    if not segs:
        continue
    reps = len(segs)
    mean_dur = np.mean([s["dur"] for s in segs])
    loud = np.mean([s["loudness"] for s in segs]) / (song_loud + 1e-9)
    dur_ok = 1.0 if 8 <= mean_dur <= 45 else 0.5
    score = reps * loud * dur_ok
    scores.append((score, lab, reps, mean_dur, loud))
scores.sort(reverse=True)

# --- Export clips -------------------------------------------------------------
result = {"file": str(audio_path), "tempo_bpm": round(tempo, 1), "k": K,
          "candidates": [], "all_segments": []}
print(f"\n{audio_path.name}  |  tempo ~{tempo:.1f} BPM  |  {len(segments)} sections\n")
print("Section map (label: start-end):")
for s in segments:
    print(f"  [{s['label']}] {s['start']:6.1f} - {s['end']:6.1f}s  ({s['dur']:4.1f}s)")
    result["all_segments"].append({k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items()})

print("\nChorus candidates (best first):")
for rank, (score, lab, reps, mean_dur, loud) in enumerate(scores[:3], 1):
    segs = [s for s in segments if s["label"] == lab and s["dur"] >= 8.0]
    best = max(segs, key=lambda s: s["loudness"])          # loudest occurrence
    a = int(best["start"] * 44100)
    b = int(best["end"] * 44100)
    clip = y_full[..., a:b]
    name = f"cand{rank}_label{lab}_{best['start']:.1f}-{best['end']:.1f}s.wav"
    sf.write(out_dir / name, clip.T if clip.ndim > 1 else clip, 44100)
    times = ", ".join(f"{s['start']:.1f}-{s['end']:.1f}" for s in segs)
    print(f"  #{rank} label {lab}: repeats {reps}x, ~{mean_dur:.1f}s, loudness x{loud:.2f}"
          f"  -> {name}\n       occurrences: {times}")
    result["candidates"].append({"rank": rank, "label": int(lab), "repeats": reps,
                                 "mean_dur": round(float(mean_dur), 1),
                                 "rel_loudness": round(float(loud), 2),
                                 "clip": name,
                                 "occurrences": [[round(s["start"], 2), round(s["end"], 2)] for s in segs]})

json.dump(result, open(out_dir / "candidates.json", "w"), indent=2)
print(f"\nClips + candidates.json saved in {out_dir}")
