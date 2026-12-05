"""Score every candidate in outputs/multi/<song>/<method>/cand*.wav (signal + ASR metrics).

Per candidate (A = generated sections, B = chorus region, seams at the chorus start/end):
  B kept       wave_corr (sampling), chroma_sim (frame-wise CENS cosine), melody RPA/RCA
               (pYIN on Demucs vocals vs B's vocal stem, mir_eval), chorus_WER (Whisper vs B lyrics)
  A quality    verse_WER (Whisper vs A verse lyrics), key_match, tempo ratio A/B
  copying      copy: max 4 s diagonal CENS similarity between A sections and B's chorus
               (best of 12 transpositions); copy_ctrl: same vs the other songs' choruses
  seams        seam_z: MFCC jump across each seam, z-scored against the song's own
               adjacent-window jumps; seam_dB: loudness step; seam_cent: brightness step (octaves)
  production   A-B gaps: level (dB), centroid (octaves), crest (dB), HF ratio, stereo width,
               ltas_gap (mean |dB| difference of level-normalised 1/3-octave spectra)
  artefacts    outro_noise_z: noisiness of the last 6 s vs the rest of the song
REF = the original song cut to the same layout (B's own music around its chorus), for scale.

Usage (mir env): python scripts/eval_multi.py   -> outputs/multi/eval_signal.csv
"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd, librosa, soundfile as sf, jiwer, mir_eval, whisper, torch
sys.path.insert(0, "scripts")
from multi_methods import SONGS, OUT, song, demucs_split, load, fit, SR as SR48

SR = 22050
asr = whisper.load_model("medium")
norm = lambda s: " ".join(re.sub(r"[^a-z' ]", " ", s.lower()).split())
NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def key_of(y):
    ch = librosa.feature.chroma_cqt(y=y, sr=SR).mean(1)
    sc = [(np.corrcoef(ch, np.roll(t, i))[0, 1], (i + (3 if m else 0)) % 12, f"{NAMES[i]} {'minor' if m else 'major'}")
          for i in range(12) for m, t in [(0, MAJ), (1, MIN)]]
    return max(sc)[1:]          # (relative-major tonic, name)


def tempo_of(y):
    return float(np.atleast_1d(librosa.beat.beat_track(y=y, sr=SR)[0])[0])


def fold(r):
    while r > 1.41: r /= 2
    while r < 0.71: r *= 2
    return r


def cens(y):
    return librosa.feature.chroma_cens(y=y, sr=SR, hop_length=2205)   # 10 frames/s


def copy_score(A, Bc, W=40):
    """Max mean cosine along any 4 s diagonal between chroma of A and B (best transposition)."""
    best = 0.0
    for sh in range(12):
        S = np.roll(Bc, sh, 0).T @ A          # CENS columns are unit norm
        if min(S.shape) < W:
            continue
        # running mean along diagonals
        for d in range(-S.shape[0] + W, S.shape[1] - W + 1):
            diag = np.diagonal(S, d)
            if len(diag) >= W:
                m = np.convolve(diag, np.ones(W) / W, "valid").max()
                best = max(best, m)
    return float(best)


def pyin(y):
    f0, v, _ = librosa.pyin(y, fmin=70, fmax=800, sr=SR, hop_length=256)
    t = librosa.times_like(f0, sr=SR, hop_length=256)
    return t, np.where(v, f0, 0.0)


def mfcc_frames(y, win=1.0, hop=0.5):
    M = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20, hop_length=512)
    fps = SR / 512
    n = int((len(y) / SR - win) / hop) + 1
    return np.array([M[1:, int(i * hop * fps):int((i * hop + win) * fps)].mean(1) for i in range(n)]), hop


def seam_stats(y, seams):
    F, hop = mfcc_frames(y)
    # jump between window [t-1, t] and [t, t+1] for every t on the 0.5 s grid
    ts = np.arange(2, len(F)) * hop
    d = np.array([np.linalg.norm(F[i] - F[i - 2]) for i in range(2, len(F))])
    away = np.ones(len(ts), bool)
    for s in seams:
        away &= np.abs(ts - s) > 1.5
    mu, sd = d[away].mean(), d[away].std() + 1e-9
    rms = librosa.feature.rms(y=y, hop_length=512)[0]
    cen = librosa.feature.spectral_centroid(y=y, sr=SR, hop_length=512)[0]
    tt = librosa.frames_to_time(np.arange(len(rms)), sr=SR, hop_length=512)
    out = []
    for s in seams:
        i = np.argmin(abs(ts - s))
        lo, hi = (tt > s - 1) & (tt < s), (tt > s) & (tt < s + 1)
        out.append(dict(z=float((d[i] - mu) / sd),
                        dB=float(20 * np.log10((rms[hi].mean() + 1e-9) / (rms[lo].mean() + 1e-9))),
                        cent=float(np.log2(np.median(cen[hi]) / np.median(cen[lo])))))
    return out


def prod(y2):
    """Production descriptors of a stereo segment (2, n) at SR."""
    m = y2.mean(0)
    S = np.abs(librosa.stft(m, n_fft=4096, hop_length=1024)) ** 2
    f = librosa.fft_frequencies(sr=SR, n_fft=4096)
    bands = 2 ** np.arange(np.log2(50), np.log2(10000), 1 / 3)
    lt = np.array([S[(f >= b) & (f < b * 2 ** (1 / 3))].mean() for b in bands]) + 1e-12
    lt = 10 * np.log10(lt / lt.sum())
    mid, side = (y2[0] + y2[1]) / 2, (y2[0] - y2[1]) / 2
    rms = np.sqrt(np.mean(m ** 2)) + 1e-9
    fr = librosa.util.frame(m, frame_length=SR, hop_length=SR)
    return dict(dB=20 * np.log10(rms),
                cent=float(np.median(librosa.feature.spectral_centroid(S=np.sqrt(S), sr=SR))),
                crest=float(np.median(20 * np.log10(np.abs(fr).max(0) / (np.sqrt((fr ** 2).mean(0)) + 1e-9)))),
                hf=float(S[f > 8000].sum() / S.sum()),
                width=float(np.sum(side ** 2) / (np.sum(mid ** 2) + 1e-9)), ltas=lt)


def noise_z(y):
    n = len(y) // SR
    X = []
    for i in range(n):
        x = y[i * SR:(i + 1) * SR]
        r = np.sqrt(np.mean(x ** 2)) + 1e-9
        S = np.abs(librosa.stft(x, n_fft=2048)) ** 2
        f = librosa.fft_frequencies(sr=SR, n_fft=2048)
        X.append([np.median(librosa.feature.spectral_flatness(S=S)), S[f > 8000].sum() / S.sum(),
                  -20 * np.log10(np.abs(x).max() / r)])
    X = np.array(X)
    Z = ((X - X.mean(0)) / (X.std(0) + 1e-9)).sum(1)
    return float(Z[-6:].mean() - Z[:-6].mean())


def wer(ref, audio):
    hyp = asr.transcribe(audio.astype(np.float32), language="en", condition_on_previous_text=False)["text"]
    return float(jiwer.wer(norm(ref), norm(hyp) or "x")), hyp.strip()


# --- per-song references --------------------------------------------------------------
refs = {}
for k in SONGS:
    s = song(k)
    Bst = librosa.resample(fit(load(s["canvas"]), int(s["total"] * SR48))[:, int(s["c0"] * SR48):int(s["c1"] * SR48)],
                           orig_sr=SR48, target_sr=SR)
    bvoc, _ = librosa.load(f"work/chorus/{k}/htdemucs/chorus/vocals.wav", sr=SR)
    lyr = s["lyrics"]
    refs[k] = dict(s=s, B=Bst.mean(0), B2=Bst, Bc=cens(Bst.mean(0)), f0=pyin(bvoc),
                   verse=lyr.split("[verse]")[1].split("[pre-chorus]")[0], chorus=s["chorus"],
                   key=key_of(Bst.mean(0)), tempo=tempo_of(Bst.mean(0)))
    # REF: the original song around its own chorus, same layout as the canvas
    info = json.load(open(f"work/chorus/{k}/B_info.json"))
    y, _ = librosa.load(info["source"], sr=SR48, mono=False)
    a = int((info["cut_sec"][0] - s["c0"]) * SR48)
    ref = y[:, a:a + int(s["total"] * SR48)]
    (OUT / k / "REF").mkdir(parents=True, exist_ok=True)
    sf.write(OUT / k / "REF" / "cand1.wav", ref.T, SR48)

rows = []
for k in SONGS:
    R, s = refs[k], refs[k]["s"]
    c0, c1 = s["c0"], s["c1"]
    others = [refs[o]["Bc"] for o in SONGS if o != k]
    for f in sorted(OUT.glob(f"{k}/*/cand*.wav")):
        m = f.parent.name
        y2 = librosa.resample(load(f), orig_sr=SR48, target_sr=SR)
        y2 = fit(y2, int(s["total"] * SR))
        y = y2.mean(0)
        i0, i1 = int(c0 * SR), int(c1 * SR)
        Bo = y[i0:i1]
        n = min(len(Bo), len(R["B"]))
        A = np.concatenate([y[:i0], y[i1:]])
        A2 = np.concatenate([y2[:, :i0], y2[:, i1:]], 1)
        voc, _ = demucs_split(f)
        voc = librosa.resample(voc.mean(0), orig_sr=SR48, target_sr=SR)
        voc = np.pad(voc, (0, max(0, len(y) - len(voc))))[:len(y)]
        # B kept
        Boc = cens(Bo)
        nn = min(Boc.shape[1], R["Bc"].shape[1])
        chroma_sim = float(np.mean(np.sum(Boc[:, :nn] * R["Bc"][:, :nn], 0)))
        t_ref, f_ref = R["f0"]
        t_est, f_est = pyin(voc[i0:i1])
        rpa = mir_eval.melody.raw_pitch_accuracy(*mir_eval.melody.to_cent_voicing(t_ref, f_ref, t_est, f_est)[0:4])
        rca = mir_eval.melody.raw_chroma_accuracy(*mir_eval.melody.to_cent_voicing(t_ref, f_ref, t_est, f_est)[0:4])
        cw, ch = wer(R["chorus"], voc[i0:i1])
        vs, ve = [r[1:] for r in s["reg"]["regions"] if r[0] == "verse"][0]
        vw, vh = (np.nan, "") if m == "REF" else wer(R["verse"], y[int(vs * SR):int(ve * SR)])
        # copying (A sections only)
        Ac = np.concatenate([cens(y[:i0]), cens(y[i1:])], 1)
        cp = copy_score(Ac, R["Bc"])
        cp_ctrl = float(np.mean([copy_score(Ac, o) for o in others]))
        # seams
        ss = seam_stats(y, [c0, c1])
        # production gap
        pa, pb = prod(A2), prod(y2[:, i0:i1])
        tonic_a, key_a = key_of(A)
        rows.append(dict(
            song=k, method=m, cand=f.stem,
            wave_corr=float(np.corrcoef(Bo[:n], R["B"][:n])[0, 1]), chroma_sim=chroma_sim,
            melody_RPA=float(rpa), melody_RCA=float(rca), chorus_WER=cw, chorus_heard=ch[:80],
            verse_WER=vw, verse_heard=vh[:80],
            key_A=key_a, key_match=int(tonic_a == R["key"][0]),
            tempo_ratio=fold(tempo_of(A) / R["tempo"]),
            copy=cp, copy_ctrl=cp_ctrl, copy_excess=cp - cp_ctrl,
            seam_in_z=ss[0]["z"], seam_out_z=ss[1]["z"], seam_z=(ss[0]["z"] + ss[1]["z"]) / 2,
            seam_in_dB=ss[0]["dB"], seam_out_dB=ss[1]["dB"],
            seam_abs_dB=(abs(ss[0]["dB"]) + abs(ss[1]["dB"])) / 2,
            seam_abs_cent=(abs(ss[0]["cent"]) + abs(ss[1]["cent"])) / 2,
            gap_dB=float(pa["dB"] - pb["dB"]), gap_cent_oct=float(np.log2(pa["cent"] / pb["cent"])),
            gap_crest=pa["crest"] - pb["crest"], gap_hf=pa["hf"] - pb["hf"], gap_width=pa["width"] - pb["width"],
            ltas_gap=float(np.mean(np.abs(pa["ltas"] - pb["ltas"]))),
            outro_noise_z=noise_z(y)))
        print(json.dumps({kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in rows[-1].items()
                          if kk not in ("chorus_heard", "verse_heard")}, default=float))
        pd.DataFrame(rows).to_csv(OUT / "eval_signal.csv", index=False)
print("wrote", OUT / "eval_signal.csv", len(rows))
