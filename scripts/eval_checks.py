"""Follow-up checks on outputs/multi (mir env):

 1. M4 seams at its real edit points (c0 + 1 bar, c1 - 1 bar), since M4 repaints into B.
 2. Melody kept by `cover`: raw chroma accuracy with the best time lag (+-1.5 s), against a
    same-key chance level (B's vocal vs the M0 verse vocal of the same song, also best lag).
 3. REF waveform correlation with the best lag (+-30 ms): REF is cut from the original file,
    the canvas places B with rounding, so a few ms offset is expected.
Writes outputs/multi/eval_checks.json
"""
import json, sys
import numpy as np, librosa, mir_eval
sys.path.insert(0, "scripts")
from multi_methods import SONGS, OUT, song, demucs_split, load, fit, SR as SR48

SR = 22050


def pyin(y):
    f0, v, _ = librosa.pyin(y, fmin=70, fmax=800, sr=SR, hop_length=256)
    return np.where(v, f0, 0.0)


def rca_lag(fr, fe, max_lag=1.5):
    hop = 256 / SR
    t = np.arange(len(fr)) * hop
    best = 0.0
    for L in range(-int(max_lag / hop), int(max_lag / hop) + 1, 2):
        te = np.arange(len(fe)) * hop + L * hop
        cv = mir_eval.melody.to_cent_voicing(t, fr, te, fe)
        best = max(best, mir_eval.melody.raw_chroma_accuracy(*cv))
    return float(best)


def mfcc_jump_z(y, seams):
    M = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20, hop_length=512)
    fps = SR / 512
    n = int((len(y) / SR - 1) / 0.5) + 1
    F = np.array([M[1:, int(i * 0.5 * fps):int((i * 0.5 + 1) * fps)].mean(1) for i in range(n)])
    ts = np.arange(2, len(F)) * 0.5
    d = np.array([np.linalg.norm(F[i] - F[i - 2]) for i in range(2, len(F))])
    away = np.all([np.abs(ts - s) > 1.5 for s in seams], 0)
    rms = librosa.feature.rms(y=y, hop_length=512)[0]
    tt = librosa.frames_to_time(np.arange(len(rms)), sr=SR, hop_length=512)
    z = [float((d[np.argmin(abs(ts - s))] - d[away].mean()) / d[away].std()) for s in seams]
    db = [float(20 * np.log10(rms[(tt > s) & (tt < s + 1)].mean() / rms[(tt > s - 1) & (tt < s)].mean())) for s in seams]
    return z, db


res = {"M4_edit_seams": {}, "melody_lag": {}, "ref_wave_corr": {}}
for k in SONGS:
    s = song(k)
    c0, c1, bar = s["c0"], s["c1"], s["bar"]
    tot = int(s["total"] * SR)
    rows = []
    for c in range(1, 4):
        y = fit(librosa.resample(load(OUT / k / "M4" / f"cand{c}.wav"), orig_sr=SR48, target_sr=SR), tot).mean(0)
        z, db = mfcc_jump_z(y, [c0 + bar, c1 - bar])
        rows.append(dict(seam_z=float(np.mean(z)), seam_abs_dB=float(np.mean(np.abs(db)))))
    res["M4_edit_seams"][k] = {kk: float(np.mean([r[kk] for r in rows])) for kk in rows[0]}

    bv, _ = librosa.load(f"work/chorus/{k}/htdemucs/chorus/vocals.wav", sr=SR)
    fr = pyin(bv)
    mel = {}
    for name, path, a, b in [("K_cover_1.0", OUT / k / "K" / "cover_1.0.wav", 0, None),
                             ("M6_cand1", OUT / k / "M6" / "cand1.wav", c0, c1),
                             ("M7_cand1", OUT / k / "M7" / "cand1.wav", c0, c1),
                             ("M1_cand1", OUT / k / "M1" / "cand1.wav", c0, c1)]:
        v, _ = demucs_split(path)
        v = librosa.resample(v.mean(0), orig_sr=SR48, target_sr=SR)
        v = v[int(a * SR):int(b * SR) if b else None]
        mel[name] = rca_lag(fr, pyin(v))
    vs, ve = [r[1:] for r in s["reg"]["regions"] if r[0] == "verse"][0]
    v, _ = demucs_split(OUT / k / "M0" / "cand1.wav")
    v = librosa.resample(v.mean(0), orig_sr=SR48, target_sr=SR)[int(vs * SR):int(ve * SR)]
    mel["chance_same_key"] = rca_lag(fr, pyin(v))
    res["melody_lag"][k] = mel

    ref = fit(librosa.resample(load(OUT / k / "REF" / "cand1.wav"), orig_sr=SR48, target_sr=SR), tot).mean(0)
    can = fit(librosa.resample(load(s["canvas"]), orig_sr=SR48, target_sr=SR), tot).mean(0)
    i0, i1 = int(c0 * SR), int(c1 * SR)
    B = can[i0:i1]
    best = max((float(np.corrcoef(ref[i0 + L:i0 + L + len(B)], B)[0, 1]), L / SR * 1000) for L in range(-660, 661, 3))
    res["ref_wave_corr"][k] = dict(corr=best[0], lag_ms=best[1])
    print(k, res["M4_edit_seams"][k], mel, res["ref_wave_corr"][k])
json.dump(res, open(OUT / "eval_checks.json", "w"), indent=1)
