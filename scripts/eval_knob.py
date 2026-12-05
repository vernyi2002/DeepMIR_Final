"""Quote-strength curve: B's chorus re-performed by ACE-Step `cover` at strength 0.2 ... 1.0 (same seed).

For each strength: melody RPA/RCA vs B's vocal (pYIN on Demucs vocals), chroma similarity,
waveform correlation and Whisper WER against B's chorus lyrics.
Usage (mir env): python scripts/eval_knob.py -> outputs/multi/eval_knob.csv
"""
import re, sys
import numpy as np, pandas as pd, librosa, jiwer, mir_eval, whisper
sys.path.insert(0, "scripts")
from multi_methods import SONGS, OUT, demucs_split, song, SR as SR48

SR = 22050
asr = whisper.load_model("medium")
norm = lambda s: " ".join(re.sub(r"[^a-z' ]", " ", s.lower()).split())


def pyin(y):
    f0, v, _ = librosa.pyin(y, fmin=70, fmax=800, sr=SR, hop_length=256)
    return librosa.times_like(f0, sr=SR, hop_length=256), np.where(v, f0, 0.0)


rows = []
for k in SONGS:
    s = song(k)
    B, _ = librosa.load(f"work/chorus/{k}/chorus.wav", sr=SR)
    bv, _ = librosa.load(f"work/chorus/{k}/htdemucs/chorus/vocals.wav", sr=SR)
    tr, fr = pyin(bv)
    Bc = librosa.feature.chroma_cens(y=B, sr=SR, hop_length=2205)
    for st in [0.2, 0.4, 0.6, 0.8, 1.0]:
        f = OUT / k / "K" / f"cover_{st}.wav"
        y, _ = librosa.load(f, sr=SR)
        v, _ = demucs_split(f)
        v = librosa.resample(v.mean(0), orig_sr=SR48, target_sr=SR)
        te, fe = pyin(v)
        cv = mir_eval.melody.to_cent_voicing(tr, fr, te, fe)
        Yc = librosa.feature.chroma_cens(y=y, sr=SR, hop_length=2205)
        n = min(Bc.shape[1], Yc.shape[1])
        m = min(len(y), len(B))
        hyp = asr.transcribe(v.astype(np.float32), language="en", condition_on_previous_text=False)["text"]
        rows.append(dict(song=k, strength=st, melody_RPA=mir_eval.melody.raw_pitch_accuracy(*cv),
                         melody_RCA=mir_eval.melody.raw_chroma_accuracy(*cv),
                         chroma_sim=float(np.mean(np.sum(Bc[:, :n] * Yc[:, :n], 0))),
                         wave_corr=float(np.corrcoef(y[:m], B[:m])[0, 1]),
                         chorus_WER=float(jiwer.wer(norm(s["chorus"]), norm(hyp) or "x")), heard=hyp.strip()[:80]))
        print(rows[-1])
pd.DataFrame(rows).to_csv(OUT / "eval_knob.csv", index=False)
