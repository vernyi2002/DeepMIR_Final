"""Module 3: MERT-v1-95M clip embeddings (time-mean of every hidden layer -> (13, 768) per clip).

  fma  every clip in work/era/fma_era.csv found in data/fma_era/  -> work/era/mert_fma.npz (X, track_id)
  m4a  every clip in work/era/m4a_era.csv found in ~/datasets/music4all/music4all/audios/ -> work/era/mert_m4a.npz (X, id)
  rri  B chorus and the A sections of every outputs/multi candidate -> work/m3/mert_rri.npz (X, key)
Long segments are cut into <= 30 s windows (the length of the training clips) and averaged.

Run with the ACE-Step venv (MERT only loads there):
    PYTHONPATH=.cache/pylib ~/ACE-Step-1.5/.venv/bin/python scripts/m3_mert.py fma|m4a|rri   (M3_SET=d3 for D3)
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, librosa, torch
from transformers import AutoModel, Wav2Vec2FeatureExtractor

mert = AutoModel.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True).cuda().eval()
fe = Wav2Vec2FeatureExtractor.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True)
MSR = fe.sampling_rate      # 24 kHz


def embed(y):
    """y: mono at MSR -> (13, 768)."""
    win = 30 * MSR
    out = []
    for i in range(0, max(1, len(y) - MSR), win):
        x = y[i:i + win]
        if len(x) < 3 * MSR and out:
            break
        inp = fe(x, sampling_rate=MSR, return_tensors="pt")
        with torch.no_grad():
            h = mert(**{k: v.cuda() for k, v in inp.items()}, output_hidden_states=True).hidden_states
        out.append(torch.stack(h)[:, 0].mean(1).cpu().numpy())
    return np.mean(out, 0).astype(np.float32)


def clips(csv, col, path, out):
    df = pd.read_csv(csv)
    X, ids = [], []
    for i, tid in enumerate(df[col]):
        p = Path(path(tid))
        if not p.exists():
            continue
        try:
            y, _ = librosa.load(p, sr=MSR, mono=True)
        except Exception as e:           # a few FMA mp3s are corrupt
            print(tid, "load failed", e); continue
        if len(y) < 5 * MSR:
            continue
        X.append(embed(y)); ids.append(tid)
        if i % 200 == 0:
            print(i, len(ids), flush=True)
    np.savez(out, X=np.stack(X), **{col: np.array(ids)})
    print("saved", len(ids))


def fma():
    clips("work/era/fma_era.csv", "track_id", lambda t: f"data/fma_era/{t:06d}.mp3", "work/era/mert_fma.npz")


def m4a():
    d = Path.home() / "datasets/music4all/music4all/audios"
    clips("work/era/m4a_era.csv", "id", lambda t: d / f"{t}.mp3", "work/era/mert_m4a.npz")


def rri():
    """M3_SET=d3: outputs/d3 and work/m3_d3, plus the B heard in the T and S tests (keys k|B_T|-, k|B_S|-)."""
    import os
    sys.path.insert(0, "scripts")
    from multi_methods import load, fit, SR
    SET = os.environ.get("M3_SET", "multi")
    if SET == "d3":
        from d3_gen import SONGS, OUT, song
    else:
        from multi_methods import SONGS, OUT, song
    W = Path("work/m3" if SET == "multi" else f"work/m3_{SET}")
    X, keys = [], []

    def cut(path, s, part):
        y = fit(load(path), int(s["total"] * SR)).mean(0)
        i0, i1 = int(s["c0"] * SR), int(s["c1"] * SR)
        x = y[i0:i1] if part == "B" else np.concatenate([y[:i0], y[i1:]])
        return embed(librosa.resample(x, orig_sr=SR, target_sr=MSR))

    for k in SONGS:
        s = song(k)
        X.append(cut(s["canvas"], s, "B")); keys.append(f"{k}|B|-")
        if SET == "d3":
            for v in ["T", "S"]:
                sv = song(k, v)
                X.append(cut(sv["canvas"], sv, "B")); keys.append(f"{k}|B_{v}|-")
        for f in sorted(OUT.glob(f"{k}/*/cand*.wav")):
            m = f.parent.name
            if m == "K":
                continue
            sm = song(k, m) if SET == "d3" and m in ("T", "S") else s
            X.append(cut(f, sm, "A")); keys.append(f"{k}|{m}|{f.stem}")
        print(k, len(keys), flush=True)
    W.mkdir(parents=True, exist_ok=True)
    np.savez(W / "mert_rri.npz", X=np.stack(X), key=np.array(keys))


if __name__ == "__main__":
    {"fma": fma, "m4a": m4a, "rri": rri}[sys.argv[1]]()
