"""Module 3 baseline: zero-shot CLAP era prediction on the FMA era test artists (no training).

Prompts "a recording from the 1970s/1980s/1990s" -> pre2000, "...2000s" -> 2000s, "...2010s" -> 2010s;
the class score is the summed softmax probability. Writes work/era/clap_zeroshot.json.

    PYTHONPATH=.cache/pylib ~/ACE-Step-1.5/.venv/bin/python scripts/m3_clap_era.py
"""
import glob, json, tempfile
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf, librosa, torch, torchaudio


def _load(path, *a, **k):
    y, sr = sf.read(path, always_2d=True, dtype="float32")
    return torch.from_numpy(y.T.copy()), sr


torchaudio.load = _load
from msclap import CLAP
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

ORDER = ["pre2000", "2000s", "2010s"]
clap = CLAP(model_fp=glob.glob(str(Path.home() / ".cache/huggingface/hub/models--microsoft--msclap/snapshots/*/CLAP_weights_2023.pth"))[0],
            version="2023", use_cuda=True)
txt = clap.get_text_embeddings([f"a recording from the {d}" for d in ["1970s", "1980s", "1990s", "2000s", "2010s"]])
groups = [[0, 1, 2], [3], [4]]
tmp = Path(tempfile.mkdtemp())

df = pd.read_csv("work/era/fma_era.csv")
df = df[df.split == "test"]
y, p = [], []
for tid, era in zip(df.track_id, df.era):
    f = Path(f"data/fma_era/{tid:06d}.mp3")
    if not f.exists():
        continue
    try:
        a, sr = librosa.load(f, sr=44100, mono=True)
    except Exception:
        continue
    w = tmp / "x.wav"; sf.write(w, a, sr)
    e = clap.get_audio_embeddings([str(w)])
    pr = torch.softmax(clap.compute_similarity(e, txt)[0], 0).detach().cpu().numpy()
    p.append(int(np.argmax([pr[g].sum() for g in groups]))); y.append(ORDER.index(era))
out = dict(n=len(y), bal_acc=balanced_accuracy_score(y, p), confusion=confusion_matrix(y, p).tolist())
print(out)
json.dump(out, open("work/era/clap_zeroshot.json", "w"), indent=1, default=float)
