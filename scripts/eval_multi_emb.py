"""Embedding metrics for outputs/multi/<song>/<method>/cand*.wav (MERT + CLAP).

  mert_seam_z   MERT-v1-95M (mean of all layers) jump across each seam, z-scored against the
                song's own adjacent-window jumps (learned-feature version of seam_z)
  mert_gap      1 - cos(mean MERT of A sections, mean MERT of B chorus)  (style distance A-B)
  era_A, era_B  CLAP zero-shot "decade" probe: expected decade over {1980s,1990s,2000s,2020s}
                from softmax over prompt similarities; era_gap = era_A - era_B
  clap_text     CLAP cosine between A sections and the A caption (tags)

Run with the ACE-Step venv plus msclap in .cache/pylib:
    PYTHONPATH=.cache/pylib ~/ACE-Step-1.5/.venv/bin/python scripts/eval_multi_emb.py
"""
import glob, json, tempfile
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf, torch, torchaudio


def _load(path, *a, **k):        # torchaudio's ffmpeg backend is broken in this venv
    y, sr = sf.read(path, always_2d=True, dtype="float32")
    return torch.from_numpy(y.T.copy()), sr


torchaudio.load = _load
from msclap import CLAP
from transformers import AutoModel, Wav2Vec2FeatureExtractor

OUT = Path("outputs/multi")
SONGS = ["stand_up", "sailor", "old_love", "something"]
torch.manual_seed(0); np.random.seed(0)
mert = AutoModel.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True).cuda().eval()
fe = Wav2Vec2FeatureExtractor.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True)
MSR = fe.sampling_rate
clap = CLAP(model_fp=glob.glob(str(Path.home() / ".cache/huggingface/hub/models--microsoft--msclap/snapshots/*/CLAP_weights_2023.pth"))[0],
            version="2023", use_cuda=True)
DEC = np.array([1985, 1995, 2005, 2022])
era_txt = clap.get_text_embeddings(["a recording from the 1980s", "a recording from the 1990s",
                                    "a recording from the 2000s", "a modern recording from the 2020s"])
tmp = Path(tempfile.mkdtemp())


def mert_frames(y):
    x = torchaudio.functional.resample(torch.tensor(y), 48000, MSR)
    with torch.no_grad():
        h = mert(**{k: v.cuda() for k, v in fe(x.numpy(), sampling_rate=MSR, return_tensors="pt").items()},
                 output_hidden_states=True).hidden_states
    return torch.stack(h).mean(0)[0].cpu().numpy()        # (frames at 75 Hz, 768)


def clap_emb(y, a, b):
    """Mean CLAP embedding of up to 3 windows of 7 s inside [a, b] seconds."""
    L, paths = 7.0, []
    starts = np.linspace(a, max(a, b - L), 3) if b - a > L else [a]
    for i, s in enumerate(starts):
        p = tmp / f"w{i}.wav"
        sf.write(p, y[int(s * 48000):int(min(b, s + L) * 48000)], 48000)
        paths.append(str(p))
    e = clap.get_audio_embeddings(paths)
    return e.mean(0, keepdim=True)


def era(e):
    p = torch.softmax(clap.compute_similarity(e, era_txt)[0], 0).detach().cpu().numpy()
    return float((p * DEC).sum())


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


rows = []
for k in SONGS:
    reg = json.load(open(f"work/canvas/canvas_{k}_regions.json"))
    spec = json.load(open(f"specs/A_spec_{k}.json"))
    (c0, c1), total = reg["chorus_at"][0], reg["total_sec"]
    txt = clap.get_text_embeddings([spec["tags"]])
    for f in sorted(OUT.glob(f"{k}/*/cand*.wav")):
        y, sr = sf.read(f, always_2d=True, dtype="float32")
        y = y.mean(1)[:int(total * 48000)]
        H = mert_frames(y)
        fps = H.shape[0] / (len(y) / 48000)
        W = [H[int(t * fps):int((t + 1) * fps)].mean(0) for t in np.arange(0, len(y) / 48000 - 1, 0.5)]
        W = np.array(W)
        ts = np.arange(2, len(W)) * 0.5
        d = np.array([1 - cos(W[i], W[i - 2]) for i in range(2, len(W))])
        away = (np.abs(ts - c0) > 1.5) & (np.abs(ts - c1) > 1.5)
        z = [(d[np.argmin(abs(ts - s))] - d[away].mean()) / (d[away].std() + 1e-9) for s in (c0, c1)]
        iA = np.r_[0:int(c0 * fps), int(c1 * fps):H.shape[0]]
        mA, mB = H[iA].mean(0), H[int(c0 * fps):int(c1 * fps)].mean(0)
        eA, eB = clap_emb(y, 0, c0), clap_emb(y, c0, c1)
        tA = torch.nn.functional.cosine_similarity(eA, txt).item()
        rows.append(dict(song=k, method=f.parent.name, cand=f.stem, mert_seam_in_z=float(z[0]),
                         mert_seam_out_z=float(z[1]), mert_seam_z=float(np.mean(z)), mert_gap=1 - cos(mA, mB),
                         era_A=era(eA), era_B=era(eB), era_gap=era(eA) - era(eB), clap_text=tA))
        print(json.dumps({a: (round(b, 3) if isinstance(b, float) else b) for a, b in rows[-1].items()}))
pd.DataFrame(rows).to_csv(OUT / "eval_emb.csv", index=False)
print("wrote", OUT / "eval_emb.csv", len(rows))
