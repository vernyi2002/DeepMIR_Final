"""Module 3: predict the era (decade probabilities + expected year) of audio files with the fine-tuned MERT
era classifier. Standalone: needs only the model folder (model.pt + result.json, from the shared drive),
not the Music4All data or the rest of this repo.

Model: MERT-v1-95M, top 8 layers fine-tuned on Music4All (LP-FT, see scripts/m3_era_ft.py), 5 classes
60s70s / 80s / 90s / 2000s / 2010s; 56 % balanced accuracy on unseen artists (chance 20 %), 82 % within one
decade. exp_year = probabilities . [1972, 1985, 1995, 2005, 2015]: a soft "sounds like year X", not a date.
Each file is cut into 30 s windows (the last one right-aligned); logits are averaged over windows.

Setup:  pip install torch "transformers==4.57.*" librosa soundfile pandas
        (MERT-v1-95M, ~380 MB, is downloaded from Hugging Face on the first run)
Usage:  python scripts/m3_predict_year.py --model m3_era_model song1.wav song2.mp3 some_folder/ [--out years.csv]
Python: from m3_predict_year import EraPredictor; EraPredictor("m3_era_model").predict("a.wav")
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, librosa
from transformers import AutoModel

SR, WIN = 24000, 30
ORDER = ["60s70s", "80s", "90s", "2000s", "2010s"]
YEAR = np.array([1972, 1985, 1995, 2005, 2015])
AUDIO = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


class EraNet(nn.Module):                                    # same as scripts/m3_era_ft.py
    def __init__(self, k, n_cls=5):
        super().__init__()
        self.mert = AutoModel.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True)
        self.w = nn.Parameter(torch.zeros(13))
        self.head = nn.Sequential(nn.LayerNorm(768), nn.Dropout(0.2), nn.Linear(768, n_cls))

    def forward(self, x):
        x = (x - x.mean(1, keepdim=True)) / torch.sqrt(x.var(1, keepdim=True) + 1e-7)
        hs = torch.stack(self.mert(x, output_hidden_states=True).hidden_states)
        return self.head((torch.softmax(self.w, 0)[:, None, None, None] * hs).sum(0).mean(1))


class EraPredictor:
    def __init__(self, model_dir, device=None):
        cfg = json.load(open(Path(model_dir) / "result.json"))
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = EraNet(cfg["layers"])
        self.net.load_state_dict(torch.load(Path(model_dir) / "model.pt", map_location="cpu"), strict=False)
        self.net.to(self.dev).eval()

    @torch.no_grad()
    def predict_array(self, y, sr):
        """Mono or (channels, n) float array at any sample rate -> dict of class probabilities + exp_year."""
        y = np.asarray(y, np.float32)
        y = librosa.resample(y.mean(0) if y.ndim == 2 else y, orig_sr=sr, target_sr=SR)
        L = WIN * SR
        st = list(range(0, max(len(y) - L, 0) + 1, L))
        if len(y) > L and st[-1] + L < len(y):
            st.append(len(y) - L)
        W = torch.tensor(np.stack([y[s:s + L] for s in st]), device=self.dev)
        with torch.autocast(self.dev, dtype=torch.bfloat16, enabled=self.dev == "cuda"):
            lg = torch.cat([self.net(W[i:i + 4]) for i in range(0, len(W), 4)]).float()
        p = torch.softmax(lg.mean(0), 0).cpu().numpy()
        return {**dict(zip(ORDER, p.round(4))), "exp_year": round(float(p @ YEAR), 1)}

    def predict(self, path):
        y, sr = librosa.load(path, sr=None, mono=False)
        return self.predict_array(y, sr)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="folder with model.pt + result.json")
    ap.add_argument("inputs", nargs="+", help="audio files or folders")
    ap.add_argument("--out", help="write a CSV here")
    a = ap.parse_args()
    files = [f for i in map(Path, a.inputs)
             for f in (sorted(x for x in i.rglob("*") if x.suffix.lower() in AUDIO) if i.is_dir() else [i])]
    P = EraPredictor(a.model)
    rows = []
    for f in files:
        rows.append({"file": str(f), **P.predict(f)})
        print(f"{rows[-1]['exp_year']:7.1f}  {f}", flush=True)
    if a.out:
        pd.DataFrame(rows).to_csv(a.out, index=False)
