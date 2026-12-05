"""Module 3: fine-tune MERT-v1-95M end to end as the era classifier (stronger than the linear probe).

Data: the Music4All era subset (work/era/m4a_era.csv; 5 classes 60s70s/80s/90s/2000s/2010s; artist-level
train/val/test, the same split as the probe in scripts/m3_era.py).
Model: MERT with its top K transformer layers trainable (lower layers and the CNN frozen), a learned
softmax-weighted sum of all 13 hidden states, time-mean pooling, LayerNorm + dropout + linear head.
Training is LP-FT (Kumar et al. 2022): phase 1 fits the layer weights + head with the backbone frozen, on the
cached time-mean MERT features (work/era/mert_m4a.npz; this is the linear probe), phase 2 fine-tunes the top
K layers from that start (AdamW, backbone --lr, head 10x, cosine, bf16) on --crop s windows (30 = whole clip).
Class-weighted cross-entropy; the phase-1 state counts as "epoch -1" in model selection on val balanced
accuracy. Evaluation averages logits over --crop s windows. Cross-dataset: all FMA era clips, predictions
folded to pre2000/2000s/2010s. (A first run with plain fine-tuning on 10 s crops, no LP phase, scored below the
probe: work/era/ft/L4_s0.)

Usage (ACE-Step venv, from the project root):
  PYTHONPATH=.cache/pylib ~/ACE-Step-1.5/.venv/bin/python scripts/m3_era_ft.py cache
  ... m3_era_ft.py train --layers 4 --seed 0         -> work/era/ft/LPFT_L4_c30_s0/{model.pt,result.json}
  ... m3_era_ft.py apply --run work/era/ft/LPFT_L4_c30_s0   -> era_probs_ft.csv in work/m3 and work/m3_d3
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, librosa, soundfile as sf
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from transformers import AutoModel

SR, CLIP, CROP = 24000, 30, 10
ORDER = ["60s70s", "80s", "90s", "2000s", "2010s"]
YEAR = np.array([1972, 1985, 1995, 2005, 2015])
FOLD = np.array([0, 0, 0, 1, 2])
M4A = Path.home() / "datasets/music4all/music4all/audios"
CACHE = Path("work/era/m4a_24k_int16.npy")


def read(path, n=CLIP * SR):
    try:
        y, sr = sf.read(path, dtype="float32", always_2d=True)
        y = librosa.resample(y.mean(1), orig_sr=sr, target_sr=SR)
    except Exception:
        return np.zeros(n, np.int16)
    y = y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))
    return (np.clip(y, -1, 1) * 32767).astype(np.int16)


def cache():
    df = pd.read_csv("work/era/m4a_era.csv")
    X = np.lib.format.open_memmap(CACHE, mode="w+", dtype=np.int16, shape=(len(df), CLIP * SR))
    for i in range(0, len(df), 512):
        X[i:i + 512] = np.stack(Parallel(n_jobs=24)(delayed(read)(M4A / f"{t}.mp3") for t in df.id[i:i + 512]))
        print(i, flush=True)
    X.flush()
    print("cached", X.shape)


class EraNet(nn.Module):
    def __init__(self, k, n_cls=5):
        super().__init__()
        self.mert = AutoModel.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True)
        for p in self.mert.parameters():
            p.requires_grad = False
        for layer in self.mert.encoder.layers[12 - k:]:
            for p in layer.parameters():
                p.requires_grad = True
        self.w = nn.Parameter(torch.zeros(13))
        self.head = nn.Sequential(nn.LayerNorm(768), nn.Dropout(0.2), nn.Linear(768, n_cls))

    def forward(self, x):                                   # x: (B, samples) float
        x = (x - x.mean(1, keepdim=True)) / torch.sqrt(x.var(1, keepdim=True) + 1e-7)
        hs = torch.stack(self.mert(x, output_hidden_states=True).hidden_states)     # (13, B, T, 768)
        h = (torch.softmax(self.w, 0)[:, None, None, None] * hs).sum(0).mean(1)
        return self.head(h)


def windows(y, sec=CROP):
    """(n,) -> (k, sec*SR) non-overlapping windows (last one right-aligned); shorter input is used as is."""
    L, hop = sec * SR, sec * SR
    if len(y) <= L:
        return y[None]
    st = list(range(0, len(y) - L + 1, hop))
    if st[-1] + L < len(y):
        st.append(len(y) - L)
    return np.stack([y[s:s + L] for s in st])


@torch.no_grad()
def predict(model, clips, bs=8, sec=CROP):
    """clips: list of float arrays -> mean logits over sec-s windows -> softmax probs (n, 5)."""
    model.eval()
    out = []
    for y in clips:
        W = torch.tensor(windows(y, sec), dtype=torch.float32).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = torch.cat([model(W[i:i + bs]) for i in range(0, len(W), bs)]).float()
        out.append(torch.softmax(lg.mean(0), 0).cpu().numpy())
    return np.stack(out)


def evaluate(model, X, idx, y, sec=CROP):
    p = predict(model, [X[i].astype(np.float32) / 32767 for i in idx], sec=sec)
    pr = p.argmax(1)
    return dict(bal_acc=balanced_accuracy_score(y, pr), within1=float(np.mean(np.abs(pr - y) <= 1)),
                confusion=confusion_matrix(y, pr, labels=range(5)).tolist()), p


def linear_probe_phase(model, df, y, tr, va, cw, steps=3000):
    """Phase 1: layer weights + head on cached time-mean MERT features (backbone untouched)."""
    Z = np.load("work/era/mert_m4a.npz")
    pos = {t: i for i, t in enumerate(Z["id"])}
    F = torch.tensor(Z["X"][[pos[t] for t in df.id]], dtype=torch.float32).cuda()     # (N, 13, 768)
    params = [model.w] + list(model.head.parameters())
    opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=0.05)
    lossf = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)
    yt = torch.tensor(y).cuda()
    best, state = -1, None
    for s in range(steps):
        model.head.train()
        ib = torch.tensor(np.random.choice(tr, 256)).cuda()
        h = (torch.softmax(model.w, 0)[None, :, None] * F[ib]).sum(1)
        loss = lossf(model.head(h), yt[ib])
        opt.zero_grad(); loss.backward(); opt.step()
        if s % 100 == 99:
            model.head.eval()
            with torch.no_grad():
                pv = model.head((torch.softmax(model.w, 0)[None, :, None] * F[va]).sum(1)).argmax(1).cpu().numpy()
            v = balanced_accuracy_score(y[va], pv)
            if v > best:
                best, state = v, [p.detach().clone() for p in params]
    with torch.no_grad():
        for p, q in zip(params, state):
            p.copy_(q)
    print("LP phase: val bal-acc on cached features", round(best, 4), flush=True)
    return best


def train(a):
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    out = Path(f"work/era/ft/{'LPFT' if a.lp else 'FT'}_L{a.layers}_c{a.crop}_s{a.seed}"); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv("work/era/m4a_era.csv")
    X = np.load(CACHE, mmap_mode="r")
    y = df.era.map(ORDER.index).values
    tr, va, te = [np.where(df.split == s)[0] for s in ["train", "val", "test"]]
    model = EraNet(a.layers).cuda()
    cw = torch.tensor(len(tr) / (5 * np.bincount(y[tr], minlength=5)), dtype=torch.float32).cuda()
    lp_val = linear_probe_phase(model, df, y, tr, va, cw) if a.lp else None
    bb = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("mert")]
    hd = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("mert")]
    opt = torch.optim.AdamW([{"params": bb, "lr": a.lr}, {"params": hd, "lr": a.lr * 10 if a.lp else 1e-3}], weight_decay=0.01)
    steps = a.epochs * (len(tr) // a.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / (0.05 * steps)) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
    lossf = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)
    best, hist, t0 = -1, [], time.time()
    if a.lp:
        v, _ = evaluate(model, X, va, y[va], a.crop)
        hist.append(dict(epoch=-1, val_bal_acc=v["bal_acc"], lp_feature_val=lp_val))
        print(hist[-1], flush=True)
        best = v["bal_acc"]
        torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}, out / "model.pt")
    for ep in range(a.epochs):
        model.train()
        # MERT's own train mode masks ~40 % of frames (SpecAugment, mask_time_prob 0.05 x 10), drops layers
        # and adds dropout even in the frozen layers -> the head learns on features it never sees at test
        # time. Keep the backbone deterministic; only the head's dropout regularises.
        model.mert.eval()
        perm = np.random.permutation(tr)
        tot = 0.0
        for b in range(len(tr) // a.bs):
            ib = np.sort(perm[b * a.bs:(b + 1) * a.bs])
            st = np.random.randint(0, (CLIP - a.crop) * SR + 1, len(ib))
            xb = np.stack([X[i, s:s + a.crop * SR] for i, s in zip(ib, st)]).astype(np.float32) / 32767
            xb = torch.tensor(xb).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(model(xb).float(), torch.tensor(y[ib]).cuda())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bb + hd, 1.0)
            opt.step(); sched.step()
            tot += loss.item()
        v, _ = evaluate(model, X, va, y[va], a.crop)
        hist.append(dict(epoch=ep, loss=tot / (len(tr) // a.bs), val_bal_acc=v["bal_acc"], min=round((time.time() - t0) / 60, 1)))
        print(hist[-1], flush=True)
        if v["bal_acc"] > best:
            best = v["bal_acc"]
            torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}, out / "model.pt")
    sd = torch.load(out / "model.pt")
    model.load_state_dict(sd, strict=False)
    res = dict(layers=a.layers, seed=a.seed, epochs=a.epochs, lr=a.lr, crop=a.crop, lp=a.lp, best_val=best, history=hist)
    res["test"], pt = evaluate(model, X, te, y[te], a.crop)
    res["layer_weights"] = torch.softmax(model.w.detach().cpu(), 0).numpy().round(3).tolist()
    # cross-dataset: FMA (never seen), folded to 3 classes
    fm = pd.read_csv("work/era/fma_era.csv")
    fy = fm.era.map(["pre2000", "2000s", "2010s"].index).values
    clips = Parallel(n_jobs=24)(delayed(read)(f"data/fma_era/{t:06d}.mp3") for t in fm.track_id)
    ok = np.array([np.abs(c).max() > 0 for c in clips])
    pf = predict(model, [c.astype(np.float32) / 32767 for c, o in zip(clips, ok) if o], sec=a.crop)
    fp = FOLD[pf.argmax(1)]
    res["fma_cross"] = dict(n=int(ok.sum()), bal_acc=balanced_accuracy_score(fy[ok], fp),
                            confusion=confusion_matrix(fy[ok], fp, labels=range(3)).tolist())
    json.dump(res, open(out / "result.json", "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k != "history"}, default=float))


def apply(a):
    """Era probabilities of every RRI segment (bench and D3) with a fine-tuned model."""
    import os
    sys.path.insert(0, "scripts")
    cfg = json.load(open(Path(a.run) / "result.json"))
    model = EraNet(cfg["layers"]).cuda()
    model.load_state_dict(torch.load(Path(a.run) / "model.pt"), strict=False)
    from multi_methods import load, fit, SR as S48
    for st in ["multi", "d3"]:
        W = Path("work/m3" if st == "multi" else "work/m3_d3")
        if st == "d3":
            import d3_gen as G
        else:
            import multi_methods as G
        keys, clips = [], []

        def cut(path, s, part):
            yy = fit(load(path), int(s["total"] * S48)).mean(0)
            i0, i1 = int(s["c0"] * S48), int(s["c1"] * S48)
            x = yy[i0:i1] if part == "B" else np.concatenate([yy[:i0], yy[i1:]])
            return librosa.resample(x, orig_sr=S48, target_sr=SR)

        for k in G.SONGS:
            s = G.song(k)
            clips.append(cut(s["canvas"], s, "B")); keys.append(f"{k}|B|-")
            if st == "d3":
                for v in ["T", "S"]:
                    sv = G.song(k, v)
                    clips.append(cut(sv["canvas"], sv, "B")); keys.append(f"{k}|B_{v}|-")
            for f in sorted(G.OUT.glob(f"{k}/*/cand*.wav")):
                m = f.parent.name
                if m == "K":
                    continue
                sm = G.song(k, m) if st == "d3" and m in ("T", "S") else s
                clips.append(cut(f, sm, "A")); keys.append(f"{k}|{m}|{f.stem}")
        p = predict(model, clips, sec=cfg.get("crop", CROP))
        E = pd.DataFrame(p, columns=ORDER); E.insert(0, "key", keys); E["exp_year"] = p @ YEAR
        E.to_csv(W / "era_probs_ft.csv", index=False)
        E[["s", "m", "c"]] = E.key.str.split("|", expand=True)
        print(W, "\n", E.groupby("m").exp_year.mean().round(1).to_string(), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cache", "train", "apply"])
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--crop", type=int, default=30, help="training/eval window in seconds (30 = whole clip)")
    ap.add_argument("--lp", type=int, default=1, help="1 = LP-FT (probe phase first)")
    ap.add_argument("--run")
    a = ap.parse_args()
    {"cache": lambda: cache(), "train": lambda: train(a), "apply": lambda: apply(a)}[a.mode]()
