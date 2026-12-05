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

Year head (--reg w): a linear year output next to the decade logits, trained on the Music4All release year
(Huber loss on (year - 1995) / 15, weight w, class-balanced); the predicted year then comes from this head
instead of the decade probabilities . [1972, 1985, 1995, 2005, 2015].
Augmentation (--aug p): each training clip is pitch-shifted (+-2 semitones) with probability p and
time-stretched (x0.87-1.15) with probability p, so phase-vocoder artifacts (as in the T and S tests) do not
read as "old". Robustness test: mean change of the predicted year when test clips are shifted +2 semitones
or sped up x1.1 (ideally 0).

Usage (ACE-Step venv, from the project root):
  PYTHONPATH=.cache/pylib ~/ACE-Step-1.5/.venv/bin/python scripts/m3_era_ft.py cache
  ... m3_era_ft.py train --layers 4 --seed 0         -> work/era/ft/LPFT_L4_c30_s0/{model.pt,result.json}
  ... m3_era_ft.py train --layers 8 --lr 2e-5 --epochs 8 --reg 1 --aug 0.5 --seed 0
  ... m3_era_ft.py reeval --run work/era/ft/LPFT_L8_c30_s0     -> year error + robustness added to result.json
  ... m3_era_ft.py apply --run work/era/ft/LPFT_L4_c30_s0 [--name ft2]  -> era_probs_<name>.csv in work/m3 and work/m3_d3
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
Y0, YS = 1995, 15                                           # year head target: (year - Y0) / YS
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
    def __init__(self, k, n_cls=5, reg=False):
        super().__init__()
        self.mert = AutoModel.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True)
        for p in self.mert.parameters():
            p.requires_grad = False
        for layer in self.mert.encoder.layers[12 - k:]:
            for p in layer.parameters():
                p.requires_grad = True
        self.w = nn.Parameter(torch.zeros(13))
        self.head = nn.Sequential(nn.LayerNorm(768), nn.Dropout(0.2), nn.Linear(768, n_cls))
        self.yr = nn.Linear(768, 1) if reg else None

    def out(self, h):
        """Pooled features -> decade logits, plus the standardized year as a 6th column with the year head."""
        if self.yr is None:
            return self.head(h)
        z = self.head[1](self.head[0](h))
        return torch.cat([self.head[2](z), self.yr(z)], 1)

    def forward(self, x):                                   # x: (B, samples) float
        x = (x - x.mean(1, keepdim=True)) / torch.sqrt(x.var(1, keepdim=True) + 1e-7)
        hs = torch.stack(self.mert(x, output_hidden_states=True).hidden_states)     # (13, B, T, 768)
        h = (torch.softmax(self.w, 0)[:, None, None, None] * hs).sum(0).mean(1)
        return self.out(h)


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
    """clips: list of float arrays -> outputs averaged over sec-s windows -> (decade probs (n, 5), year (n,)).
    The year comes from the year head if the model has one, else probs . YEAR."""
    model.eval()
    out = []
    for y in clips:
        W = torch.tensor(windows(y, sec), dtype=torch.float32).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(torch.cat([model(W[i:i + bs]) for i in range(0, len(W), bs)]).float().mean(0).cpu())
    L = torch.stack(out)
    p = torch.softmax(L[:, :5], 1).numpy()
    return p, (L[:, 5].numpy() * YS + Y0 if L.shape[1] > 5 else p @ YEAR)


def year_err(yt, yp, cls):
    """Mean absolute year error, overall and averaged over the 5 decade classes (balanced)."""
    e = np.abs(np.asarray(yp) - np.asarray(yt))
    return dict(mae=float(e.mean()), bal_mae=float(np.mean([e[cls == c].mean() for c in range(5)])),
                within5=float(np.mean(e <= 5)))


def evaluate(model, X, idx, y, sec=CROP, years=None):
    p, yr = predict(model, [X[i].astype(np.float32) / 32767 for i in idx], sec=sec)
    pr = p.argmax(1)
    res = dict(bal_acc=balanced_accuracy_score(y, pr), within1=float(np.mean(np.abs(pr - y) <= 1)),
               confusion=confusion_matrix(y, pr, labels=range(5)).tolist())
    if years is not None:
        res.update(year_err(years, yr, y))
        if model.yr is not None:                # also the year read off the decade probabilities
            res["from_probs"] = year_err(years, p @ YEAR, y)
    return res, p


def _shift(x, kind):
    x = x.astype(np.float32) / 32767
    return librosa.effects.pitch_shift(x, sr=SR, n_steps=2) if kind == "pitch+2" else librosa.effects.time_stretch(x, rate=1.1)


def robust(model, X, idx, sec=CROP):
    """Mean change of the predicted year when test clips are pitch-shifted +2 st or sped up x1.1 (ideally 0)."""
    _, y0 = predict(model, [X[i].astype(np.float32) / 32767 for i in idx], sec=sec)
    res = {}
    for kind in ["pitch+2", "stretch1.1"]:
        clips = Parallel(n_jobs=24)(delayed(_shift)(X[i], kind) for i in idx)
        _, y1 = predict(model, clips, sec=sec)
        d = y1 - y0
        res[kind] = dict(mean_shift=float(d.mean()), sem=float(d.std(ddof=1) / np.sqrt(len(d))), mean_abs=float(np.abs(d).mean()))
        print("robust", kind, res[kind], flush=True)
    return res


class Clips(torch.utils.data.Dataset):
    """Training crops from the int16 cache, with optional pitch-shift / time-stretch augmentation."""
    def __init__(self, idx, crop, aug):
        self.idx, self.crop, self.aug, self.X = idx, crop, aug, None

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, j):
        if self.X is None:
            self.X = np.load(CACHE, mmap_mode="r")
        i = self.idx[j]
        x = self.X[i].astype(np.float32) / 32767
        if self.aug and np.random.rand() < self.aug:
            x = librosa.effects.pitch_shift(x, sr=SR, n_steps=np.random.uniform(-2, 2))
        if self.aug and np.random.rand() < self.aug:
            x = librosa.effects.time_stretch(x, rate=np.random.uniform(0.87, 1.15))
        L = self.crop * SR
        x = np.pad(x, (0, max(0, L - len(x))))
        s = np.random.randint(0, len(x) - L + 1)
        return x[s:s + L].astype(np.float32), i


def linear_probe_phase(model, df, y, tr, va, cw, steps=3000, reg=0.0):
    """Phase 1: layer weights + head on cached time-mean MERT features (backbone untouched)."""
    Z = np.load("work/era/mert_m4a.npz")
    pos = {t: i for i, t in enumerate(Z["id"])}
    F = torch.tensor(Z["X"][[pos[t] for t in df.id]], dtype=torch.float32).cuda()     # (N, 13, 768)
    params = [model.w] + list(model.head.parameters()) + (list(model.yr.parameters()) if reg else [])
    opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=0.05)
    lossf = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)
    yt = torch.tensor(y).cuda()
    tt = torch.tensor((df.release.values - Y0) / YS, dtype=torch.float32).cuda()
    best, state = -1, None
    for s in range(steps):
        model.head.train()
        ib = torch.tensor(np.random.choice(tr, 256)).cuda()
        h = (torch.softmax(model.w, 0)[None, :, None] * F[ib]).sum(1)
        o = model.out(h)
        loss = lossf(o[:, :5], yt[ib])
        if reg:
            loss = loss + reg * (cw[yt[ib]] * nn.functional.smooth_l1_loss(o[:, 5], tt[ib], reduction="none", beta=0.5)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if s % 100 == 99:
            model.head.eval()
            with torch.no_grad():
                pv = model.out((torch.softmax(model.w, 0)[None, :, None] * F[va]).sum(1))[:, :5].argmax(1).cpu().numpy()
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
    tag = (f"_reg{a.reg:g}" if a.reg else "") + (f"_aug{a.aug:g}" if a.aug else "")
    out = Path(f"work/era/ft/{'LPFT' if a.lp else 'FT'}_L{a.layers}_c{a.crop}{tag}_s{a.seed}"); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv("work/era/m4a_era.csv")
    X = np.load(CACHE, mmap_mode="r")
    y = df.era.map(ORDER.index).values
    tt = torch.tensor((df.release.values - Y0) / YS, dtype=torch.float32)
    tr, va, te = [np.where(df.split == s)[0] for s in ["train", "val", "test"]]
    model = EraNet(a.layers, reg=bool(a.reg)).cuda()
    cw = torch.tensor(len(tr) / (5 * np.bincount(y[tr], minlength=5)), dtype=torch.float32).cuda()
    lp_val = linear_probe_phase(model, df, y, tr, va, cw, reg=a.reg) if a.lp else None
    dl = torch.utils.data.DataLoader(Clips(tr, a.crop, a.aug), batch_size=a.bs, shuffle=True, drop_last=True,
                                     num_workers=a.workers, persistent_workers=True,
                                     worker_init_fn=lambda w: np.random.seed((torch.initial_seed() + w) % 2**32))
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
        tot = 0.0
        for xb, ib in dl:
            xb, yb = xb.cuda(non_blocking=True), torch.tensor(y[ib.numpy()]).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(xb).float()
            loss = lossf(o[:, :5], yb)
            if a.reg:
                loss = loss + a.reg * (cw[yb] * nn.functional.smooth_l1_loss(o[:, 5], tt[ib].cuda(), reduction="none", beta=0.5)).mean()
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
    res = dict(layers=a.layers, seed=a.seed, epochs=a.epochs, lr=a.lr, crop=a.crop, lp=a.lp, reg=a.reg, aug=a.aug,
               best_val=best, history=hist)
    res["test"], pt = evaluate(model, X, te, y[te], a.crop, years=df.release.values[te])
    res["robust"] = robust(model, X, te, a.crop)
    res["layer_weights"] = torch.softmax(model.w.detach().cpu(), 0).numpy().round(3).tolist()
    # cross-dataset: FMA (never seen), folded to 3 classes
    fm = pd.read_csv("work/era/fma_era.csv")
    fy = fm.era.map(["pre2000", "2000s", "2010s"].index).values
    clips = Parallel(n_jobs=24)(delayed(read)(f"data/fma_era/{t:06d}.mp3") for t in fm.track_id)
    ok = np.array([np.abs(c).max() > 0 for c in clips])
    pf, _ = predict(model, [c.astype(np.float32) / 32767 for c, o in zip(clips, ok) if o], sec=a.crop)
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
    model = EraNet(cfg["layers"], reg=bool(cfg.get("reg"))).cuda()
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
        p, yr = predict(model, clips, sec=cfg.get("crop", CROP))
        E = pd.DataFrame(p, columns=ORDER); E.insert(0, "key", keys); E["exp_year"] = yr
        E.to_csv(W / f"era_probs_{a.name}.csv", index=False)
        E[["s", "m", "c"]] = E.key.str.split("|", expand=True)
        print(W, "\n", E.groupby("m").exp_year.mean().round(1).to_string(), flush=True)


def reeval(a):
    """Year error and robustness for an existing run (e.g. one trained before these metrics existed)."""
    cfg = json.load(open(Path(a.run) / "result.json"))
    model = EraNet(cfg["layers"], reg=bool(cfg.get("reg"))).cuda()
    model.load_state_dict(torch.load(Path(a.run) / "model.pt"), strict=False)
    df = pd.read_csv("work/era/m4a_era.csv")
    X = np.load(CACHE, mmap_mode="r")
    y = df.era.map(ORDER.index).values
    te = np.where(df.split == "test")[0]
    cfg["test"], _ = evaluate(model, X, te, y[te], cfg.get("crop", CROP), years=df.release.values[te])
    cfg["robust"] = robust(model, X, te, cfg.get("crop", CROP))
    json.dump(cfg, open(Path(a.run) / "result.json", "w"), indent=1, default=float)
    print(json.dumps({k: cfg[k] for k in ["test", "robust"]}, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cache", "train", "apply", "reeval"])
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--crop", type=int, default=30, help="training/eval window in seconds (30 = whole clip)")
    ap.add_argument("--lp", type=int, default=1, help="1 = LP-FT (probe phase first)")
    ap.add_argument("--reg", type=float, default=0, help="weight of the year-regression loss (0 = no year head)")
    ap.add_argument("--aug", type=float, default=0, help="probability of pitch-shift and of time-stretch per clip")
    ap.add_argument("--workers", type=int, default=24, help="data-loader processes (augmentation runs here)")
    ap.add_argument("--run")
    ap.add_argument("--name", default="ft", help="apply: writes era_probs_<name>.csv (select with M3_ERA=<name>)")
    a = ap.parse_args()
    {"cache": lambda: cache(), "train": lambda: train(a), "apply": lambda: apply(a), "reeval": lambda: reeval(a)}[a.mode]()
