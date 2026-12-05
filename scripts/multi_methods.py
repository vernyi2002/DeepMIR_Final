"""Run every A-around-B method on several songs B, in stages.

Methods (each gives N candidates per song, same budget):
  M0 splice      text2music A (no audio context), B chorus hard-spliced in (DJ-style baseline)
  M1 repaint     ACE-Step repaint chain around fixed B (outpainting baseline, sft 50 steps)
  M2 turbo       same as M1 with the turbo checkpoint (8 steps)
  M3 prodmatch   M1 + B's chorus EQ/loudness matched to the generated A sections (DSP)
  M4 seamfix     M1 + a second repaint over each seam (2 bars of A + 1 bar of B)
  M5 vocalcomp   B vocal stem only; new backing by `complete` (base model); then repaint around
  M6 coverB      B chorus re-performed by `cover` (interpolation); then repaint around
  M7 coverall    whole M1 song re-rendered by `cover` (production unified; B no longer original)
  M8 guide       A sections seeded with B's own backing loop (harmony plan), `cover` with noise,
                 then the original B chorus spliced back in
  K  knob        B chorus `cover` at strength 0.2/0.4/0.6/0.8 (quote-strength curve, 1 seed each)

Stages (mir env for DSP; generation jobs run with scripts/ace_jobs.py in the ACE-Step venv):
  python scripts/multi_methods.py jobs1     -> outputs/multi/jobs1_{sft,turbo,base}.json
  python scripts/multi_methods.py post1     -> DSP for M0/M3/M5/M6/M8 + outputs/multi/jobs2_sft.json
  python scripts/multi_methods.py post2     -> M8 splice, collect outputs/multi/<song>/<M>/candK.wav
"""
import json, shutil, sys
from pathlib import Path
import numpy as np, librosa, soundfile as sf

SONGS = ["stand_up", "sailor", "old_love", "something"]
N = 3
SR = 48000          # ACE-Step output rate; everything is resampled to it
OUT = Path("outputs/multi")
TRACKS = {"stand_up": ["drums", "bass", "guitar"], "sailor": ["drums", "bass", "guitar"],
          "old_love": ["guitar", "keyboard", "drums"], "something": ["drums", "bass", "keyboard", "synth"]}


def song(k):
    spec = json.load(open(f"specs/A_spec_{k}.json"))
    reg = json.load(open(f"work/canvas/canvas_{k}_regions.json"))
    lyr = open(f"specs/A_lyrics_{k}.txt").read()
    before = lyr.split("[chorus]")[0].strip()
    chorus = lyr.split("[chorus]")[1].split("[outro]")[0].strip()
    (c0, c1), = reg["chorus_at"]
    return dict(key=k, spec=spec, reg=reg, lyrics=lyr, before=before, chorus=chorus,
                after="[outro]", c0=c0, c1=c1, total=reg["total_sec"], bar=240 / spec["tempo_bpm"],
                canvas=f"work/canvas/canvas_{k}.wav", w=OUT / k / "_work")


def base_job(s, out, task, seed, **kw):
    return {**dict(out=str(out), task=task, seed=seed, caption=s["spec"]["tags"], bpm=s["spec"]["tempo_bpm"],
                   key=s["spec"]["key"], lyrics=s["lyrics"]), **kw}


def chain(s, src, out, seed):
    return base_job(s, out, "repaint_chain", seed, src=str(src),
                    passes=[[0.0, s["c0"], s["before"]], [s["c1"], -1, s["after"]]])


def load(path):
    y, _ = librosa.load(path, sr=SR, mono=False)
    y = np.atleast_2d(y)
    return np.repeat(y, 2, 0) if y.shape[0] == 1 else y


def fit(y, n):
    return y[:, :n] if y.shape[1] >= n else np.pad(y, ((0, 0), (0, n - y.shape[1])))


def splice(base, insert, a, b, xf=0.05):
    """Put insert into base[a:b] (seconds) with equal-power crossfades of xf seconds."""
    out = base.copy()
    i0, i1, nx = int(a * SR), int(a * SR) + insert.shape[1], int(xf * SR)
    out[:, i0:i1] = insert
    g = np.sin(np.linspace(0, np.pi / 2, nx)) ** 2     # weight of the insert, fading in
    out[:, i0:i0 + nx] = g * insert[:, :nx] + (1 - g) * base[:, i0:i0 + nx]
    out[:, i1 - nx:i1] = g[::-1] * insert[:, -nx:] + (1 - g[::-1]) * base[:, i1 - nx:i1]
    return out


def ltas(y):
    S = np.abs(librosa.stft(y.mean(0), n_fft=4096, hop_length=1024)) ** 2
    return S.mean(1) + 1e-12


def prodmatch(chorus, a_ref, strength=0.7, max_db=8.0):
    """EQ B's chorus toward A's long-term spectrum (1/3-octave smoothed, partial) and match RMS."""
    f = librosa.fft_frequencies(sr=SR, n_fft=4096)
    g_db = 10 * np.log10(ltas(a_ref) / ltas(chorus))
    sm = np.empty_like(g_db)                     # 1/3-octave smoothing
    for i, fi in enumerate(f):
        m = (f >= fi / 2 ** (1 / 6)) & (f <= fi * 2 ** (1 / 6)) if fi > 0 else (f < 20)
        sm[i] = g_db[m].mean()
    g = 10 ** (np.clip(strength * sm, -max_db, max_db) / 20)
    out = np.stack([librosa.istft(librosa.stft(c, n_fft=4096, hop_length=1024) * g[:, None],
                                  hop_length=1024, length=chorus.shape[1]) for c in chorus])
    rms = lambda x: np.sqrt(np.mean(x ** 2)) + 1e-9
    return out * (rms(a_ref) / rms(out)), sm


def jobs1():
    J = {"sft": [], "turbo": [], "base": []}
    for k in SONGS:
        s = song(k)
        for c in range(1, N + 1):
            seed = 2000 + 10 * c
            J["sft"].append(chain(s, s["canvas"], s["w"] / f"M1_c{c}.wav", seed))
            J["turbo"].append(chain(s, s["canvas"], s["w"] / f"M2_c{c}.wav", seed))
            J["sft"].append(base_job(s, s["w"] / f"M0_t2m_c{c}.wav", "text2music", seed, duration=s["total"]))
            J["sft"].append(base_job(s, s["w"] / f"M6_cover_c{c}.wav", "cover", seed,
                                     src=f"work/chorus/{k}/chorus.wav", lyrics="[chorus]\n" + s["chorus"],
                                     cover_strength=1.0))
            J["base"].append(base_job(s, s["w"] / f"M5_complete_c{c}.wav", "complete", seed,
                                      src=f"work/chorus/{k}/htdemucs/chorus/vocals.wav",
                                      lyrics="[chorus]\n" + s["chorus"], tracks=TRACKS[k]))
        for st in [0.2, 0.4, 0.6, 0.8]:
            J["sft"].append(base_job(s, s["w"] / f"K_cover_{st}.wav", "cover", 2010, src=f"work/chorus/{k}/chorus.wav",
                                     lyrics="[chorus]\n" + s["chorus"], cover_strength=st))
    for m, j in J.items():
        json.dump(j, open(OUT / f"jobs1_{m}.json", "w"), indent=1)
        print(m, len(j), "jobs")


def demucs_split(path):
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    global _dm
    if "_dm" not in globals():
        _dm = get_model("htdemucs").cuda().eval()
    y = load(path)
    y44 = librosa.resample(y, orig_sr=SR, target_sr=_dm.samplerate)
    mix = torch.tensor(y44, dtype=torch.float32)
    ref = mix.mean(0)
    with torch.no_grad():
        src = apply_model(_dm, ((mix - ref.mean()) / (ref.std() + 1e-8))[None].cuda(), progress=False)[0]
    src = src * (ref.std() + 1e-8) + ref.mean()
    voc = src[_dm.sources.index("vocals")].cpu().numpy()
    rest = (src.sum(0) - src[_dm.sources.index("vocals")]).cpu().numpy()
    f = lambda x: librosa.resample(x, orig_sr=_dm.samplerate, target_sr=SR)
    return f(voc), f(rest)


def post1():
    J = []
    for k in SONGS:
        s = song(k)
        w, canvas = s["w"], load(s["canvas"])
        i0, i1 = int(s["c0"] * SR), int(s["c1"] * SR)
        B = canvas[:, i0:i1]
        bvoc = fit(load(f"work/chorus/{k}/htdemucs/chorus/vocals.wav"), B.shape[1])
        bback = fit(load(f"work/chorus/{k}/htdemucs/chorus/no_vocals.wav"), B.shape[1])
        rms = lambda x: np.sqrt(np.mean(x ** 2)) + 1e-9
        info = {}
        for c in range(1, N + 1):
            seed = 2000 + 10 * c
            # M0: hard splice of an unrelated text2music A
            a = fit(load(w / f"M0_t2m_c{c}.wav"), canvas.shape[1])
            sf.write(w / f"M0_c{c}.wav", splice(a, B, s["c0"], s["c1"]).T, SR)
            # M3: production-match B to the M1 candidate's own A sections
            m1 = fit(load(w / f"M1_c{c}.wav"), canvas.shape[1])
            a_ref = np.concatenate([m1[:, :i0], m1[:, i1:]], 1)
            Bm, eq = prodmatch(B, a_ref)
            sf.write(w / f"M3_c{c}.wav", splice(m1, Bm, s["c0"], s["c1"]).T, SR)
            info[f"M3_c{c}_eq_db"] = {f"{int(fr)}Hz": round(float(eq[np.argmin(abs(librosa.fft_frequencies(sr=SR, n_fft=4096) - fr))]), 1)
                                      for fr in [80, 250, 1000, 4000, 10000]}
            info[f"M3_c{c}_gain_db"] = round(float(20 * np.log10(rms(Bm) / rms(B))), 1)
            # M4: seam repaint on M1
            m4_src = w / f"M1_c{c}.wav"
            J.append(base_job(s, w / f"M4_c{c}.wav", "repaint_chain", seed + 5, src=str(m4_src), passes=[
                [round(s["c0"] - 2 * s["bar"], 2), round(s["c0"] + s["bar"], 2),
                 "[pre-chorus]\n" + s["before"].split("[pre-chorus]")[1].strip() + "\n\n[chorus]\n" + s["chorus"]],
                [round(s["c1"] - s["bar"], 2), round(min(s["c1"] + 2 * s["bar"], s["total"]), 2),
                 "[chorus]\n" + s["chorus"].splitlines()[-1] + "\n\n[outro]"]]))
            # M5: new backing from `complete`, original B vocal on top, then repaint around
            comp = fit(load(w / f"M5_complete_c{c}.wav"), B.shape[1])
            cv, cb = demucs_split(w / f"M5_complete_c{c}.wav")
            cb = fit(cb, B.shape[1])
            info[f"M5_c{c}_complete_vocal_corr"] = round(float(np.corrcoef(fit(cv, B.shape[1]).mean(0), bvoc.mean(0))[0, 1]), 3)
            newB = bvoc + cb * (rms(bback) / rms(cb))
            cvs = canvas.copy(); cvs[:, i0:i1] = newB
            sf.write(w / f"M5_canvas_c{c}.wav", cvs.T, SR)
            shutil.copy(f"work/canvas/canvas_{k}_regions.json", w / f"M5_canvas_c{c}_regions.json")
            J.append(chain(s, w / f"M5_canvas_c{c}.wav", w / f"M5_c{c}.wav", seed))
            # M6: cover of the chorus placed in the canvas, then repaint around
            cov = fit(load(w / f"M6_cover_c{c}.wav"), B.shape[1])
            cvs = canvas.copy(); cvs[:, i0:i1] = cov * (rms(B) / rms(cov))
            sf.write(w / f"M6_canvas_c{c}.wav", cvs.T, SR)
            J.append(chain(s, w / f"M6_canvas_c{c}.wav", w / f"M6_c{c}.wav", seed))
            # M7: cover of the whole M1 song
            J.append(base_job(s, w / f"M7_c{c}.wav", "cover", seed + 7, src=str(w / f"M1_c{c}.wav"), cover_strength=1.0))
        # M8: guide canvas = B's backing loop tiled into A's regions (ending exactly at the chorus start)
        g = canvas.copy()
        L = bback.shape[1]
        reps = int(np.ceil(i0 / L)) + 1
        g[:, :i0] = np.tile(bback, reps)[:, -i0:]
        n_after = canvas.shape[1] - i1
        g[:, i1:] = np.tile(bback, int(np.ceil(n_after / L)) + 1)[:, :n_after]
        sf.write(w / "M8_guide.wav", g.T, SR)
        for c in range(1, N + 1):
            J.append(base_job(s, w / f"M8_cover_c{c}.wav", "cover", 2000 + 10 * c + 8, src=str(w / "M8_guide.wav"),
                              cover_strength=0.8, cover_noise=0.3))
        json.dump(info, open(w / "post1_info.json", "w"), indent=1)
        print(k, info)
    json.dump(J, open(OUT / "jobs2_sft.json", "w"), indent=1)
    print(len(J), "jobs2")


def post2():
    for k in SONGS:
        s = song(k)
        w, canvas = s["w"], load(s["canvas"])
        i0, i1 = int(s["c0"] * SR), int(s["c1"] * SR)
        B = canvas[:, i0:i1]
        for c in range(1, N + 1):
            m8 = fit(load(w / f"M8_cover_c{c}.wav"), canvas.shape[1])
            sf.write(w / f"M8_c{c}.wav", splice(m8, B, s["c0"], s["c1"]).T, SR)
            for m in ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8"]:
                d = OUT / k / m
                d.mkdir(parents=True, exist_ok=True)
                y = fit(load(w / f"{m}_c{c}.wav"), canvas.shape[1])
                sf.write(d / f"cand{c}.wav", y.T, SR)
        for st in [0.2, 0.4, 0.6, 0.8]:
            (OUT / k / "K").mkdir(exist_ok=True)
            shutil.copy(w / f"K_cover_{st}.wav", OUT / k / "K" / f"cover_{st}.wav")
        shutil.copy(w / "M6_cover_c1.wav", OUT / k / "K" / "cover_1.0.wav")
        print(k, "collected")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"jobs1": jobs1, "post1": post1, "post2": post2}[sys.argv[1]]()
