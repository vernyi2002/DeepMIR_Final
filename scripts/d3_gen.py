"""D3 test set, step 3: generation jobs for the unified protocol + the two influence tests.

Methods (same settings as the bench, scripts/multi_methods.py):
  M0  text2music A with the same text spec, no audio; B hard-spliced in (the A0 baseline)   5 seeds
  M1  ACE-Step repaint chain around the fixed B (sft, 50 steps)                            5 seeds
  M8  B's backing loop tiled into A's regions, `cover` (0.8, noise 0.3), B spliced back in  5 seeds
Tests (repaint chain like M1, canvases from scripts/d3_prep.py tests):
  T   B transposed +-2 st, text key unchanged: does A follow B's audio key or the text key?  3 seeds
  S   B replaced by a partner song's chorus from the other era group, same text spec:
      does A follow the B it hears (production, era) rather than the spec?                   3 seeds
Seeds are shared across methods (2010, 2020, ...), so candidate c of every method uses the same seed.

Usage:
  mir env:   python scripts/d3_gen.py jobs     -> outputs/d3/jobs_sft.json (+ M8 guide canvases)
  ACE venv:  ~/ACE-Step-1.5/.venv/bin/python scripts/ace_jobs.py outputs/d3/jobs_sft.json --config acestep-v15-sft
  mir env:   python scripts/d3_gen.py post     -> outputs/d3/<song>/<M0|M1|M8|T|S>/cand<c>.wav
"""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, "scripts")
from multi_methods import load, fit, splice, SR

OUT = Path("outputs/d3")
SONGS_META = json.load(open("work/d3/songs.json")) if Path("work/d3/songs.json").exists() else []
SONGS = [s["key"] for s in SONGS_META]
META = {s["key"]: s for s in SONGS_META}
N_MAIN, N_TEST = 5, 3
SEED = lambda c: 2000 + 10 * c


def song(k, variant=""):
    """Same fields as multi_methods.song(); variant '' | 'T' | 'S' picks the canvas."""
    bench = META.get(k, {}).get("bench", False)
    sp = Path("specs") if bench else Path("specs/d3")
    cv = (f"work/canvas/canvas_{k}" if bench and not variant else f"work/canvas/d3/canvas_{k}") + (f"_{variant}" if variant else "")
    spec = json.load(open(sp / f"A_spec_{k}.json"))
    reg = json.load(open(cv + "_regions.json"))
    lyr = open(sp / f"A_lyrics_{k}.txt").read()
    (c0, c1), = reg["chorus_at"]
    return dict(key=k, spec=spec, reg=reg, lyrics=lyr, before=lyr.split("[chorus]")[0].strip(),
                chorus=lyr.split("[chorus]")[1].split("[outro]")[0].strip(), after="[outro]",
                c0=c0, c1=c1, total=reg["total_sec"], bar=240 / spec["tempo_bpm"], canvas=cv + ".wav",
                w=OUT / k / "_work", variant=variant)


def job(s, out, task, seed, **kw):
    return {**dict(out=str(out), task=task, seed=seed, caption=s["spec"]["tags"], bpm=s["spec"]["tempo_bpm"],
                   key=s["spec"]["key"], lyrics=s["lyrics"]), **kw}


def chain(s, out, seed):
    return job(s, out, "repaint_chain", seed, src=s["canvas"],
               passes=[[0.0, s["c0"], s["before"]], [s["c1"], -1, s["after"]]])


def jobs():
    J = []
    for k in SONGS:
        s = song(k)
        s["w"].mkdir(parents=True, exist_ok=True)
        # M8 guide: B's backing stem tiled into A's regions, ending exactly at the chorus start
        canvas = load(s["canvas"])
        i0, i1 = int(s["c0"] * SR), int(s["c1"] * SR)
        bback = fit(load(f"work/chorus/{k}/htdemucs/chorus/no_vocals.wav"), i1 - i0)
        g, L = canvas.copy(), bback.shape[1]
        g[:, :i0] = np.tile(bback, int(np.ceil(i0 / L)) + 1)[:, -i0:]
        n_after = canvas.shape[1] - i1
        g[:, i1:] = np.tile(bback, int(np.ceil(n_after / L)) + 1)[:, :n_after]
        sf.write(s["w"] / "M8_guide.wav", g.T, SR)
        for c in range(1, N_MAIN + 1):
            J.append(job(s, s["w"] / f"M0_t2m_c{c}.wav", "text2music", SEED(c), duration=s["total"]))
            J.append(chain(s, s["w"] / f"M1_c{c}.wav", SEED(c)))
            J.append(job(s, s["w"] / f"M8_cover_c{c}.wav", "cover", SEED(c) + 8, src=str(s["w"] / "M8_guide.wav"),
                         cover_strength=0.8, cover_noise=0.3))
        for v in ["T", "S"]:
            sv = song(k, v)
            for c in range(1, N_TEST + 1):
                J.append(chain(sv, s["w"] / f"{v}_c{c}.wav", SEED(c)))
    json.dump(J, open(OUT / "jobs_sft.json", "w"), indent=1)
    print(len(J), "jobs")


def post():
    for k in SONGS:
        s = song(k)
        w, canvas = s["w"], load(s["canvas"])
        B = canvas[:, int(s["c0"] * SR):int(s["c1"] * SR)]
        for m, n in [("M0", N_MAIN), ("M1", N_MAIN), ("M8", N_MAIN), ("T", N_TEST), ("S", N_TEST)]:
            sv = song(k, m if m in ("T", "S") else "")
            for c in range(1, n + 1):
                src = {"M0": w / f"M0_t2m_c{c}.wav", "M8": w / f"M8_cover_c{c}.wav"}.get(m, w / f"{m}_c{c}.wav")
                if not src.exists():
                    print("missing", src); continue
                y = fit(load(src), int(sv["total"] * SR))
                if m in ("M0", "M8"):           # keep the original B recording in the chorus
                    y = splice(y, B, s["c0"], s["c1"])
                d = OUT / k / m; d.mkdir(parents=True, exist_ok=True)
                sf.write(d / f"cand{c}.wav", y.T, SR)
        print(k, "collected", flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"jobs": jobs, "post": post}[sys.argv[1]]()
