"""Module 3, "how much of B should the model hear?": M1 repaint chains that hear only L bars of B.

M1 repaints the sections before B (pass 1), then the outro (pass 2), with the whole chorus B in the context.
Here B is muted except for the L bars next to the region being repainted: pass 1 hears B's first L bars,
pass 2 hears B's last L bars (30 ms fades at the cut). Levels H0 / H1 / H2 / H4 (L = 0, 1, 2, 4 bars of
the spec tempo); "all of B" is M1 itself, with the same seeds (pass k of candidate c uses 2000 + 10c + k),
so every level is paired with M1. H0 is the same repaint process with no B at all. After generation the
full B is spliced back (as for M0 / M8), so only what the model heard differs.

Usage (from the project root; ace = ~/ACE-Step-1.5/.venv/bin/python, mir = conda env mir):
  mir  scripts/d3_hear.py jobs1   -> masked canvases + outputs/d3/hear_jobs1.json (pass 1)
  ace  scripts/ace_jobs.py outputs/d3/hear_jobs1.json --config acestep-v15-sft --clean_raw
  mir  scripts/d3_hear.py jobs2   -> pass-1 outputs with B re-masked for pass 2 + hear_jobs2.json
  ace  scripts/ace_jobs.py outputs/d3/hear_jobs2.json --config acestep-v15-sft --clean_raw
  mir  scripts/d3_hear.py post    -> outputs/d3/<song>/H<L>/cand<c>.wav (B spliced back), temporaries removed
  mir  scripts/d3_hear.py check   -> "all of B" through this two-round pipeline vs M1, on 2 songs
"""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, "scripts")
from multi_methods import load, fit, splice, SR
from d3_gen import SONGS, OUT, song, job, SEED, N_MAIN

LEVELS = [0, 1, 2, 4]
FADE = int(0.03 * SR)
CV = Path("work/canvas/d3/hear")
CHECK = SONGS[:2]


def keep(B, n, side):
    """B (ch, t) with all but n samples at the front/back muted, 30 ms fade at the cut."""
    out = np.zeros_like(B)
    if n >= B.shape[1]:
        return B.copy()
    if n == 0:
        return out
    ramp = np.linspace(1, 0, min(FADE, n))
    if side == "front":
        out[:, :n] = B[:, :n]; out[:, n - len(ramp):n] *= ramp
    else:
        out[:, -n:] = B[:, -n:]; out[:, -n:-n + len(ramp) or None] *= ramp[::-1]
    return out


def levels(k):
    return [(f"H{L}", L) for L in LEVELS] + ([("Hfull", None)] if k in CHECK else [])


def nbar(s, L):
    return B_len(s) if L is None else int(round(L * s["bar"] * SR))


def B_len(s):
    return int(s["c1"] * SR) - int(s["c0"] * SR)


def jobs1():
    CV.mkdir(parents=True, exist_ok=True)
    J = []
    for k in SONGS:
        s = song(k)
        y = fit(load(s["canvas"]), int(s["total"] * SR))
        i0, i1 = int(s["c0"] * SR), int(s["c1"] * SR)
        for m, L in levels(k):
            g = y.copy(); g[:, i0:i1] = keep(y[:, i0:i1], nbar(s, L), "front")
            f = CV / f"{k}_{m}_front.wav"; sf.write(f, g.T, SR)
            for c in range(1, N_MAIN + 1):
                J.append(job(s, s["w"] / f"{m}_p1_c{c}.wav", "repaint_chain", SEED(c), src=str(f),
                             passes=[[0.0, s["c0"], s["before"]]]))
    json.dump(J, open(OUT / "hear_jobs1.json", "w"), indent=1)
    print(len(J), "pass-1 jobs")


def jobs2():
    J = []
    for k in SONGS:
        s = song(k)
        B = fit(load(s["canvas"]), int(s["total"] * SR))[:, int(s["c0"] * SR):int(s["c1"] * SR)]
        for m, L in levels(k):
            for c in range(1, N_MAIN + 1):
                p1 = s["w"] / f"{m}_p1_c{c}.wav"
                if not p1.exists():
                    print("missing", p1); continue
                y = fit(load(p1), int(s["total"] * SR))
                y[:, int(s["c0"] * SR):int(s["c0"] * SR) + B.shape[1]] = keep(B, nbar(s, L), "back")
                src = s["w"] / f"{m}_p1b_c{c}.wav"; sf.write(src, y.T, SR); p1.unlink()
                J.append(job(s, s["w"] / f"{m}_c{c}.wav", "repaint_chain", SEED(c) + 1, src=str(src),
                             passes=[[s["c1"], -1, s["after"]]]))
    json.dump(J, open(OUT / "hear_jobs2.json", "w"), indent=1)
    print(len(J), "pass-2 jobs")


def post():
    for k in SONGS:
        s = song(k)
        B = fit(load(s["canvas"]), int(s["total"] * SR))[:, int(s["c0"] * SR):int(s["c1"] * SR)]
        for m, L in levels(k):
            if m == "Hfull":
                continue
            d = OUT / k / m; d.mkdir(parents=True, exist_ok=True)
            for c in range(1, N_MAIN + 1):
                f = s["w"] / f"{m}_c{c}.wav"
                if not f.exists():
                    print("missing", f); continue
                sf.write(d / f"cand{c}.wav", splice(fit(load(f), int(s["total"] * SR)), B, s["c0"], s["c1"]).T, SR)
                f.unlink(); (s["w"] / f"{m}_p1b_c{c}.wav").unlink(missing_ok=True)
        print(k, "collected", flush=True)


def check():
    """Correlation of A regions: Hfull (two rounds) vs M1 (one chain) and vs another seed of M1."""
    for k in CHECK:
        s = song(k)
        i0, i1 = int(s["c0"] * SR), int(s["c1"] * SR)
        A = lambda f: (lambda y: np.concatenate([y[:, :i0], y[:, i1:]], 1).mean(0))(fit(load(f), int(s["total"] * SR)))
        for c in range(1, N_MAIN + 1):
            h, m1, m2 = A(s["w"] / f"Hfull_c{c}.wav"), A(s["w"] / f"M1_c{c}.wav"), A(s["w"] / f"M1_c{c % N_MAIN + 1}.wav")
            print(k, c, "Hfull vs M1 same seed r =", round(np.corrcoef(h, m1)[0, 1], 3),
                  "| M1 other seed r =", round(np.corrcoef(m2, m1)[0, 1], 3))


if __name__ == "__main__":
    {"jobs1": jobs1, "jobs2": jobs2, "post": post, "check": check}[sys.argv[1]]()
