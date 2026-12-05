"""Place B's chorus on A's timeline and leave the other sections silent for repainting.

Tempo and key come from B_info.json and A_spec.json; override with --b_bpm/--a_bpm/--semitones
after checking them by ear (auto tempo is often off by 2x).

Usage:
    python scripts/build_canvas.py [--b_bpm 96] [--a_bpm 92] [--semitones -1]
        [--plan "intro:4,verse:8,pre:4,CHORUS,outro:4"]   (section:bars at A's tempo)
"""
import argparse, json
import numpy as np, librosa, soundfile as sf

NAMES = ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']

def tonic(key):
    # Relative-major tonic: pitch shifting keeps the mode, so match key signatures
    note, mode = key.split()
    return (NAMES.index(note) + (3 if mode == "minor" else 0)) % 12

p = argparse.ArgumentParser()
p.add_argument("--chorus", default="work/chorus/chorus.wav")
p.add_argument("--b_info", default="work/chorus/B_info.json")
p.add_argument("--a_spec", default="specs/A_spec.json")
p.add_argument("--out", default="work/canvas/canvas.wav")
p.add_argument("--b_bpm", type=float)
p.add_argument("--a_bpm", type=float)
p.add_argument("--semitones", type=int)
p.add_argument("--plan", default="intro:4,verse:8,pre:4,CHORUS,verse:8,pre:4,CHORUS,outro:4")
args = p.parse_args()

b_info, a_spec = json.load(open(args.b_info)), json.load(open(args.a_spec))
b_bpm = args.b_bpm or b_info["tempo_bpm"]
a_bpm = args.a_bpm or a_spec["tempo_bpm"]
if args.semitones is None:
    d = (tonic(a_spec["key"]) - tonic(b_info["key"])) % 12
    semitones = d - 12 if d > 6 else d   # smallest shift, -5..+6
else:
    semitones = args.semitones
print(f"B {b_bpm} BPM {b_info['key']} -> A {a_bpm} BPM {a_spec['key']}, shift {semitones:+d} st")

SR = 44100
chorus, _ = librosa.load(args.chorus, sr=SR, mono=False)

def process(ch):
    # Skip no-op processing: stretching/shifting always degrades the audio a little
    if abs(a_bpm / b_bpm - 1) > 1e-3:
        ch = librosa.effects.time_stretch(ch, rate=a_bpm / b_bpm)
    if semitones:
        ch = librosa.effects.pitch_shift(ch, sr=SR, n_steps=semitones)
    return ch

chorus = np.stack([process(c) for c in np.atleast_2d(chorus)])

# Section lengths at A's tempo (one bar of 4/4)
bar = 4 * 60 / a_bpm
plan = [(x, None) if x == "CHORUS" else (x.split(":")[0], int(x.split(":")[1]) * bar)
        for x in args.plan.split(",")]

pieces, t, regions, regions_fixed = [], 0.0, [], []
for name, dur in plan:
    if name == "CHORUS":
        pieces.append(chorus)
        regions_fixed.append((round(t, 2), round(t + chorus.shape[1] / SR, 2)))
        t += chorus.shape[1] / SR
    else:
        n = int(dur * SR)
        pieces.append(np.zeros((chorus.shape[0], n)))
        regions.append((name, round(t, 2), round(t + dur, 2)))
        t += dur

canvas = np.concatenate(pieces, axis=1)
sf.write(args.out, canvas.T, SR)
json.dump({"b_bpm": b_bpm, "a_bpm": a_bpm, "semitones": semitones, "plan": args.plan,
           "regions": regions, "chorus_at": regions_fixed, "total_sec": round(t, 2)},
          open(args.out.replace(".wav", "_regions.json"), "w"), indent=2)
print("Regions to repaint (sec):", regions)
print("B chorus kept at (sec):", regions_fixed, " total", round(t, 2), "s")
