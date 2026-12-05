"""Transcribe the chorus vocal stem into a clean monophonic melody.

Method (default --method pyin): track the sung pitch with pYIN on the vocal stem,
fix octave slips against a smoothed contour, round to semitones and split into notes.
This covers held notes far better than Basic Pitch, which also hears overtones as
extra notes. --method basic_pitch cleans <dir>/vocals_basic_pitch.mid instead.

Writes
  chorus_melody.mid            real timing (seconds), matches the audio; use for evaluation
  chorus_melody_quantized.mid  snapped to 16ths on the song's beat grid at --bpm; for MuseScore
  melody_preview.wav           left: vocal stem, right: sine tone of chorus_melody.mid
and prints how well the melody matches the sung pitch.

Usage (mir env):
    python scripts/clean_melody.py work/chorus/code_monkey [--bpm 80] [--method pyin]
Needs <dir>/htdemucs/chorus/vocals.wav, <dir>/B_info.json, <dir>/allin1/<song>.json
"""
import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import pretty_midi
import scipy.ndimage as nd
import soundfile as sf

p = argparse.ArgumentParser()
p.add_argument("dir")
p.add_argument("--bpm", type=float, default=80.0)
p.add_argument("--method", choices=["pyin", "basic_pitch"], default="pyin")
p.add_argument("--fmin", type=float, default=70)
p.add_argument("--fmax", type=float, default=700)
args = p.parse_args()
d = Path(args.dir)

SR, HOP = 22050, 256
voc, _ = librosa.load(d / "htdemucs" / "chorus" / "vocals.wav", sr=SR)
f0, voiced, _ = librosa.pyin(voc, fmin=args.fmin, fmax=args.fmax, sr=SR, hop_length=HOP)
t = librosa.times_like(f0, sr=SR, hop_length=HOP)
dt = t[1] - t[0]
sung = np.where(voiced, librosa.hz_to_midi(f0), np.nan)

# Fix octave slips against a ~0.7 s median contour
contour = nd.generic_filter(np.nan_to_num(sung, nan=np.nanmedian(sung)), np.median, size=61)
sung = np.where(sung - contour > 7, sung - 12, sung)
sung = np.where(contour - sung > 7, sung + 12, sung)


def fold(pitch, ref):
    while pitch - ref > 7:
        pitch -= 12
    while ref - pitch > 7:
        pitch += 12
    return pitch


if args.method == "pyin":
    r = np.round(nd.median_filter(np.nan_to_num(sung, nan=0), size=5))
    r[~voiced] = 0
    notes, i = [], 0
    while i < len(r):
        j = i
        while j < len(r) and r[j] == r[i]:
            j += 1
        if r[i] > 0 and (j - i) * dt >= 0.08:
            notes.append([t[i], t[j - 1] + dt, int(r[i])])
        i = j
    merged = []                      # join same-pitch notes split by a tiny gap
    for n in notes:
        if merged and n[2] == merged[-1][2] and n[0] - merged[-1][1] < 0.06:
            merged[-1][1] = n[1]
        else:
            merged.append(n)
    notes = merged
else:
    raw = pretty_midi.PrettyMIDI(str(d / "vocals_basic_pitch.mid"))
    cand = sorted((n for i in raw.instruments for n in i.notes if n.velocity >= 40), key=lambda n: n.start)
    notes = []
    for n in cand:                   # among overlapping notes keep the loudest
        if notes and n.start < notes[-1][1] - 0.03:
            if n.velocity > notes[-1][3]:
                notes[-1] = [n.start, n.end, n.pitch, n.velocity]
            continue
        notes.append([n.start, n.end, n.pitch, n.velocity])
    pitches = np.array([n[2] for n in notes])
    notes = [[s, e, fold(pt, np.median(pitches[max(0, k - 4):k + 5]))] for k, (s, e, pt, _) in enumerate(notes)]

# Real-timing MIDI
real = pretty_midi.PrettyMIDI(initial_tempo=args.bpm)
inst = pretty_midi.Instrument(program=pretty_midi.instrument_name_to_program("Voice Oohs"), name="B chorus melody")
inst.notes = [pretty_midi.Note(velocity=90, pitch=pt, start=s, end=e) for s, e, pt in notes]
real.instruments.append(inst)
real.write(str(d / "chorus_melody.mid"))

# Quantized MIDI: allin1 beats inside the cut are 8th notes at --bpm; 2 sixteenths per beat
info = json.load(open(d / "B_info.json"))
t0, t1 = info["cut_sec"]
a1 = json.load(open(d / "allin1" / (Path(info["source"]).stem + ".json")))
beats = np.array([b for b in a1["beats"] if t0 - 1e-3 <= b <= t1 + 0.5]) - t0
k = np.arange(len(beats))
sixteenth = 60.0 / args.bpm / 4
q = []
for s, e, pt in notes:
    a, b = int(round(2 * np.interp(s, beats, k))), int(round(2 * np.interp(e, beats, k)))
    b = max(b, a + 1)
    if q and a <= q[-1][0]:
        continue
    if q and q[-1][1] > a:
        q[-1][1] = a
    q.append([a, b, pt])
quant = pretty_midi.PrettyMIDI(initial_tempo=args.bpm)
qi = pretty_midi.Instrument(program=inst.program, name="B chorus melody (quantized)")
qi.notes = [pretty_midi.Note(velocity=90, pitch=pt, start=a * sixteenth, end=b * sixteenth) for a, b, pt in q]
quant.instruments.append(qi)
quant.write(str(d / "chorus_melody_quantized.mid"))

# Match against the sung pitch
roll = np.full(len(t), np.nan)
for s, e, pt in notes:
    roll[(t >= s) & (t < e)] = pt
v = voiced & ~np.isnan(sung)
covered = (~np.isnan(roll[v])).mean()
exact = (np.abs(sung - roll)[v & ~np.isnan(roll)] < 0.75).mean()
names = [pretty_midi.note_number_to_name(n[2]) for n in notes]
print(f"{args.method}: {len(notes)} notes, range {min(names, key=pretty_midi.note_name_to_number)}"
      f"-{max(names, key=pretty_midi.note_name_to_number)}; sung time covered {covered:.0%}, pitch match {exact:.0%}")
print(" ".join(names))

# Preview: vocal left, melody tone right (real timing)
tone = np.zeros_like(voc)
for s, e, pt in notes:
    a, b = int(s * SR), min(int(e * SR), len(tone))
    tt = np.arange(b - a) / SR
    env = np.minimum(1, np.minimum(tt / 0.01, tt[::-1] / 0.03))
    tone[a:b] += 0.25 * env * np.sin(2 * np.pi * pretty_midi.note_number_to_hz(pt) * tt)
mix = np.stack([voc, tone])
mix /= max(1e-6, np.abs(mix).max())
sf.write(d / "melody_preview.wav", mix.T, SR)
print(f"Wrote chorus_melody.mid, chorus_melody_quantized.mid, melody_preview.wav in {d}")
