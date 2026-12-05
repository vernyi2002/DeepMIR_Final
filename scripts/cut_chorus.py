"""Cut song B's chorus automatically with All-In-One (allin1).

allin1 labels sections (intro/verse/chorus/...) and finds beats and downbeats.
This script picks a chorus segment, snaps both ends to downbeats, and writes
<out_dir>/chorus.wav plus cut metadata in <out_dir>/B_info.json.

Run in the `allin1` conda env:
    python scripts/cut_chorus.py "data/B/Jonathan Coulton - Code Monkey.mp3" work/chorus/code_monkey
Options:
    --which N   use the N-th chorus (1-based, default 1)
    --bars N    keep only the first N bars of the chorus (default: whole segment)
    --start SEC ignore the labels: start at the downbeat nearest SEC (e.g. where
                Whisper shows the chorus lyrics begin); use with --bars
    --force     overwrite an existing chorus.wav (otherwise writes chorus_auto.wav)
"""
import argparse
import json
from pathlib import Path

import allin1
import numpy as np
import soundfile as sf
import librosa

p = argparse.ArgumentParser()
p.add_argument("song")
p.add_argument("out_dir")
p.add_argument("--which", type=int, default=1)
p.add_argument("--bars", type=int)
p.add_argument("--start", type=float)
p.add_argument("--force", action="store_true")
args = p.parse_args()

out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)

cached = out_dir / "allin1" / (Path(args.song).stem + ".json")
if cached.exists():
    # allin1.analyze crashes when the result is already cached, so load it directly
    res = allin1.load_result(str(cached))
else:
    res = allin1.analyze(args.song, out_dir=str(out_dir / "allin1"), keep_byproducts=False)
downbeats = np.asarray(res.downbeats)

print(f"BPM {res.bpm}, {len(res.beats)} beats, {len(downbeats)} downbeats")
for s in res.segments:
    print(f"  {s.label:8s} {s.start:7.2f} - {s.end:7.2f}")

def snap(t):
    return float(downbeats[np.argmin(abs(downbeats - t))])


if args.start is not None:
    if not args.bars:
        raise SystemExit("--start needs --bars")
    start = snap(args.start)
    end = float(downbeats[-1])
else:
    # allin1 labels can merge verse/pre-chorus into "chorus"; check against the lyrics
    choruses = [s for s in res.segments if s.label == "chorus"]
    if len(choruses) < args.which:
        raise SystemExit(f"Only {len(choruses)} chorus segment(s) found; use --start.")
    seg = choruses[args.which - 1]
    start, end = snap(seg.start), snap(seg.end)
bars = int(((downbeats >= start - 1e-3) & (downbeats < end - 1e-3)).sum())
if args.bars and args.bars < bars:
    end = float(downbeats[np.searchsorted(downbeats, start - 1e-3) + args.bars])
    bars = args.bars

y, sr = librosa.load(args.song, sr=44100, mono=False)
y = np.atleast_2d(y)
wav, info_path = out_dir / "chorus.wav", out_dir / "B_info.json"
if wav.exists() and not args.force:
    wav, info_path = out_dir / "chorus_auto.wav", out_dir / "B_info_auto.json"
sf.write(wav, y[:, int(start * sr):int(end * sr)].T, sr)

# Fresh metadata for this cut; analyze_chorus.py adds tempo/key/range later
info = {
    "source": args.song,
    "cut_method": "allin1",
    "cut_sec": [round(start, 3), round(end, 3)],
    "duration_sec": round(end - start, 3),
    "bars": bars,
    "allin1_bpm": res.bpm,
    "bar_sec": round(float(np.median(np.diff(downbeats))), 3),
    "allin1_segments": [[s.label, round(s.start, 2), round(s.end, 2)] for s in res.segments],
}
json.dump(info, open(info_path, "w"), indent=2)
print(f"\nChorus: {start:.2f}-{end:.2f} s ({bars} bars) -> {wav}, {info_path}")
