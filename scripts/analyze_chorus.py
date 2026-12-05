import json, os, sys
import numpy as np, librosa, pretty_midi

audio_path, midi_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
y, sr = librosa.load(audio_path, sr=22050)

# Tempo
tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
tempo = float(np.atleast_1d(tempo)[0])

# Key (Krumhansl-Schmuckler templates)
chroma = librosa.feature.chroma_cqt(y=y, sr=sr).mean(axis=1)
major = np.array([6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88])
minor = np.array([6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17])
names = ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
scores = []
for i in range(12):
    scores.append((np.corrcoef(chroma, np.roll(major, i))[0, 1], f"{names[i]} major"))
    scores.append((np.corrcoef(chroma, np.roll(minor, i))[0, 1], f"{names[i]} minor"))
key = max(scores)[1]

# Vocal range from the melody MIDI
pm = pretty_midi.PrettyMIDI(midi_path)
pitches = [n.pitch for inst in pm.instruments for n in inst.notes]
lo, hi = min(pitches), max(pitches)

info = {
    "tempo_bpm": round(tempo, 1),
    "key": key,
    "duration_sec": round(len(y) / sr, 2),
    "vocal_range": [pretty_midi.note_number_to_name(lo), pretty_midi.note_number_to_name(hi)],
    "n_beats": len(beats),
}
# Merge into an existing B_info.json (e.g. cut metadata) instead of overwriting it
if os.path.exists(out_path):
    info = {**json.load(open(out_path)), **info}
json.dump(info, open(out_path, "w"), indent=2)
print(info)
