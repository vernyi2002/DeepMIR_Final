# Guide: First Song Generation (Song A + Chorus of Song B)

> Goal: produce **one** complete song A that contains song B's chorus, end to end, before doing any artist analysis, era analysis or retrieval.
> Song B and the A specification are chosen by hand ("fake" conditions). The retrieval and era steps are added later.
> Status: untested. Commands and library versions may change. If a command fails, check that tool's README.

---

## 0. What you need

| Item | Needed now? | Notes |
| --- | --- | --- |
| One song B (audio with a clear sung chorus) | **Yes** | A single file. No dataset needed |
| A hand-written A specification | **Yes** | `specs/A_spec.json` (Section 4) |
| GPU with ~12 GB+ VRAM | **Yes** | Check with `nvidia-smi` |
| Pretrained model weights | **Yes** (downloaded automatically) | Demucs, Basic Pitch, Whisper, ACE-Step download their own weights on first run |
| Large datasets (Music4All, FMA, etc.) | **No** | Only needed later for retrieval, evaluation or LoRA training |

### Melody datasets for later (not needed for the first song)

| Dataset | Content | Later use |
| --- | --- | --- |
| MIR-ST500 | 500 Mandarin pop songs with vocal note labels | Measure melody transcription accuracy |
| DALI | ~5k songs, vocal notes aligned to lyrics | Lyric–melody fitting, evaluation |
| POP909 | 909 Mandarin pop MIDI (melody, chords, structure) | Symbolic melody planning (Route B) |
| Lakh MIDI | 176k MIDI files | Melody infilling tests or training |
| MedleyDB | Stems + melody pitch labels | Check pitch tracking quality |

---

## 1. Environment setup (Windows)

```powershell
# Install Miniconda first, then:
conda create -n mir python=3.10 -y
conda activate mir

# Check the GPU
nvidia-smi

# PyTorch with CUDA (get the exact command for your CUDA version from pytorch.org)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

# Analysis tools
pip install demucs basic-pitch openai-whisper librosa soundfile numpy pretty_midi mir_eval
```

Also install:
- **Audacity** (free): listening, cutting and checking audio
- **MuseScore** (free): viewing and fixing MIDI melodies

If a package will not install on Windows, try a fresh conda environment with Python 3.10, or use WSL.

### Folder layout

```
Final Project/
  data/B/            <- song B audio
  work/chorus/       <- cut chorus and analysis outputs
  work/canvas/       <- prepared input for generation
  outputs/           <- generated songs
  specs/A_spec.json  <- fake A condition
  scripts/           <- Python scripts from this guide
```

---

## 2. Pick song B and cut the chorus

### 2.1 Choosing B

- **Anything you will publish or demo publicly:** use a CC-licensed vocal track from FMA (freemusicarchive.org) or Jamendo (jamendo.com).
- **Private experiments only:** a song you own is fine for course research. Do not publish the output.
- Choose a song with:
  - a **clear, repeated chorus**
  - prominent lead vocals
  - a steady tempo (no live recordings or tempo changes for the first try)

Save it as `data/B/B.wav` (or `.mp3`).

### 2.2 Cutting the chorus

Do this by hand in Audacity:
1. Find the chorus.
2. Cut **exactly on bar boundaries**: start on a downbeat, end on a downbeat.
3. Export as `work/chorus/chorus.wav`.

Automatic structure tools such as `allin1` can label the chorus, but they are hard to install on Windows. Skip them for now.

---

## 3. Analyse the chorus (melody, lyrics, tempo, key)

### 3.1 Separate vocals

```powershell
python -m demucs --two-stems=vocals -n htdemucs work/chorus/chorus.wav -o work/chorus/
# Output: work/chorus/htdemucs/chorus/vocals.wav and no_vocals.wav
```

### 3.2 Extract the melody as MIDI

```powershell
basic-pitch work/chorus/ work/chorus/htdemucs/chorus/vocals.wav
# Output: work/chorus/vocals_basic_pitch.mid
```

Open the MIDI in MuseScore and **listen to it**. Basic Pitch makes mistakes: octave jumps, split notes and extra notes. For 1–3 choruses, fix the notes by hand and save the result as `work/chorus/chorus_melody.mid`. This is your **ground-truth chorus melody**.

### 3.3 Lyrics with timing

```powershell
whisper work/chorus/htdemucs/chorus/vocals.wav --model medium --word_timestamps True --output_format json --output_dir work/chorus/
```

Whisper often mishears sung words. Correct the lyrics by hand and save them as `work/chorus/chorus_lyrics.txt`.

### 3.4 Tempo, key and vocal range

Save as `scripts/analyze_chorus.py`:

```python
import json, sys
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
json.dump(info, open(out_path, "w"), indent=2)
print(info)
```

Run:

```powershell
python scripts/analyze_chorus.py work/chorus/chorus.wav work/chorus/chorus_melody.mid work/chorus/B_info.json
```

Check the results by ear:
- Automatic tempo is often off by a factor of two (half or double time).
- The key estimate can confuse relative major and minor (for example C major vs A minor).

---

## 4. Write the fake A specification

`specs/A_spec.json`:

```json
{
  "genre": "modern R&B",
  "tags": "r&b, smooth, 808, male vocal, 2020s",
  "tempo_bpm": 92,
  "key": "A minor",
  "vocal_range": ["A2", "E4"],
  "structure": ["intro", "verse", "pre-chorus", "chorus", "verse", "pre-chorus", "chorus", "outro"],
  "chorus_source": "B",
  "length_sec": 150
}
```

For the first run, keep A's tempo and key **close to B's** (within about 10 BPM and 2 semitones). That tests the pipeline before testing hard cross-era cases.

---

## 5. Generation

There are two routes. **Start with Route A.** It is the easiest, and it is also the baseline for later comparisons.

### Route A: Audio outpainting with ACE-Step (baseline)

Idea: place B's chorus on a timeline at the planned positions, leave the other sections empty, and let ACE-Step **repaint** (fill in) the empty regions.

#### 5.1 Build the canvas

Save as `scripts/build_canvas.py`. Set `b_bpm`, `a_bpm` and `semitones` from `B_info.json` and `A_spec.json`.

```python
import numpy as np, librosa, soundfile as sf

SR = 44100
chorus, _ = librosa.load("work/chorus/chorus.wav", sr=SR, mono=False)

b_bpm, a_bpm = 96.0, 92.0   # B tempo -> A tempo
semitones = -1               # B key -> A key

def process(ch):
    ch = librosa.effects.time_stretch(ch, rate=a_bpm / b_bpm)
    return librosa.effects.pitch_shift(ch, sr=SR, n_steps=semitones)

chorus = np.stack([process(c) for c in np.atleast_2d(chorus)])

# Section lengths at A's tempo (one bar of 4/4)
bar = 4 * 60 / a_bpm
plan = [("intro", 4*bar), ("verse", 8*bar), ("pre", 4*bar), ("CHORUS", None),
        ("verse", 8*bar), ("pre", 4*bar), ("CHORUS", None), ("outro", 4*bar)]

pieces, t, regions = [], 0.0, []
for name, dur in plan:
    if name == "CHORUS":
        pieces.append(chorus)
        t += chorus.shape[1] / SR
    else:
        n = int(dur * SR)
        pieces.append(np.zeros((chorus.shape[0], n)))
        regions.append((name, round(t, 2), round(t + dur, 2)))
        t += dur

canvas = np.concatenate(pieces, axis=1)
sf.write("work/canvas/canvas.wav", canvas.T, SR)
print("Regions to repaint (sec):", regions)
```

Run:

```powershell
python scripts/build_canvas.py
```

Note: `librosa` time-stretch and pitch-shift sound slightly robotic. That is acceptable for a first test. Switch to Rubber Band (`pyrubberband`) later for better quality.

#### 5.2 Run ACE-Step

1. Clone the ACE-Step 1.5 repository and follow its README. It usually includes a Gradio web UI.
2. Use the **repaint / edit** mode:
   - Input audio: `work/canvas/canvas.wav`
   - Repaint regions: the time ranges printed by `build_canvas.py`
   - Tags / prompt: the `tags` field from `A_spec.json`
   - Lyrics, with section markers:
     ```
     [verse]
     (placeholder lyrics, or lyrics written by an LLM)
     [pre-chorus]
     (placeholder)
     [chorus]
     (B's corrected chorus lyrics)
     ```
3. Generate 4–8 candidates and keep the best one. **Record how many candidates you generated.** The proposal requires an equal candidate budget across methods.

The exact mode and parameter names in ACE-Step 1.5 are unverified, so check the README. If repaint only accepts one region at a time, repaint the regions one after another.

#### 5.3 Fallback: extend

If repaint is hard to use, use **extend** instead: start from the chorus, generate what comes after it, then generate what comes before it.

### Route B: Melody-first / symbolic (later)

This route is closer to the "plan the score first, then render audio" innovation. Start it only after Route A works.

1. Place the corrected chorus melody MIDI at its planned positions in a longer MIDI timeline.
2. Use **Anticipatory Music Transformer** (which supports infilling) to generate verse and pre-chorus melodies around the fixed chorus notes.
3. Render to audio: give the lead sheet to a melody-controllable model, or sing it with a singing voice synthesizer.

Rendering is the hard part, and it is an open research question in the proposal.

---

## 6. Check the result

| Check | How |
| --- | --- |
| Chorus melody retained | Run Basic Pitch on the chorus region of the output and compare with `chorus_melody.mid` (pitch overlap, `mir_eval.melody`) |
| Chorus lyrics retained | Run Whisper on the output chorus region and compare with `chorus_lyrics.txt` (word error rate) |
| Tempo stable | `librosa.beat.beat_track` on each section |
| Key matches A | Run the key part of `analyze_chorus.py` on each section |
| Seams | **Listen.** Write down the timestamp where any join sounds pasted |

### Log every run

Keep `outputs/log.csv`:

```
run_id,B,A_spec,method,n_candidates,chosen,notes
001,B.wav,A_spec.json,routeA_repaint,6,cand3,"seam at 0:42 sounds pasted; verse key ok"
```

You will need this log for the report and for fair comparisons between methods.

---

## 7. Week 1 checklist

- [ ] Set up the environment and confirm the GPU works
- [ ] Pick **one** song B and cut the chorus
- [ ] Run Demucs, Basic Pitch and Whisper; fix the melody and lyrics by hand
- [ ] Run `analyze_chorus.py`; check tempo and key by ear
- [ ] Write `A_spec.json` with tempo and key close to B's
- [ ] Build `canvas.wav` and run ACE-Step repaint to produce **one** output song
- [ ] Listen, log the result, and note what sounds wrong

## 8. After the first song works

1. Add more choruses (3–5) from different genres.
2. Increase the tempo and key gap between A and B.
3. Compare **fixed structure** vs **planned structure** with the same model, inputs, length and candidate budget.
4. Add artist A analysis and retrieval of B (Music4All, Discogs-VI-YT, Harmonix Set).
5. Try Route B (melody-first).
