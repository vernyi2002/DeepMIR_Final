"""D3 test set, step 2: prepare each song B end to end (no hand steps) and build all canvases.

Per chosen FMA track (work/d3/chosen.csv, from the rank_vocals output):
  fetch   full track -> data/D3/<tid>.mp3                                  (scripts/fma_fetch.py)
  cut     first chorus, 8 bars, snapped to downbeats -> work/chorus/d3_<tid>/ (scripts/cut_chorus.py, allin1 env)
  proc    Demucs two-stem split; Whisper chorus lyrics; key (Krumhansl) and allin1 tempo; vocal gender from
          median pYIN pitch -> B_info.json, chorus_lyrics.txt
  spec    A spec = modern (2020s) version of the track's broad genre at B's tempo and key, with original
          verse / pre-chorus lyrics from work/d3/lyrics_bank.json (entry i for the i-th song) -> specs/d3/
  canvas  plan intro:4, verse:8, pre:4, CHORUS, outro:4 (same as the bench) -> work/canvas/d3/canvas_<k>.wav
          plus two test canvases:
            T  B pitch-shifted by +2 st (-2 if B is above F#), text key left at the ORIGINAL key
            S  B replaced by the chorus of a partner song from the other era group, conformed to this
               song's tempo and key (partner = closest tempo, then key); the text spec is unchanged
The 4 bench songs are added to the list as they are (their canvases already exist).

Usage (mir env, from the project root):
    python scripts/d3_prep.py prep      (fetch/cut/proc/spec/canvas for every chosen song, skips done ones)
    python scripts/d3_prep.py tests     (T and S canvases once all songs are prepared)
  -> work/d3/songs.json (one entry per usable song)
"""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd, librosa, soundfile as sf

os.environ["PATH"] = f"{Path.home()}/.local/ffmpeg-bin:" + os.environ["PATH"]     # whisper and demucs need ffmpeg
MIR = str(Path.home() / "miniconda3/envs/mir/bin/python")
ALLIN1 = str(Path.home() / "miniconda3/envs/allin1/bin/python")
NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
PLAN = "intro:4,verse:8,pre:4,CHORUS,outro:4"
STYLE = {   # broad FMA genre -> modern A style (same wording as the bench specs)
    "Rock": "modern indie rock, 2020s, polished production, punchy tight drums, clean electric guitars, deep bass, {v} vocal, energetic, wide stereo, bright modern mix",
    "Pop": "modern pop, 2020s, polished production, crisp drums, lush synth pads, deep bass, {v} vocal, catchy, wide stereo, bright modern mix",
    "Folk": "modern indie folk pop, 2020s, warm acoustic guitar, soft piano, subtle drums, {v} vocal, intimate, heartfelt, polished modern mix",
    "Soul-RnB": "modern r&b, 2020s, smooth, 808 bass, crisp hi-hats, lush electric piano, {v} vocal, soulful, polished, wide stereo",
    "Electronic": "modern indie electronic pop, 2020s, polished production, tight drum machine, glossy synths, deep bass, {v} vocal, wide stereo, bright modern mix",
}
STYLE["Experimental"] = STYLE["Electronic"]
STYLE["Unknown"] = STYLE["Blues"] = STYLE["Country"] = STYLE["Rock"]
BENCH = {"stand_up": 1985, "sailor": 1992, "old_love": 2008, "something": None}


def sh(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{cmd[1] if len(cmd) > 1 else cmd}: {r.stderr[-600:]}")
    return r.stdout


def key_of(y, sr):
    ch = librosa.feature.chroma_cqt(y=y, sr=sr).mean(1)
    return max((np.corrcoef(ch, np.roll(t, i))[0, 1], f"{NAMES[i]} {m}") for i in range(12)
               for m, t in [("major", MAJ), ("minor", MIN)])[1]


def cut(mp3, C, bars=8):
    """8 bars of B from the allin1 analysis (run through cut_chorus.py so it is cached in C/allin1).
    allin1's first "chorus" can be a stub at the end, its downbeats can stop early, and some songs get no
    chorus label at all, so: first chorus segment that holds 8 bars, else the longest chorus, else
    (cut_fallback) the non-intro/outro segment nearest the song's middle. Snap to a downbeat only if one is
    within half a bar."""
    a = C / "allin1" / (mp3.stem + ".json")
    if not a.exists():
        try:
            sh([ALLIN1, "scripts/cut_chorus.py", str(mp3), str(C), "--start", "0", "--bars", "1", "--force"])
        except RuntimeError:
            pass
    A = json.load(open(a))
    db = np.array(A["downbeats"])
    bar = float(np.median(np.diff(db))) if len(db) > 4 else 240 / A["bpm"]
    segs = [(s["label"], s["start"], s["end"]) for s in A["segments"]]
    end = segs[-1][2]
    fits = lambda s: s[1] + bars * bar <= end - 1
    ch = [s for s in segs if s[0] == "chorus" and fits(s)]
    full = [s for s in ch if s[2] - s[1] >= (bars - .5) * bar]
    fallback = not ch
    if full:
        pick = full[0]
    elif ch:
        pick = max(ch, key=lambda s: s[2] - s[1])
    else:
        body = [s for s in segs if s[0] not in ("start", "end", "intro", "outro", "inst") and fits(s)]
        if not body:
            raise RuntimeError("no usable section")
        pick = min(body, key=lambda s: abs((s[1] + s[2]) / 2 - end * 0.45))
    t0 = pick[1]
    if len(db) and np.min(abs(db - t0)) < bar / 2:
        t0 = float(db[np.argmin(abs(db - t0))])
    y, sr = librosa.load(mp3, sr=44100, mono=False)
    y = np.atleast_2d(y)
    seg = y[:, int(t0 * sr):int((t0 + bars * bar) * sr)]
    sf.write(C / "chorus.wav", seg.T, sr)
    json.dump(dict(source=str(mp3), cut_method="allin1+d3_prep", cut_sec=[round(t0, 3), round(t0 + bars * bar, 3)],
                   duration_sec=round(bars * bar, 3), bars=bars, allin1_bpm=A["bpm"], bar_sec=round(bar, 3),
                   section_label=pick[0], cut_fallback=fallback,
                   allin1_segments=[[s[0], round(s[1], 2), round(s[2], 2)] for s in segs]),
              open(C / "B_info.json", "w"), indent=2)


def prep_one(r, lyr):
    tid, k = int(r.track_id), f"d3_{int(r.track_id)}"
    C, mp3 = Path(f"work/chorus/{k}"), Path(f"data/D3/{int(r.track_id):06d}.mp3")
    if not mp3.exists():
        sh([MIR, "scripts/fma_fetch.py", "full", str(tid), "data/D3"])
    if not (C / "chorus.wav").exists():
        cut(mp3, C)
    voc = C / "htdemucs/chorus/vocals.wav"
    if not voc.exists():
        sh([MIR, "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs", str(C / "chorus.wav"), "-o", str(C)])
    info = json.load(open(C / "B_info.json"))
    if "key" not in info:
        y, sr = librosa.load(C / "chorus.wav", sr=22050)
        v, _ = librosa.load(voc, sr=22050)
        f0, vf, _ = librosa.pyin(v, fmin=70, fmax=800, sr=22050, hop_length=1024)
        f0 = f0[vf]
        bpm = float(info["allin1_bpm"])
        info.update(tempo_bpm=bpm, key=key_of(y, sr),
                    vocal="female" if len(f0) and np.median(f0) > 175 else "male",
                    voiced_share=round(float(np.mean(vf)), 2))
        json.dump(info, open(C / "B_info.json", "w"), indent=2)
    if not (C / "chorus_lyrics.txt").exists():
        import whisper
        global _asr
        if "_asr" not in globals():
            _asr = whisper.load_model("medium")
        txt = _asr.transcribe(str(voc), language="en", condition_on_previous_text=False)["text"].strip()
        lines = [s.strip(" ,") for s in txt.replace("?", "?\n").replace(".", "\n").replace("!", "!\n").split("\n") if s.strip(" ,")]
        (C / "chorus_lyrics.txt").write_text("\n".join(lines[:6]) + "\n")
    # A spec + lyrics
    S = Path("specs/d3"); S.mkdir(parents=True, exist_ok=True)
    chorus = (C / "chorus_lyrics.txt").read_text().strip() or "(instrumental)"
    verse, pre = lyr["verse"], lyr["pre"]
    (S / f"A_lyrics_{k}.txt").write_text(f"[intro]\n\n[verse]\n{verse}\n\n[pre-chorus]\n{pre}\n\n[chorus]\n{chorus}\n\n[outro]\n")
    spec = dict(genre=STYLE[r.genre].split(",")[0], tags=STYLE[r.genre].format(v=info["vocal"]),
                tempo_bpm=round(info["tempo_bpm"]), key=info["key"], structure=["intro", "verse", "pre-chorus", "chorus", "outro"],
                chorus_source=f"B: {r.artist} - {r.title} (FMA {tid}, {int(r.year)}), {info['cut_sec'][0]}-{info['cut_sec'][1]} s",
                era=dict(B=int(r.year), A="2020s"), group="cross" if r.era == "pre2000" else "same")
    json.dump(spec, open(S / f"A_spec_{k}.json", "w"), indent=2)
    canvas(k, C / "chorus.wav", C / "B_info.json", S / f"A_spec_{k}.json", f"work/canvas/d3/canvas_{k}.wav")
    return dict(key=k, tid=tid, year=int(r.year), group=spec["group"], genre=r.genre, artist=r.artist, title=r.title,
                bpm=spec["tempo_bpm"], bkey=spec["key"], voiced=info["voiced_share"], chorus_sec=info["duration_sec"])


def canvas(k, chorus, b_info, a_spec, out, **kw):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    extra = sum([[f"--{a}", str(v)] for a, v in kw.items()], [])
    sh([MIR, "scripts/build_canvas.py", "--chorus", str(chorus), "--b_info", str(b_info), "--a_spec", str(a_spec),
        "--out", str(out), "--plan", PLAN] + extra)


def prep():
    chosen = pd.read_csv("work/d3/chosen.csv")
    bank = json.load(open("work/d3/lyrics_bank.json"))
    songs, failed = [], {}
    for i, r in enumerate(chosen.itertuples()):
        try:
            songs.append(prep_one(r, bank[i])); print("ok", songs[-1], flush=True)
        except Exception as e:
            failed[int(r.track_id)] = str(e)[-300:]; print("FAILED", r.track_id, failed[int(r.track_id)], flush=True)
    for k, y in BENCH.items():
        s = json.load(open(f"specs/A_spec_{k}.json"))
        songs.append(dict(key=k, tid=None, year=y, group="cross" if y and y < 2000 else "same", genre=s["genre"],
                          artist=s["chorus_source"].split(" - ")[0][3:], title=k, bpm=s["tempo_bpm"], bkey=s["key"], bench=True))
    json.dump(songs, open("work/d3/songs.json", "w"), indent=1)
    json.dump(failed, open("work/d3/failed.json", "w"), indent=1)
    print(len(songs), "songs,", len(failed), "failed")


def paths(s):
    if s.get("bench"):
        return f"work/chorus/{s['key']}/chorus.wav", f"work/chorus/{s['key']}/B_info.json", f"specs/A_spec_{s['key']}.json"
    k = s["key"]
    return f"work/chorus/{k}/chorus.wav", f"work/chorus/{k}/B_info.json", f"specs/d3/A_spec_{k}.json"


def tests():
    songs = json.load(open("work/d3/songs.json"))
    tonic = lambda key: (NAMES.index(key.split()[0]) + (3 if key.split()[1] == "minor" else 0)) % 12
    for s in songs:
        ch, bi, sp = paths(s)
        spec = json.load(open(sp))
        b = json.load(open(bi))
        # T: B transposed, text key unchanged. Bench canvases use their own b_bpm (no stretch), keep that.
        st = 2 if tonic(spec["key"]) < 6 else -2
        canvas(s["key"], ch, bi, sp, f"work/canvas/d3/canvas_{s['key']}_T.wav", b_bpm=spec["tempo_bpm"],
               a_bpm=spec["tempo_bpm"], semitones=st)
        s["T_semitones"] = st
        # S: partner from the other group, closest tempo then key
        others = [o for o in songs if o["group"] != s["group"]]
        def cost(o):
            r = abs(np.log2(o["bpm"] / s["bpm"]))
            d = (tonic(spec["key"]) - tonic(o["bkey"])) % 12
            return (round(r, 2), min(d, 12 - d))
        o = min(others, key=cost)
        och, obi, osp = paths(o)
        canvas(s["key"], och, obi, sp, f"work/canvas/d3/canvas_{s['key']}_S.wav", b_bpm=o["bpm"], a_bpm=spec["tempo_bpm"])
        s["S_partner"], s["S_tempo_ratio"] = o["key"], round(spec["tempo_bpm"] / o["bpm"], 3)
        print(s["key"], "T", st, "| S partner", o["key"], s["S_tempo_ratio"], flush=True)
    json.dump(songs, open("work/d3/songs.json", "w"), indent=1)


if __name__ == "__main__":
    {"prep": prep, "tests": tests}[sys.argv[1]]()
