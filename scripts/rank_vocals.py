"""Rank candidate previews by how much lead vocal they contain.

Runs Demucs (htdemucs) on each 30 s preview and measures
  vocal_ratio:   vocal energy / mix energy
  vocal_active:  fraction of 0.5 s frames where the vocal stem is clearly present
plus a rough tempo and the sung language (Whisper language ID on the vocal stem), then writes a ranked CSV and an HTML listening page.

Usage:
    python scripts/rank_vocals.py work/fma_candidates.csv data/previews work/ranked
"""
import html
import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model
import whisper

csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("work/fma_candidates.csv")
prev_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data/previews")
out_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("work/ranked")
out_dir.mkdir(parents=True, exist_ok=True)

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = get_model("htdemucs").to(dev).eval()
SR = model.samplerate
VOC = model.sources.index("vocals")
asr = whisper.load_model("medium", device=dev)


def sung_language(voc):
    """Whisper language ID on the vocal stem (16 kHz, first 30 s)."""
    audio = whisper.pad_or_trim(librosa.resample(voc, orig_sr=SR, target_sr=16000).astype(np.float32))
    mel = whisper.log_mel_spectrogram(audio, n_mels=asr.dims.n_mels).to(dev)
    _, probs = asr.detect_language(mel)
    lang = max(probs, key=probs.get)
    return lang, float(probs[lang]), float(probs.get("en", 0.0))

cand = pd.read_csv(csv_path)
rows = []
for tid in cand["track_id"]:
    path = prev_dir / f"{int(tid):06d}.mp3"
    if not path.exists():
        continue
    try:
        y, _ = librosa.load(path, sr=SR, mono=False)
    except Exception:            # a few FMA mp3s are corrupt
        print(f"{tid}: unreadable, skipped")
        continue
    y = np.atleast_2d(y)
    if y.shape[0] == 1:
        y = np.repeat(y, 2, axis=0)
    mix = torch.tensor(y, dtype=torch.float32)
    ref = mix.mean(0)
    with torch.no_grad():
        src = apply_model(model, ((mix - ref.mean()) / (ref.std() + 1e-8))[None].to(dev),
                          device=dev, progress=False)[0]
    voc = (src[VOC] * (ref.std() + 1e-8)).mean(0).cpu().numpy()
    mono = y.mean(0)

    hop = SR // 2
    v_rms = librosa.feature.rms(y=voc, frame_length=hop, hop_length=hop)[0]
    m_rms = librosa.feature.rms(y=mono, frame_length=hop, hop_length=hop)[0]
    active = (v_rms > 0.25 * m_rms) & (m_rms > 1e-3)
    tempo, _ = librosa.beat.beat_track(y=librosa.resample(mono, orig_sr=SR, target_sr=22050), sr=22050)

    lang, lang_p, en_p = sung_language(voc)
    rows.append({
        "track_id": tid,
        "sung_lang": lang,
        "sung_lang_p": round(lang_p, 2),
        "english_p": round(en_p, 2),
        "vocal_ratio": float((voc ** 2).sum() / ((mono ** 2).sum() + 1e-9)),
        "vocal_active": float(active.mean()),
        "tempo_est": round(float(np.atleast_1d(tempo)[0]), 1),
    })
    print(f"{tid}: ratio={rows[-1]['vocal_ratio']:.2f} active={rows[-1]['vocal_active']:.2f} lang={lang}({lang_p:.2f})")

df = cand.merge(pd.DataFrame(rows), on="track_id")
df["vocal_score"] = 0.5 * df["vocal_active"] + 0.5 * df["vocal_ratio"].clip(upper=1)
# Non-English (or unclear) singing goes to the bottom; vocal score orders within each group
df["english"] = (df["sung_lang"] == "en") & (df["vocal_score"] > 0.1)
df = df.sort_values(["english", "vocal_score"], ascending=[False, False])
df.to_csv(out_dir / "ranked.csv", index=False, encoding="utf-8-sig")

# Listening page: open work/ranked/listen.html in a browser
rel = Path("../../") / prev_dir
items = []
for i, r in enumerate(df.itertuples(), 1):
    items.append(
        f"<tr><td>{i}</td><td>{r.track_id}</td><td>{html.escape(str(r.genre))}</td>"
        f"<td><b>{html.escape(str(r.title))}</b><br>{html.escape(str(r.artist))}</td>"
        f"<td>{r.sung_lang} ({r.sung_lang_p:.2f})</td><td>{r.vocal_score:.2f}</td><td>{r.tempo_est}</td><td>{r.duration}s</td>"
        f"<td><audio controls preload=none src='{rel}/{int(r.track_id):06d}.mp3'></audio></td>"
        # Old track URLs from the 2017 metadata are often dead now; search is the fallback
        f"<td><a href='{html.escape(str(r.track_url))}'>page</a> · "
        f"<a href='{html.escape(str(r.fma_search))}'>search</a></td></tr>")
(out_dir / "listen.html").write_text(
    "<meta charset=utf-8><title>Song B candidates</title>"
    "<style>body{font-family:sans-serif;margin:16px}td,th{padding:4px 8px;border-bottom:1px solid #ddd}</style>"
    "<h2>Song B candidates (English first, then by vocal score)</h2>"
    "<table><tr><th>#</th><th>id</th><th>genre</th><th>track</th><th>sung lang</th><th>vocal</th><th>bpm</th>"
    "<th>len</th><th>30 s preview</th><th></th></tr>" + "".join(items) + "</table>",
    encoding="utf-8")
print(f"\nWrote {out_dir/'ranked.csv'} and {out_dir/'listen.html'}")
with pd.option_context("display.width", 200):
    print(df[["track_id", "genre", "artist", "title", "sung_lang", "sung_lang_p", "vocal_score", "tempo_est"]].head(40).to_string(index=False))
