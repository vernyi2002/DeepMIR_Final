"""Merge eval_signal.csv + eval_emb.csv; per-method means over songs and candidates.

Usage: python scripts/summarize_multi.py -> outputs/multi/summary.json, outputs/multi/eval_all.csv
"""
import json
import numpy as np, pandas as pd

OUT = "outputs/multi"
a = pd.read_csv(f"{OUT}/eval_signal.csv")
b = pd.read_csv(f"{OUT}/eval_emb.csv")
d = a.merge(b, on=["song", "method", "cand"], how="left")
d.to_csv(f"{OUT}/eval_all.csv", index=False)
num = [c for c in d.columns if c not in ("song", "method", "cand", "key_A", "chorus_heard", "verse_heard")
       and pd.api.types.is_numeric_dtype(d[c])]
# song-level means first (each song weighs the same), then across songs
per_song = d.groupby(["method", "song"])[num].mean()
per_method = per_song.groupby("method").agg(["mean", "std"])
summary = {"per_song": {f"{m}|{s}": {k: (None if pd.isna(v) else round(float(v), 4)) for k, v in r.items()}
                        for (m, s), r in per_song.iterrows()},
           "per_method": {m: {f"{k}_{st}": (None if pd.isna(v) else round(float(v), 4)) for (k, st), v in r.items()}
                          for m, r in per_method.iterrows()},
           "candidates": json.loads(d.to_json(orient="records"))}
try:
    k = pd.read_csv(f"{OUT}/eval_knob.csv")
    summary["knob"] = json.loads(k.to_json(orient="records"))
except FileNotFoundError:
    pass
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)
cols = ["wave_corr", "chroma_sim", "melody_RCA", "chorus_WER", "verse_WER", "copy_excess", "seam_z",
        "mert_seam_z", "seam_abs_dB", "ltas_gap", "gap_cent_oct", "mert_gap", "era_A", "era_B", "era_gap",
        "clap_text", "key_match", "outro_noise_z"]
with pd.option_context("display.width", 250, "display.max_columns", 30, "display.precision", 2):
    print(per_song.groupby("method")[[c for c in cols if c in per_song]].mean())
