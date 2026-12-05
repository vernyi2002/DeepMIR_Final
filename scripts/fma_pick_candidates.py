"""Shortlist FMA tracks that are good candidates for song B.

Usage:
    python scripts/fma_pick_candidates.py data/fma_metadata work/fma_candidates.csv
"""
import sys
from pathlib import Path

import pandas as pd

meta_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/fma_metadata")
out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("work/fma_candidates.csv")

GENRES = ["Pop", "Rock", "Soul-RnB", "Folk", "Country"]
PER_GENRE = 20

tracks = pd.read_csv(meta_dir / "tracks.csv", index_col=0, header=[0, 1], low_memory=False)

df = pd.DataFrame({
    "title":    tracks[("track", "title")],
    "artist":   tracks[("artist", "name")],
    "album":    tracks[("album", "title")],
    "genre":    tracks[("track", "genre_top")],
    "lang":     tracks[("track", "language_code")],
    "duration": tracks[("track", "duration")],
    "listens":  tracks[("track", "listens")],
    "license":  tracks[("track", "license")].astype(str),
    "date_created": tracks[("track", "date_created")],
    "album_released": tracks[("album", "date_released")],
})

# Instrumentalness only exists for ~13k tracks (Echo Nest features)
try:
    ech = pd.read_csv(meta_dir / "echonest.csv", index_col=0, header=[0, 1, 2], low_memory=False)
    df = df.join(ech[("echonest", "audio_features", "instrumentalness")].rename("instrumentalness"))
except Exception as e:
    print("No echonest features:", e)
    df["instrumentalness"] = float("nan")

# --- Vocal / instrumental signals ---------------------------------------------
INSTRUMENTAL_GENRE_ID = "1235"
genres_all = tracks[("track", "genres_all")].astype(str)
tags = tracks[("track", "tags")].astype(str).str.lower()
is_instr_track = (
    genres_all.str.contains(rf"\b{INSTRUMENTAL_GENRE_ID}\b", regex=True)
    | (tracks[("track", "genre_top")] == "Instrumental")
    | df["title"].astype(str).str.contains(r"instrumental|karaoke|\binst\b", case=False, regex=True)
    | tags.str.contains("instrumental")
)
df["instrumental_tag"] = is_instr_track
# Share of each artist's whole catalog that looks instrumental
artist_instr_share = is_instr_track.groupby(df["artist"]).mean()
df["artist_instr_share"] = df["artist"].map(artist_instr_share)
df["has_lyricist"] = tracks[("track", "lyricist")].notna()

# Direct track page URL (raw_tracks.csv)
try:
    raw = pd.read_csv(meta_dir / "raw_tracks.csv", index_col=0, usecols=["track_id", "track_url"],
                      low_memory=False)
    df = df.join(raw["track_url"])
except Exception as e:
    print("No raw_tracks URLs:", e)
    df["track_url"] = ""

steps = [
    ("genre in " + "/".join(GENRES), df["genre"].isin(GENRES)),
    ("CC Attribution license", df["license"].str.contains("Attribution", case=False)),
    ("no NoDerivatives", ~df["license"].str.contains("Deriv", case=False)),
    ("English or unknown language", df["lang"].isna() | (df["lang"] == "en")),
    ("duration 2.5-5 min", df["duration"].between(150, 300)),
    ("not instrumental (<0.3 or unknown)",
     df["instrumentalness"].isna() | (df["instrumentalness"] < 0.3)),
    ("no instrumental tag/title", ~df["instrumental_tag"]),
    ("artist catalog <30% instrumental", df["artist_instr_share"] < 0.3),
]

keep = pd.Series(True, index=df.index)
print(f"{'all tracks':40s} {len(df):7d}")
for name, mask in steps:
    keep &= mask
    print(f"{name:40s} {int(keep.sum()):7d}")

MAX_PER_ARTIST = 2
# Rank: tracks with a credited lyricist (strong vocal signal) first, then by listens
cand = (df[keep]
        .sort_values(["has_lyricist", "listens"], ascending=[False, False])
        .groupby("artist").head(MAX_PER_ARTIST)
        .groupby("genre").head(PER_GENRE)
        .sort_values(["genre", "has_lyricist", "listens"], ascending=[True, False, False]))
cand.insert(0, "track_id", cand.index)
cand["fma_search"] = ("https://freemusicarchive.org/search?quicksearch="
                      + (cand["artist"].astype(str) + " " + cand["title"].astype(str))
                      .str.replace(" ", "+", regex=False))

out_path.parent.mkdir(parents=True, exist_ok=True)
cand.to_csv(out_path, index=False, encoding="utf-8-sig")
print(f"\nSaved {len(cand)} candidates to {out_path}")
with pd.option_context("display.width", 200, "display.max_colwidth", 40):
    print(cand[["genre", "artist", "title", "listens", "has_lyricist", "license"]].to_string(index=False))
