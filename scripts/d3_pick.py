"""D3 test set, step 1: candidate songs B for the unified protocol (Module 3 RRI with error bars).

Pool = FMA era previews already in data/fma_era (work/era/fma_era.csv): pre2000 (cross-era: old B under a
modern A spec) and 2010s (same-era control). Vocal genres only, one track per artist, artists of the 4
bench songs excluded, 2-7 min tracks. Writes a candidate CSV in the format scripts/rank_vocals.py expects.

Usage (mir env):
    python scripts/d3_pick.py                       -> work/d3/candidates.csv
    python scripts/rank_vocals.py work/d3/candidates.csv data/fma_era work/d3/ranked
"""
from pathlib import Path
import pandas as pd

GENRES = ["Rock", "Pop", "Folk", "Soul-RnB", "Country", "Blues", "Unknown", "Experimental", "Electronic"]
BENCH_ARTISTS = ["Throwing Muses", "Nisi Period", "Lior", "airtone", "Pitchman", "Mesmerists"]
PER_ERA = 160

t = pd.read_csv("data/fma_metadata_raw/tracks.csv", index_col=0, header=[0, 1], low_memory=False)
era = pd.read_csv("work/era/fma_era.csv")
era = era[era.era.isin(["pre2000", "2010s"]) & era.genre.isin(GENRES)]
m = pd.DataFrame({"track_id": t.index, "title": t[("track", "title")].values, "artist": t[("artist", "name")].values,
                  "album": t[("album", "title")].values, "lang": t[("track", "language_code")].values,
                  "duration": t[("track", "duration")].values, "listens": t[("track", "listens")].values,
                  "license": t[("track", "license")].astype(str).values,
                  "album_released": t[("album", "date_released")].values})
c = era.merge(m, on="track_id")
c = c[c.duration.between(120, 420) & ~c.artist.isin(BENCH_ARTISTS) & (c.lang.eq("en") | c.lang.isna())]
# one track per artist: the most-listened one (more likely a real song with a chorus)
c = c.sort_values("listens", ascending=False).drop_duplicates("artist_id")
c = pd.concat([g.head(PER_ERA) for _, g in c.groupby("era")])
Path("work/d3").mkdir(parents=True, exist_ok=True)
c.to_csv("work/d3/candidates.csv", index=False)
print(c.groupby(["era", "genre"]).size().unstack(0).fillna(0).astype(int).to_string())
print(len(c), "candidates")
