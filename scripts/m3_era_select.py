"""Module 3: pick a genre-matched, artist-capped FMA set for era statistics and the era classifier.

Classes by album.date_released: pre2000 / 2000s / 2010s. FMA has few old tracks (~1.7k, 254 artists),
so every old track is used (max CAP_OLD per artist) and the two modern classes are sampled to the same
size with the same genre_top distribution (so the classifier cannot shortcut on genre) and max
CAP_NEW tracks per artist. Split is by artist (train/val/test 70/15/15).

Usage (mir env): python scripts/m3_era_select.py   -> work/era/fma_era.csv
"""
from pathlib import Path
import numpy as np, pandas as pd

CAP_OLD, CAP_NEW, SEED = 25, 5, 0
OUT = Path("work/era/fma_era.csv")

t = pd.read_csv("data/fma_metadata_raw/tracks.csv", index_col=0, header=[0, 1], low_memory=False)
df = pd.DataFrame({"track_id": t.index,
                   "artist_id": t[("artist", "id")].values,
                   "year": pd.to_datetime(t[("album", "date_released")], errors="coerce").dt.year.values,
                   "genre": t[("track", "genre_top")].fillna("Unknown").values}).dropna(subset=["year"])
df = df[(df.year >= 1950) & (df.year <= 2019)]
df["era"] = np.select([df.year < 2000, df.year < 2010], ["pre2000", "2000s"], "2010s")
rng = np.random.default_rng(SEED)


def cap(d, k):
    return d.groupby("artist_id", group_keys=False).apply(lambda g: g.sample(min(len(g), k), random_state=SEED))


old = cap(df[df.era == "pre2000"], CAP_OLD)
want = old.genre.value_counts()
parts = [old]
for era in ["2000s", "2010s"]:
    pool = cap(df[df.era == era], CAP_NEW)
    for g, n in want.items():
        p = pool[pool.genre == g]
        if len(p) < n:            # rare genre in the modern pool: take what exists, top up from Rock/Experimental later
            print(f"{era}: only {len(p)}/{n} for {g}")
        parts.append(p.sample(min(n, len(p)), random_state=SEED))
sel = pd.concat(parts)

# artist-level split
arts = sel.artist_id.unique()
rng.shuffle(arts)
n = len(arts)
split = {a: ("train" if i < .7 * n else "val" if i < .85 * n else "test") for i, a in enumerate(arts)}
sel["split"] = sel.artist_id.map(split)

OUT.parent.mkdir(parents=True, exist_ok=True)
sel.to_csv(OUT, index=False)
print(pd.crosstab(sel.era, sel.split, margins=True))
print(sel.groupby("era").artist_id.nunique().rename("artists"))
