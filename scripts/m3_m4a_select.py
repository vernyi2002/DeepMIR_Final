"""Module 3: pick a balanced, genre-matched Music4All subset for the era classifier.

Classes by Spotify release year: 60s70s (1960-1979), 80s, 90s, 2000s, 2010s. Per class N clips, max CAP
per artist, genre distribution matched to the smallest class (first genre tag, top 25 else "other").
Titles containing "remaster" are dropped (release year often = remaster year). Split by artist 70/15/15.

Usage (mir env): python scripts/m3_m4a_select.py
  -> work/era/m4a_era.csv, work/era/m4a_list.txt (zip member paths for 7z x ... @m4a_list.txt)
"""
from pathlib import Path
import numpy as np, pandas as pd

N, CAP, SEED = 2000, 5, 0
M4A = Path.home() / "datasets/music4all/music4all"
m = pd.read_csv(M4A / "id_metadata.csv", sep="\t")
d = (m.merge(pd.read_csv(M4A / "id_information.csv", sep="\t"), on="id")
      .merge(pd.read_csv(M4A / "id_genres.csv", sep="\t"), on="id"))
d = d[(d.release >= 1960) & ~d.song.str.contains("remaster", case=False, na=False)].copy()
d["era"] = pd.cut(d.release, [1959, 1979, 1989, 1999, 2009, 2019], labels=["60s70s", "80s", "90s", "2000s", "2010s"]).astype(str)
g1 = d.genres.str.split(",").str[0].fillna("other")
top = g1.value_counts().index[:25]
d["genre"] = np.where(g1.isin(top), g1, "other")

d = d.groupby("artist", group_keys=False).apply(lambda g: g.sample(min(len(g), CAP), random_state=SEED))
small = d.era.value_counts().idxmin()
share = d[d.era == small].genre.value_counts(normalize=True)
parts = []
for era, g in d.groupby("era"):
    for gen, s in share.items():
        pool = g[g.genre == gen]
        parts.append(pool.sample(min(len(pool), int(round(s * N))), random_state=SEED))
sel = pd.concat(parts)

rng = np.random.default_rng(SEED)
arts = sel.artist.unique(); rng.shuffle(arts)
n = len(arts)
sel["split"] = sel.artist.map({a: ("train" if i < .7 * n else "val" if i < .85 * n else "test") for i, a in enumerate(arts)})
sel[["id", "artist", "song", "release", "era", "genre", "split"]].to_csv("work/era/m4a_era.csv", index=False)
Path("work/era/m4a_list.txt").write_text("".join(f"music4all/audios/{i}.mp3\n" for i in sel.id))
print(pd.crosstab(sel.era, sel.split, margins=True))
print(sel.groupby("era").artist.nunique().rename("artists").to_string())
print("smallest class (genre template):", small)
