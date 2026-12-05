# Cross-era sampling (DeepMIR final project)

We keep an old chorus **B** and let ACE-Step 1.5 generate modern sections **A** around it. Plan and module split: [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md).

This repo holds code, text specs and small result tables. **Audio, datasets, generations and model weights are not in git.** The model weights are on the [team's shared drive](https://drive.google.com/drive/folders/1ks10v7iXZEDXX3nNwf0_IRWelu0AkFTD). Music4All audio and its per-track lists must never be uploaded (research-use only).

## Module 3: what leaks from B into A

There are two parts.

1. **RRI (Relative Reference Influence).** For each attribute x, RRI measures how much closer A moved to B than a no-reference generation A0 (method M0):

   RRI_x = [d_x(A0,B) − d_x(A,B)] / d_x(A0,B)

   The attributes are:
   - composition: key, chroma, chord progression
   - tempo
   - melody
   - production: LTAS, roll-off, stereo width, LUFS, crest
   - era

2. **Era classifier.** MERT-v1-95M with its top 8 layers fine-tuned on Music4All. It sorts audio into 5 decades, from the 60s/70s to the 2010s.

   | Model (test set of unseen artists) | Exact decade | Within ±1 decade |
   |---|---|---|
   | Fine-tuned MERT, 3 training seeds | **56.2 ± 0.4 %** | **82.5 %** |
   | Linear probe on frozen MERT | 52.1 % | 79.7 % |
   | Production features only | 42.1 % | – |
   | CLAP zero-shot (on FMA) | ~35 % | – |
   | Chance | 20 % | – |

   On FMA, a different dataset the model never saw, it scores 43.7 % over 3 classes.

### Predict the era of any audio file (runs on your own machine)

1. Download `share_m3.tar.gz` from the [shared drive](https://drive.google.com/drive/folders/1ks10v7iXZEDXX3nNwf0_IRWelu0AkFTD) and unpack it with `tar xzf share_m3.tar.gz` (this also works on Windows 10+). It contains `m3_era_model/` (`model.pt` and `result.json`), a copy of the script, the results, and a `HOWTO.txt`.
2. Install the packages and run the script:

```bash
pip install torch "transformers==4.57.*" librosa soundfile pandas
python scripts/m3_predict_year.py --model m3_era_model my_song.wav some_folder/ --out years.csv
```

The output has one row per file: five decade probabilities and `exp_year`. `exp_year` is a soft "sounds like year X" estimate, not a release date.

The script runs on a CPU too, at about 1.3 s per 30 s of audio, plus a one-time model download. You can also call it from Python:

```python
from m3_predict_year import EraPredictor
P = EraPredictor("m3_era_model")
P.predict("aged_chorus.wav")      # {'60s70s': ..., ..., 'exp_year': 1983.4}
```

For example, Module 2 can check its aging: an aged chorus should get a lower `exp_year` than the original.

### Main results (D3: 24 songs, M0/M1/M8 × 5 seeds, plus T and S tests × 3 seeds)

| | M1 (repaint chain) | M8 (cover with guide) |
|---|---|---|
| A sounds older than A0 by | 5.3 ± 1.0 yr (p < 0.001) | 19.2 ± 2.2 yr |
| Share of the A0→B era gap absorbed (slope) | 22 % | 81 % |
| Composition RRI (0 = no influence) | 0.20 (p = 0.005) | 0.16 (p = 0.01); its verses have no vocals |

What the two tests showed:
- **Swap test (S):** we swap in a chorus from a different era. A follows the era of the B it hears (ρ = 0.66, p = 0.0004), so the leakage comes from the audio, not from the text prompt.
- **Transpose test (T):** we shift B by ±2 semitones. A's chroma follows the B it actually hears (p < 1e-4).

**Robustness check (`M3_CLEAN=1`):** we drop the 4 songs whose B is not a sung chorus. For 2 of them allin1 found no chorus; the other 2 choruses are barely sung. The S test also skips 1 song whose swapped B had to be stretched 1.48×. Every conclusion holds on the remaining 20 songs:
- M1 era shift: −5.4 yr
- composition RRI: 0.25 (p < 0.001)
- S-test era ρ: 0.76 (p = 0.0001)

Numbers: `work/m3_d3/report_numbers_ft.json` (`_clean` for the robustness run). Figures: `work/m3_d3/tests_ft.png` and `work/m3_d3/rri_main_ft.png`.

### How much of B should the model hear? (`scripts/d3_hear.py`, `scripts/m3_hear.py`)

These are M1 repaint chains that hear only the 0, 1, 2 or 4 bars of B next to the section being generated, with the rest of B muted. They use the same 24 songs and 5 seeds as M1, and the full B is pasted back afterwards. Clean set: 20 songs; vs A0:

| Bars of B heard | 0 | 1 | 2 | 4 | all (M1) |
|---|---|---|---|---|---|
| Composition RRI (harmony kept) | 0.01 | 0.15 | **0.24** | 0.25 | 0.25 |
| Production RRI (sound copied) | −0.09 | **0.07** | 0.10 | 0.09 | 0.08 |
| Era shift (years) | −0.5 | −3.1 | **−4.4** | −4.2 | −5.4 |

- With 0 bars the repaint behaves like text-only generation, which supports M0 as the baseline.
- **A single bar already brings in most of the production and era leakage.**
- Harmony saturates at 2 bars.
- Beyond that, more B only adds about 1 more year of era leakage (4 bars → all: p = 0.02).

Conclusion: cutting the context cannot keep the harmony without also copying the old sound. That is the gap Module 2's training is meant to close.

Figure: `work/m3_d3/hear_ft_clean.png`.

### Using Module 3 as a fix: best-of-N reranking (`scripts/m3_rerank.py`)

This step needs no training. For each song, we take all 20 repaint candidates we already generated (M1, H1, H2 and H4, each × 5 seeds) and keep one. Each candidate gets a score:

score = (key + chroma RRI) − max(0, years older than A0) / 10

The era part uses the fine-tuned era model. The pick is then checked on measurements the score never sees:
- chord-progression RRI
- the five hand-made production features (no MERT)
- a second fine-tuned era model (`ft2`, trained with augmentation)
- the frozen-MERT linear probe

Gain of the pick over a random candidate (clean set, 20 songs, mean ± s.e.m.; p from Wilcoxon over songs):

| | Random candidate | Reranked pick | p |
|---|---|---|---|
| Harmony RRI, key + chroma (used to pick) | 0.26 | 0.76 | <1e-4 |
| Era shift, ft model (used to pick) | −4.3 yr | −0.2 yr | <1e-4 |
| **Chord-progression RRI (held out)** | 0.15 | **0.38** | 0.001 |
| **Production RRI (held out)** | 0.085 | **0.070** | 0.76 (not raised) |
| **Era shift, ft2 model (held out)** | −3.9 yr | **−0.6 yr** | <1e-4 |
| Era shift, linear probe (held out) | −2.4 yr | −1.1 yr | 0.07 |

With 20 candidates per song, the pick keeps more of B's harmony than a random candidate, and its era stays within a year of A0. Production copying does not go up. Picking on harmony alone keeps the 5-year era leak and raises production RRI to 0.15. Picking on era alone lowers production RRI to −0.04, but its harmony RRI (0.27) is no better than a random pick's. The candidates picked come from all four context settings (M1 40 %, H4 30 %, H2 15 %, H1 15 %).

Caveat: all checks except the listening test use models or features computed from the same audio. A small A/B listening test (pick vs random) is the real held-out check.

Outputs: `work/m3_d3/rerank{,_clean}.{json,png}` and `rerank_curve*.csv` (best-of-N for N = 1–20). `rerank_cands*.csv` has per-candidate scores. The probe's `era_probs.csv` now also covers H1–H4; the old rows are unchanged.

### Era over time (`scripts/m3_era_time.py`)

We slide a 10 s window (hop 2 s) over every whole output and predict a year for each window. Each window lies fully inside A or fully inside B. The mean over A of these short windows agrees with the 30 s A-year (r = 0.90).

On cross-era songs, A0 is flat right up to B. M1 is already about 2 years older at the start of the song and gets older near B: −3.9 yr in the last 4 bars before B vs −2.1 yr in the first 4 bars (p = 0.015, clean 20 songs). The reranked pick stays close to A0 throughout. M8 is about 11 years older everywhere.

Figure: `work/m3_d3/era_time_clean.png`. Left: mean curve over the cross-era songs. Right: one example, the song whose B sounds oldest.

### Files

| Path | What |
|---|---|
| `scripts/m3_predict_year.py` | Standalone era prediction (above) |
| `scripts/m3_era_select.py`, `m3_m4a_select.py` | Build the FMA and Music4All era sets (artist-level split) |
| `scripts/m3_era_stats.py` | Per-decade production statistics → `work/era/era_stats_*.csv/png` (input to Module 2's aging) |
| `scripts/m3_mert.py`, `m3_era.py` | MERT features; linear probe, MLP and production baselines |
| `scripts/m3_era_ft.py` | Fine-tuned era model (LP-FT); runs in `work/era/ft/*/result.json` |
| `scripts/m3_rri.py`, `m3_tests.py` | RRI, and the main/T/S/era-gap analyses (`M3_SET=d3`, `M3_ERA=ft`) |
| `scripts/d3_hear.py`, `m3_hear.py` | "How much of B" generations (H0–H4) and their curves |
| `scripts/d3_pick.py`, `d3_prep.py`, `d3_gen.py` | Build the D3 test set and its generation jobs |
| `work/d3/songs.json` | The 24 D3 songs: key, tempo, group, T/S settings |
| `work/m3_d3/*_ft.*` | D3 results with the fine-tuned era model (files without `_ft` use the probe) |

### Scoring new generations (e.g. Module 2's LoRA)

Upload the files to the [shared drive](https://drive.google.com/drive/folders/1ks10v7iXZEDXX3nNwf0_IRWelu0AkFTD) as `<song>/<method>/cand<c>.wav`, using the D3 song keys, where candidate c uses seed 2000 + 10·c (cand1 = 2010). The Module 3 owner then reruns `m3_mert.py rri`, `m3_era_ft.py apply`, `m3_rri.py` and `m3_tests.py` on the server. The new method then appears in every table next to M0, M1 and M8.
