# DeepMIR Final Project — Project Overview

> Sample-conditioned music generation across eras: evaluation, generation, and reference-leakage analysis
> Last updated: 2026-12-03 · Presentation: **2026-12-22** · Team: 4 members
> Full plan (Traditional Chinese, 28 pages): `Cross_Era_Research_Plan.pdf`

---

## 1. Summary

We study **cross-era sampling**. A segment of an old song B (usually the chorus) is kept as its original recording, and a generative model writes new, modern-style sections A around it, so that B sounds like part of the new song. The inspiration is The Weeknd's "Hong Kong" (2026), which samples Faye Wong's 1993 song "季候風".

**Pilot experiments.** ACE-Step 1.5 repaint often fails when A and B come from different eras:
- A and B sound unrelated, or
- A copies B's dated production, or
- A copies B outright.

Existing automatic metrics do not catch these failures, and the seed-to-seed variance can exceed the difference between methods.

**Gaps in the literature**
1. There is no human-aligned automatic metric for seam naturalness in music inpainting and outpainting.
2. Context-conditioned music generators are trained on context and target from the *same recording*. Cross-era or cross-production context has not been studied systematically, as far as our search found.
3. There is no method for measuring *which attributes* a model takes from its conditioning audio.

**Three modules**

| Module | Role | Content | Priority |
|---|---|---|---|
| **1** | Evaluation | Seam-continuity critic. Self-supervised training, calibrated and validated with a listening test, also used as a best-of-N reranker | Core |
| **3** | Analysis | Split B's attributes into composition, rhythm, melody, production and era, and measure how much of each is carried into A (Relative Reference Influence, RRI). Includes an era classifier | Core |
| **2** | Generation | Age segments of modern songs using real old-song statistics, then fine-tune an ACE-Step repaint LoRA to reduce imitation of dated production | Stretch, gated on 12/7 checkpoint |

---

## 2. Task definition

| Task | What is taken from B | Result | In this project |
|---|---|---|---|
| Cover | Whole melody, chords, structure | A new version of B | No |
| **Sampling** | An original **recording** of one segment | A new song containing B's recording | **Main line** |
| Interpolation | A melody segment, re-sung | A new song quoting B's melody | Pilot comparison only (M6, M7) |
| DJ mixing | Two finished songs | Transition only, no new content | Related work |

Technically this is **outpainting**: B is fixed in the middle and the model generates what comes before and after it. A DJ only joins two existing songs. We have to *generate new material*, and B has to work as the chorus of A, so structure, lyrics and harmony must all connect.

---

## 3. Pilot findings

### 3.1 Nine-method bench (2026-11-28, runs 004–013)

**Songs (FMA):** "Stand Up" (1985), "Treat Her Like a Sailor" (1992), "This Old Love" (2008), "something". 3 candidates per method per song.
Outputs are in `outputs/multi/`, metrics in `outputs/multi/eval_*.csv`. Report: https://claude.ai/artifact/8pLEJXAN97V2innyaZNTVi

| Method | Description | Key result |
|---|---|---|
| M0 splice | text2music A with no B context; B hard-spliced in | Worst seams (MERT z 2.95, 6.3 dB step) |
| **M1 repaint** | ACE-Step repaint chain around a fixed B (sft, 50 steps) | **Best baseline:** seam MERT z 0.70, B corr 0.998, verse WER 0.41. Outro is noisy |
| M2 turbo | M1 with the turbo checkpoint (8 steps) | Worse seams (z 1.70) and lyrics (WER 0.78) |
| M3 prodmatch | M1 + B's EQ and loudness matched to A | A–B spectral gap 3.43 → 1.62 dB; seams slightly worse |
| M4 seamfix | M1 + a second repaint over each seam | Smoother edges, but B corr drops to 0.80 |
| M5 vocalcomp | B vocal stem + new backing from `complete` | `complete` re-sings the vocal; 7.4 dB steps |
| M6 coverB | B chorus re-performed by `cover` | Keeps lyrics and harmony, **not the melody** |
| M7 coverall | Whole M1 song re-rendered by `cover` | Most uniform song, but B is no longer the original |
| M8 guide | B's backing loop seeds A, then `cover` | **Copies B the most**; verse unintelligible |
| K sweep | `cover` strength 0.2–1.0 | Mostly changes arrangement, not melody |

**Listening:**
- In M0–M3, A and B sound unrelated.
- M1 and M3 candidate 3 (seed 2030) were the best.
- M6 and M7 lose the identity of B's chorus.
- M8 has no verse vocals.

### 3.2 Score-first route (lyrics from score → ACE-Step)

- The test pair differed in both genre and era, which confounds the method effect with the era gap. It needs a matched-pair rerun.
- **Stress misalignment:** stressed syllables land on weak beats.
- **Mechanical vocals:** the vocal follows quantized MIDI timing.

### 3.3 MIDI-SAG arrangement

- **Strength:** the R&B backing fits the melody and lyrics, and its character survives an ACE `cover`.
- **Early ending:** it always generates a fixed 47.55 s window and treats the window end as the song end, so the last ~2 s of chorus backing fade out. *Planned fix:* generate two extra bars, then crop. Not yet redone.
- **Narrow stereo image** compared with the ACE sections.
- **Trade-off:** without `cover`, it is the furthest in style from the ACE verses. With `cover`, its difference from the original backing shrinks by ~30–60%.

### 3.4 Seams

- **Cause of the rough verse → chorus join:**
  - The repaint region ended on the bar line and cut the verse's last word.
  - ACE used only a 25 ms crossfade.
- **Fix:** move the join into a chorus vocal gap and lengthen the crossfade. This is much smoother now.
- The MIDI-SAG chorus → outro still has a level jump because of the fade-out.

### 3.5 Cross-cutting observations

- **How much of B to use.** Too little → unrelated (M0); too much → copying (M8). The problem is mild when A and B share an era and genre.
- **Loudness.**
  - Old masters are often quieter: the 1985 chorus is 4–6 dB below the generated sections.
  - Some old songs are louder, so matching must go both ways.
  - The chorus should end up slightly louder than the verse.
- **Seed variance** can exceed between-method differences. Use best-of-N and report distributions.
- **Window-end artifacts.** Fixed generation windows treat the window end as the song end. Generate past the needed region, then crop.

---

## 4. Literature: known problems and gaps

Most sources were read as abstracts or excerpts only. Verify the full text before citing, and phrase novelty as "to our knowledge".

| # | Problem in the literature | Evidence | Did we hit it? | Our response |
|---|---|---|---|---|
| 1 | No human-aligned metric for inpainting seam naturalness | TMLR 2025 comparative study (lowest FAD still has audible seams); DITTO; long-gap inpainting papers using MUSHRA, chroma, CLAP | Yes | **Module 1** |
| 2 | Context-conditioned generators assume same-recording context | SingSong, FastSAG, Diff-A-Riff train on stems of one song; SongEditor; no paper found on cross-era context | Yes, core | **Module 2** |
| 3 | Leakage from conditioning input | CoMelSinger (prosody leakage); Bralios et al. and MusicGen study copying of *training* data, not conditioning input | Yes (M8) | **Module 3** |
| 4 | Production-style matching | Diff-MST (needs multitracks); DJtransGAN | Yes (M3) | Baseline / future work |
| 5 | Lyric stress vs melody | REFFLY, XAI-Lyricist | Yes | Side fix (CMUdict) |

- **Compatibility learning prior art:** AutoMashUpper, Neural Loop Combiner, self-supervised mashability (2021), Deep Recombinant Transformer (ISMIR 2024). All of these handle *simultaneous* loops (vertical). We handle a *sequential* seam where one side is generated (horizontal).
- **Era recognition tool:** He et al. 2024. A 2026 cross-cultural study reports ~67–71% six-class decade accuracy, with the 2010s hardest to classify.

---

## 5. Research questions and claims

**Problem statement.** Existing context-conditioned music generation assumes the context and the generated content come from the same recording. When the context is a recording from another era, the model either carries over attributes it should not (dated timbre and production) or ignores the context. In addition, seam naturalness has no reliable automatic metric.

| RQ | Question | Module |
|---|---|---|
| RQ1 | Can a seam-continuity critic trained without human labels agree with human judgments better than existing feature-distance metrics? | 1 |
| RQ2 | Which attributes of B (composition, rhythm, melody, production, era) do current methods carry into A across eras? Is the era gap mainly compositional or production-related? | 3 |
| RQ3 | Does training repaint with synthetic vintage production augmentation reduce imitation of dated production without hurting seam continuity? | 2 |

**Claim scope (to avoid over-claiming)**
- Module 1's self-supervised labels train a **continuity detector**, not a "human naturalness predictor". The link to human perception is shown only by the listening test.
- Module 2 claims only **reduced imitation of production**. It does *not* claim the model learns to extract harmony or melody from another song; Module 3 measures that.
- Aging simulates *synthetic vintage production characteristics*, not real historical recordings.
- The era classifier may rely mostly on recording quality, so "modernness" is always read together with the production features.

**Contributions**
1. Problem definition and a controlled failure analysis.
2. A self-supervised seam critic, calibrated and validated against humans, used for reranking.
3. An analysis framework that separates composition preservation from production leakage.
4. *(If Module 2 succeeds)* An era-gap augmentation fine-tuning method that needs no paired data.

---

## 6. Pipeline

```
Data:      Music4All (30 s, year)   FMA modern full songs (D1)   FMA old songs B (D2, D3)
               └────────────────────────────┼────────────────────────────┘
Preprocess:  unify format · All-In-One sections/beats · Demucs vocals · cached MERT · artist-level split
               ┌────────────────────────────┼────────────────────────────┐
Modules:   M3 Analysis              M2 Generation (stretch)       M1 Evaluation
           era stats ──────────────► aging + repaint LoRA         self-supervised critic
           era classifier, RRI       aged vs non-aged LoRA        MLP baselines, Transformer
               └────────────────────────────┼────────────────────────────┘
Protocol:  D3 (15–20 B × A spec) × methods M0/M1/M3/M8/(LoRA) × 3–5 seeds
               ┌────────────────────────────┼────────────────────────────┐
Eval:      RRI per method          Listening test (calib / test)   Critic scores + reranking
               └────────────────────────────┼────────────────────────────┘
Results:   RQ1 critic vs humans · RQ2 composition-vs-production plot · RQ3 LoRA comparison
```

---

## 7. Shared data

| ID | Content | Source | Size | Use |
|---|---|---|---|---|
| **D1** modern pool | Post-2010 full songs with vocals (Pop, Rock, Hip-Hop, Soul-RnB, …) | FMA full (`scripts/fma_fetch.py full`) | 1,000–1,500 songs (~10–15 GB) | Module 1 positives; Module 2 training |
| **D2** old pool | Pre-2000 songs | Music4All (main), FMA (~1,700) | By year filter | Era statistics; cross-era negatives; era classifier |
| **D3** real test set | Old B chorus + matching A spec | FMA (CC), extend the current 4 songs | 15–20 pairs | Unified protocol, **test only** |
| **D4** listening set | Seams from generated outputs | `outputs/multi/` (108 candidates) + new runs | 40–60 clips | Critic calibration and validation; final comparison |

**FMA tracks per decade** (by `album.date_released`, which may be a reissue date, so spot-check):

| Decade | Tracks |
|---|---|
| 1950–1979 | 67 |
| 1980–1989 | 266 |
| 1990–1999 | 1,405 |
| 2000–2009 | 19,268 |
| 2010–2019 | 49,272 |

FMA has plenty of modern songs but few old ones, so era statistics and the era classifier rely mainly on Music4All. LoRA training uses FMA *full* songs, because 30 s clips lack verse–chorus–outro structure.

**Music4All**
- ~109k songs as 30 s clips, with genre and year metadata (confirm the year field once the metadata is extracted).
- Downloaded with rclone to `~/datasets/music4all/` (~68 GiB zip — larger than the 48 GB first assumed).
- The archive is password-protected: extract with `7z` (`unzip` lacks AES). Extract the metadata CSVs first.
- Research-use only: keep the audio on the server; all public demos use FMA (CC).

**Preprocessing (all data)**
1. Unify the sample rate, channels and **codec**, so no model learns codec shortcuts.
2. All-In-One sections and beats (`scripts/find_chorus.py`).
3. Demucs vocals for vocal activity, vocal gaps and vocal-song filtering.
4. MERT-v1-95M frame features, cached once and shared by all modules.
5. **Artist-level** train / val / test split.

**Caveats**
- **Remasters:** Music4All previews are often remasters, so loudness may not show era differences. If needed, measure loudness on FMA originals instead, and state this as a limitation.
- **Disk:** only ~40 GB will be left on `/` after the 68 GiB Music4All download, so a full extraction does not fit there. `/home2` has 1.7 TB but no write access yet, so ask the admin for a folder. Until then, store features and statistics, not extracted audio.
- **GPU:** RTX 4090, 24 GB.

---

## 8. Module 1 — Seam-continuity critic

**Problem**
- FAD can be low while seams are still audible.
- Feature distances (MFCC and MERT z in `eval_multi.py`) cannot tell a legitimate verse → chorus change from a bad join.
- Loop-compatibility models handle vertical stacking, not sequential seams with generated content.
- Listening tests are reliable but too expensive for reranking many candidates.

**Input / output:** 4 s left + 4 s right of the seam (or 2 beat-aligned bars each), plus low-level seam features → a continuity score in [0, 1].

**Stage 1: self-supervised pretraining data**

| Type | Construction | Label | Teaches |
|---|---|---|---|
| Positive | **Adjacent** segments of the same song (D1, D2) | 1 | True continuity |
| Neg a | Same song, **non-adjacent** | 0 | Structural jumps (hard negatives) |
| Neg b | Different songs, same era | 0 | Composition and timbre discontinuity |
| Neg c | Different songs, different eras (D1 × D2) | 0 | Era gap (core) |
| Neg d | Positives with injected defects: 3–8 dB level jump, 10 ms hard cut, clipped word, fade-out | 0 | The seam defects we actually hit |

- **Scale:** ~2,500 songs × dozens of seams each, so tens of thousands of examples.
- **Shortcut control:** loudness-match both sides for some negatives.
- **What the labels mean:** cross-song negatives are training negatives, not a claim that every cross-song join sounds unnatural. That is why Stage 2 exists.
- **Never** label ACE outputs as negatives, or the model learns "generated = bad". Generated audio is used only for calibration and testing.

**Stage 2: listening-test calibration**
- Rate "B → generated A" seams from D4 with a 1–5 MOS, plus 2AFC pairwise comparisons.
- With only ~40–60 clips, calibrate with a 1–2 parameter map (linear or isotonic); do not retrain the model.
- Split clips into a **calibration set** and a **test set** with no overlap, to avoid circularity.

**Models**

| Model | Input | Role |
|---|---|---|
| MFCC + MLP | Mean MFCC of each side | Classic baseline |
| MERT + MLP | `[L, R, |L−R|, L⊙R]` of pooled features | Pretrained-representation baseline |
| **MERT + Transformer + low-level** | Frame-level MERT (frozen), 2–4 layer cross-attention Transformer, fused with RMS diff, spectral flux, loudness diff, short-time spectral diff | Proposed |

The Transformer must beat MERT + MLP to show that temporal modeling helps, not just MERT. The low-level features cover transient clicks that MERT misses.

**Training**
- **Loss:** BCE, with optional InfoNCE (given the left side, pick the true right side among K candidates).
- **Optional head:** era prediction for each side, reusable as Module 3's era embedding.
- **Compute:** a few hours on the 4090, since MERT features are cached.

**Validation**

| Evaluation | Data | Purpose |
|---|---|---|
| Synthetic AUC, per negative type | D1/D2 test split | Recognition; shortcut check |
| Cross-era AUC | Neg c + positives | Era-gap handling |
| Spearman | Listening test set (MOS) | Agreement with human ratings |
| 2AFC agreement | Listening test set (pairs) | Preference agreement |
| vs existing metrics | Same | MFCC z, MERT z, loudness step, CLAP |
| Reranking | Protocol candidates | Model-picked vs random vs human-picked, judged by listeners |

**Core claim:** the critic agrees with listeners better than existing feature-distance metrics. If it does not, we report that self-supervised continuity differs from perceived naturalness, which is still a complete result.

---

## 9. Module 2 — Era-gap augmentation + repaint LoRA

**Problem.** ACE-Step was trained on self-consistent songs and has never seen "an old recording inside a modern song", which is a distribution shift. In repaint it either follows B's dated sound or ignores B.

**Narrowed question:** does training repaint with synthetic vintage production characteristics reduce the generated region's imitation of dated production? Whether harmony and rhythm are kept is measured by Module 3.

**Why age modern songs instead of using old songs**

| Option | Issue |
|---|---|
| Old songs directly | Their surroundings are also old, so the model learns "old next to old", which it already does |
| Real sampling tracks | No public dataset and no large-scale scraping; only enough for a test set |
| **Age a segment of a modern song** | The original modern surroundings are the ground truth, and the data is unlimited |

**Aging (driven by real statistics)**
1. **Measure per-decade distributions** (from Module 3):

   | Feature | Measures | Tool |
   |---|---|---|
   | LTAS (1/3-octave) | Overall timbre | M3 code |
   | Spectral rolloff | High-frequency extension | `librosa` |
   | Stereo width | side/mid energy ratio | — |
   | Loudness | Overall level | `pyloudnorm` LUFS |
   | Crest factor / dynamic range | Compression | — |
   | Noise floor | Recording noise | Quietest frames |

2. **For each sample:**
   1. Draw a target decade, then target values from that decade's distribution.
   2. Measure the modern segment's own values.
   3. Close the gap: LTAS difference as an EQ curve, low-pass, side reduction, gain and compression changes, noise; optional light tape saturation.
   4. Tools: `pedalboard`, scipy, `pyloudnorm`.
   5. Always sample from the distribution; never use one "vintage preset".
3. **Validate the aging:**
   - Aged clips should be classified as older by the era classifier, and their features should fall inside the old-decade distribution.
   - Ablation: real-distribution aging vs uniform random aging.

**Training sample**

```
original:     [ verse (modern) ][ chorus (modern) ][ outro (modern) ]
src_latents:  [ silence latent ][ chorus (AGED)   ][ silence latent ]
chunk_mask:   [ 1 (generate)   ][ 0 (keep)        ][ 1 (generate)   ]
target:       [ verse (orig.)  ][ chorus (AGED)   ][ outro (orig.)  ]
```

**ACE-Step 1.5 implementation details (verified in code)**

*Inference repaint*
- `acestep/core/generation/handler/conditioning_masks.py`: `chunk_mask` is **1 in the repaint region** and 0 elsewhere (`chunk_mask_mode="explicit"`; `"auto"` sets everything to 2.0).
- `src_latents` = source latents with the **repaint region replaced by the silence latent**.
- The instruction is `"Repaint the mask area based on the given conditions:"` (`acestep/constants.py`).
- Latent position = seconds × sample_rate // 1920.

*Current LoRA training*
- `acestep/training/dataset_builder_modules/preprocess_context.py` (`build_context_latents`): `src_latents` is all silence and `chunk_masks` all ones, i.e. text2music.
- The instruction is `DEFAULT_DIT_INSTRUCTION` (`preprocess_text.py`, `training_v2/preprocess_prompt.py`).
- `acestep/training_v2/fixed_lora_module.py`: the loss is flow-matching MSE over the **whole latent**, not only the generated region.

*Three changes*

| # | Where | Change |
|---|---|---|
| 1 | `src_latents`, `chunk_masks` | Match the inference format: aged-segment VAE latent in the keep region, silence latent in the generate region; mask = 1 for generate, 0 for keep |
| 2 | Instruction | Use the repaint instruction |
| 3 | **Target latent** | Encode "modern before + **aged segment** + modern after". The loss covers the whole latent, so using the original song as the target would train the model to *de-age* the kept region |

*Three gate experiments (before 12/7)*
1. Build samples from 10 songs.
2. Train a few steps and confirm the loss drops (overfit test).
3. Run inference with the LoRA and confirm **only the masked region changes**.

Scale up only if all three pass.

**Other settings**
- **Segments:** 2, 4 or 8 bars, not always the chorus (also hooks or intros); boundaries not always on bar lines.
- **Aging scope:** age the full mix, vocals and backing together.
- **Strength:** vary aging strength from light to strong.
- **Transition zone (optional):** let the model regenerate 1 beat at each edge.
- **Text conditioning:** captions auto-generated (LLM or CLAP) in A_spec format; lyrics from Whisper, generated region only.
- **Hyperparameters:** LoRA rank 16–64, a few thousand steps, a few hours per run.

**Comparisons**

| Group | Description |
|---|---|
| M0 / M1 / M3 / M8 | Existing baselines |
| **Non-aged LoRA** | Same FMA data, steps, architecture, seeds and pipeline, but no aging. **The key control:** it shows the gain comes from aging, not just fine-tuning |
| **Aged LoRA** | Proposed |

- **Ablations:** single aging families (spectrum / stereo / loudness); real-distribution vs random aging; 250 / 500 / 1,000 songs.
- **Metrics:** Module 1 critic, Module 3 RRI, B-region correlation, Whisper WER, A-region era prediction, listening test.

**Limitation.** Aging changes the *sound*, not the *composition* (groove, chord density), so the model only learns production-level era gaps. Real compositional differences can only be tested on the real cross-era test set. This also lets us answer whether the era gap is mainly production or composition.

---

## 10. Module 3 — Reference influence (leakage) measurement

**Problem.** "Too little B → unrelated, too much → copying" does not say *which* attributes leak. Ideally, compositional attributes are preserved and production attributes are not.

| Category | Attribute | Distance (example) | Target |
|---|---|---|---|
| Composition | Chroma / key | Beat-synced chroma cosine; key agreement | High preservation |
| Composition | Chord progression | Beat-level chord agreement | High |
| Rhythm | Tempo, beat pattern | BPM ratio; onset-on-grid overlap | Moderate–high |
| Melody | Contour | Transposition-invariant interval DTW | **Low** (see note) |
| Production | LTAS / frequency response | 1/3-octave dB difference | Low |
| Production | Stereo width | side/mid difference | Low |
| Production | Loudness / dynamics | LUFS and crest factor difference | Low |
| Era | Era embedding | Era-classifier embedding distance | Low |

**Melody target:** in sampling, B's melody already sits unchanged in the B segment, so A sections should **not** copy it. Interpolation would have a different target. The paper must state this explicitly.

**Relative Reference Influence**, per attribute x and test pair, with the no-B generation A₀ (M0) as baseline:

```
RRI_x = [ d_x(A0, B) − d_x(A, B) ] / [ d_x(A0, B) + ε ]
```

- **Interpretation:** ≈ 1 means A matches B on x; > 0 means A moved toward B; ≈ 0 means no influence; < 0 means A was pushed away from B (kept, because it is informative).
- RRI is a relative influence score, not a leakage probability. Do not compare raw values across attributes; check the range and stability per attribute on the test set and normalize if needed. ε handles d(A₀, B) ≈ 0, which is rare.
- Average over seeds per pair first, then report the mean and distribution across pairs.
- Reference length (how much of B the repaint sees) can be an experimental variable here.

**Era classifier (trained in this module)**
- **Data:** MERT features with decade labels from Music4All (main) and FMA. Balance classes, or merge into pre-2000 / 2000–2009 / post-2010.
- **Model:** linear probe or small MLP, or reuse Module 1's auxiliary head. See He et al. 2024.
- **Three uses:** validate the aging (Module 2); judge whether A sounds modern; compute era-embedding RRI.
- **Caveat:** it may mainly detect recording quality, so read it together with the other production features.

**Main figure:** x-axis = composition RRI (preservation), y-axis = production RRI (leakage), one point per method. The ideal region is bottom-right. The positions of M0 and M8 are hypotheses until measured.

---

## 11. Unified experimental protocol

All modules are compared on the **same test cases**.

| Item | Setting |
|---|---|
| Test set | D3: 15–20 old B (FMA, CC) × A spec. **A is a target style spec (era + genre), not a real artist** |
| Pair types | Half same-era, half cross-era |
| Methods | M0, M1, M3, M8, plus non-aged and aged LoRA if Module 2 passes the gate |
| Seeds | 3–5 per method, one fixed seed list shared by all methods |
| Pre-generation fixes | Joins in vocal gaps with longer crossfades; two-way loudness matching of B (chorus ~1–2 dB above the verse); generate-and-crop for fixed-window methods |

**Per candidate:** critic scores (Stage 1 and calibrated), RRI per attribute, era prediction, MFCC z, MERT z, loudness step, B correlation, WER, CLAP.

**Listening test**
- 8–12 s seam clips; MOS 1–5 plus 2AFC; 10–15 listeners.
- Calibration and test sets do not overlap.
- Randomized order, loudness-normalized clips, listeners blind to the method.

**Final tables and figures**
1. Critic AUC per negative type, cross-era AUC, Spearman and 2AFC vs existing metrics.
2. Random vs human-picked vs model-picked candidates.
3. The composition-vs-production main figure.
4. Same-era vs cross-era differences.
5. Seed distributions (mean ± std, best).
6. *(If available)* LoRA comparison and ablations.

---

## 12. Timeline, roles, checkpoints

| Dates | Goal |
|---|---|
| 12/3–12/7 | Data download and preprocessing; era statistics; critic data and MLP baselines; ACE-Step preprocessing change and 10-song overfit test; pipeline fixes; **freeze the pipeline** |
| 12/8–12/14 | Transformer critic; era classifier and RRI; LoRA training (if gated in); extend D3 and run unified generation; design the listening test. **No new results after 12/14** |
| 12/15–12/19 | Listening test, calibration, reranking comparison, main figure, ablations, demo selection |
| 12/20–12/21 | Finalize slides, two rehearsals |
| **12/22** | Presentation |

**Roles (to be confirmed)**

| Member | Owns | Week 1 | Weeks 2–3 |
|---|---|---|---|
| 1 | Module 1 | Positives/negatives, MFCC and MERT + MLP baselines | Transformer, low-level features, calibration, listening analysis |
| 2 | Module 2 | Aging module, ACE-Step preprocessing change, overfit test | LoRA and control training, ablations |
| 3 | Module 3 | Era statistics, attribute distance functions | Era classifier, RRI, main figure |
| 4 | Integration | Downloads, preprocessing, MERT cache, artist split, pipeline fixes | D3, unified generation, listening test, integration; joins result analysis |

**Checkpoints**

| Date | Check | If it fails |
|---|---|---|
| 12/7 | All three LoRA gate experiments pass | Drop Module 2; move member 2 to Modules 1 and 3 |
| 12/7 | Pipeline frozen | Delay unified generation; compress week 3 |
| 12/10 | Critic synthetic AUC is sensible and not shortcut-driven | Revisit the negative design and loudness matching |
| 12/14 | All candidates generated | Reduce D3 size or the seed count |

---

## 13. Risks, fallbacks, limitations

| Risk | Fallback |
|---|---|
| LoRA training does not run | Main line = Modules 1 + 3; the paper keeps contributions 1–3 |
| LoRA does not beat M1 | Use Module 3 to explain why (e.g. the remaining gap is compositional); report it as a negative result |
| Critic correlates poorly with listeners | Report "self-supervised continuity ≠ perceived naturalness" and analyze the disagreements |
| Critic learns loudness or codec shortcuts | Loudness-matched negatives, unified codec, per-type AUC |
| Too few old songs | Use old songs only for statistics and testing; merge era classes; state it as a limitation |
| Disk space | Request `/home2`; store features and statistics only |

**Limitations:**
- Only one generator is used (ACE-Step 1.5); add a small check with another open inpainting model if time allows.
- Aging simulates production, not composition.
- Remasters may weaken loudness differences between eras.
- A is a style spec, not a real artist.
- The listening test is small.

**Future work:**
- Cross-language sampling (Cantonese, Japanese, Korean B).
- Compatibility prediction before generation (mashability).
- Learned production matching (Diff-MST style).
- Mechanical feel and lyric stress in the score-first route (REFFLY style).
- Real cross-era cover pairs (Discogs-VI-YT) as training targets.

---

## 14. Where earlier issues went

| Issue | Home |
|---|---|
| Different genre/era songs join badly | Core: Module 1 measures it, Module 3 diagnoses it, Module 2 tries to fix it |
| Too little B → unrelated, too much → copying | Module 3 (RRI, main figure) |
| Old songs 4–6 dB quieter, some louder | Engineering fix + aging + loudness RRI |
| Seed variance | Module 1 reranker; report distributions |
| Bar-line cut, 25 ms crossfade | Fixed; included as negative type d |
| MIDI-SAG early fade-out | Generate +2 bars and crop; fade-out added to negatives |
| MIDI-SAG narrow stereo | Production attribute in Module 3 |
| MIDI-SAG `cover` consistency vs preservation | Quantified with RRI |
| Lyric stress misalignment | Side fix (CMUdict), only if the score route is kept |
| Mechanical vocals | Future work |
| "Embed B in the latent" | Repaint already does this; Module 2 is the trainable version |
| "How is this different from AI DJ?" | Section 2; DJtransGAN as related work |
| "What differs between eras?" | Module 3 era statistics and classifier, which also drive Module 2's aging |
| "We need a trained model" | Module 1 (critic) and Module 3 (era classifier) always; Module 2 (LoRA) as a stretch |
| Four-direction proposal | Reference length → a Module 3 variable; style balance → Modules 3 + 1 with self-supervised labels instead of ~60 human ratings, keeping the random/human/model selection comparison; compatibility and latent learning → future work |

---

## 15. Repository layout

| Path | Contents |
|---|---|
| `Cross_Era_Research_Plan.pdf` | Full plan with diagrams (Traditional Chinese) |
| `DeepMIR_Final_Project_Notes.md` | Original design notes (Chinese) |
| `guide_song_generation.md` | Step-by-step guide for the first A + B-chorus generation |
| `specs/` | A specs and lyrics per song |
| `scripts/` | `multi_methods.py` (M0–M8), `ace_jobs.py`, `eval_multi*.py`, `eval_cross_era.py`, `eval_knob.py`, `find_chorus.py`, `cut_chorus.py`, `fma_fetch.py` |
| `work/` | Chorus cuts, stems, canvases, FMA candidates |
| `outputs/log.csv` | One row per run with settings and findings |
| `outputs/multi/` | Nine-method bench audio and metrics |
| `outputs/route13*/` | Route 13 pilot outputs |
| `~/datasets/music4all/` | Music4All archive |
| `~/ACE-Step-1.5/acestep/training/`, `training_v2/` | LoRA training code (Module 2 changes go here) |
| `~/ACE-Step-1.5/acestep/core/generation/handler/conditioning_masks.py` | Inference repaint mask definition |
