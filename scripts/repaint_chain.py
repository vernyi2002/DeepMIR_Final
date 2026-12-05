"""Fill the silent regions of a canvas with ACE-Step repaint, one region after another.

Each candidate is a chain: pass 1 repaints the first region on the canvas, pass 2 repaints the
next region on pass 1's output, and so on. B's chorus is never inside a repaint region.
Settings match the Gradio runs (SFT model, 50 steps, CFG 7, shift 3, conservative, explicit mask).

Run with the ACE-Step venv (from the project root):
    ~/ACE-Step-1.5/.venv/bin/python scripts/repaint_chain.py \
        --canvas work/canvas/canvas_route13.wav --spec specs/A_spec_route13.json \
        --lyrics specs/A_lyrics_route13.txt --out outputs/route13 --n 4
Repaint passes default to: everything before the first chorus, then everything after the last one.
"""
import argparse, json, os, shutil, sys, time
from pathlib import Path

ACE = Path.home() / "ACE-Step-1.5"
sys.path.insert(0, str(ACE))
for v in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"]:
    os.environ.pop(v, None)

p = argparse.ArgumentParser()
p.add_argument("--canvas", required=True)
p.add_argument("--spec", required=True)
p.add_argument("--lyrics", required=True)
p.add_argument("--out", required=True)
p.add_argument("--n", type=int, default=4, help="candidates (chains)")
p.add_argument("--seed0", type=int, default=1000)
p.add_argument("--config", default="acestep-v15-sft")
p.add_argument("--steps", type=int, default=50)
p.add_argument("--offload", action="store_true", help="offload idle model parts to CPU (low VRAM)")
p.add_argument("--lyrics_scope", choices=["region", "full"], default="region",
               help="region: each pass gets only the lyrics of the sections it repaints; "
                    "full: every pass gets the whole sheet (the model then also sings B's chorus "
                    "lyrics inside A's sections)")
args = p.parse_args()

canvas = Path(args.canvas).resolve()
regions = json.load(open(str(canvas).replace(".wav", "_regions.json")))
spec = json.load(open(args.spec))
lyrics = open(args.lyrics).read()
chorus_at = regions["chorus_at"]
passes = [(0.0, chorus_at[0][0])]
if chorus_at[-1][1] < regions["total_sec"] - 0.01:
    passes.append((chorus_at[-1][1], -1))

def pass_lyrics(k):
    # Split the sheet at the [chorus] blocks (B's chorus); pass k gets the text between choruses
    if args.lyrics_scope == "full":
        return lyrics
    blocks, in_chorus = [[]], False
    for line in lyrics.splitlines():
        if line.strip().lower().startswith("["):
            is_ch = line.strip().lower().startswith("[chorus")
            if is_ch and not in_chorus:
                blocks.append([])
            in_chorus = is_ch
        if not in_chorus:
            blocks[-1].append(line)
    blocks = ["\n".join(b).strip() for b in blocks]
    if k == len(passes) - 1 and len(passes) > 1:
        return blocks[-1]
    return blocks[k]

from acestep.handler import AceStepHandler
from acestep.inference import GenerationParams, GenerationConfig, generate_music

dit = AceStepHandler()
msg, ok = dit.initialize_service(project_root=str(ACE), config_path=args.config,
                                 device="auto", offload_to_cpu=args.offload)
if not ok:
    sys.exit(f"DiT init failed: {msg}")

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
log = []
for c in range(args.n):
    src = str(canvas)
    for k, (s, e) in enumerate(passes):
        seed = args.seed0 + 100 * c + k
        params = GenerationParams(
            task_type="repaint", instruction="Repaint the mask area based on the given conditions:",
            src_audio=src, caption=spec["tags"], lyrics=pass_lyrics(k), vocal_language="en",
            bpm=int(round(spec["tempo_bpm"])), keyscale=spec["key"], duration=-1,
            inference_steps=args.steps, guidance_scale=7.0, shift=3.0, seed=seed,
            repainting_start=s, repainting_end=e, chunk_mask_mode="explicit",
            repaint_mode="conservative", repaint_strength=0.0, thinking=False,
            use_cot_metas=False, use_cot_caption=False, use_cot_language=False)
        cfg = GenerationConfig(batch_size=1, use_random_seed=False, seeds=[seed], audio_format="wav")
        t0 = time.time()
        res = generate_music(dit, None, params=params, config=cfg, save_dir=str(out / "_raw"))
        if not res.success:
            sys.exit(f"cand{c+1} pass{k+1} failed: {res.error or res.status_message}")
        src = res.audios[0]["path"]
        print(f"cand{c+1} pass{k+1} [{s}, {e}] seed {seed}: {time.time()-t0:.0f}s -> {src}")
        log.append({"cand": c + 1, "pass": k + 1, "region": [s, e], "seed": seed, "path": src})
    shutil.copy(src, out / f"cand{c+1}.wav")

json.dump({"canvas": str(canvas), "spec": args.spec, "passes": passes, "config": args.config,
           "steps": args.steps, "lyrics_scope": args.lyrics_scope, "runs": log}, open(out / "run.json", "w"), indent=2)
print("Done:", sorted(x.name for x in out.glob("cand*.wav")))
