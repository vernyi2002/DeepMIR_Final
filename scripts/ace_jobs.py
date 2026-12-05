"""Run a list of ACE-Step 1.5 jobs with one DiT checkpoint (sft / turbo / base).

Jobs come from a JSON list written by scripts/multi_methods.py. Each job writes one wav
and is skipped when its output already exists, so the runner can be restarted.

Job fields
  out        output wav
  task       text2music | repaint_chain | cover | complete
  caption, lyrics, bpm, key, seed
  src        source audio (repaint_chain / cover / complete)
  passes     repaint_chain only: [[start, end, lyrics], ...] applied one after another
  duration   text2music only
  cover_strength, cover_noise   cover only (audio_cover_strength, cover_noise_strength)
  tracks     complete only, e.g. ["drums", "bass", "guitar", "keyboard"]

Run with the ACE-Step venv (from the project root):
    ~/ACE-Step-1.5/.venv/bin/python scripts/ace_jobs.py jobs.json --config acestep-v15-sft
"""
import argparse, json, os, shutil, sys, time
from pathlib import Path

ACE = Path.home() / "ACE-Step-1.5"
sys.path.insert(0, str(ACE))
for v in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"]:
    os.environ.pop(v, None)

p = argparse.ArgumentParser()
p.add_argument("jobs")
p.add_argument("--config", default="acestep-v15-sft")
p.add_argument("--clean_raw", action="store_true", help="delete ACE-Step's own copies (_raw/) after each job")
args = p.parse_args()

jobs = [j for j in json.load(open(args.jobs)) if not Path(j["out"]).exists()]
print(f"{len(jobs)} jobs to run with {args.config}")
if not jobs:
    sys.exit(0)

from acestep.handler import AceStepHandler
from acestep.inference import GenerationParams, GenerationConfig, generate_music

dit = AceStepHandler()
msg, ok = dit.initialize_service(project_root=str(ACE), config_path=args.config, device="auto")
if not ok:
    sys.exit(f"DiT init failed: {msg}")
turbo = "turbo" in args.config
STEPS = 8 if turbo else 50


def run(job, task, src, start=0.0, end=-1, lyrics=None, seed=0, **kw):
    params = GenerationParams(
        task_type=task, src_audio=src, caption=job["caption"],
        lyrics=job["lyrics"] if lyrics is None else lyrics, vocal_language="en",
        bpm=int(round(job["bpm"])), keyscale=job["key"],
        inference_steps=STEPS, guidance_scale=7.0, shift=3.0, seed=seed,
        thinking=False, use_cot_metas=False, use_cot_caption=False, use_cot_language=False, **kw)
    if task == "repaint":
        params.instruction = "Repaint the mask area based on the given conditions:"
        params.repainting_start, params.repainting_end = start, end
        params.chunk_mask_mode, params.repaint_mode, params.repaint_strength = "explicit", "conservative", 0.0
    cfg = GenerationConfig(batch_size=1, use_random_seed=False, seeds=[seed], audio_format="wav")
    res = generate_music(dit, None, params=params, config=cfg, save_dir=str(Path(job["out"]).parent / "_raw"))
    if not res.success:
        raise RuntimeError(res.error or res.status_message)
    return res.audios[0]["path"]


log_path = Path(args.jobs).with_suffix(".log.jsonl")
for i, job in enumerate(jobs, 1):
    Path(job["out"]).parent.mkdir(parents=True, exist_ok=True)
    t0, seed, task = time.time(), job["seed"], job["task"]
    try:
        if task == "text2music":
            path = run(job, "text2music", None, seed=seed, duration=job["duration"])
        elif task == "repaint_chain":
            path = job["src"]
            for k, (s, e, lyr) in enumerate(job["passes"]):
                path = run(job, "repaint", path, s, e, lyrics=lyr, seed=seed + k)
        elif task == "cover":
            path = run(job, "cover", job["src"], seed=seed,
                       instruction="Generate audio semantic tokens based on the given conditions:",
                       audio_cover_strength=job.get("cover_strength", 1.0),
                       cover_noise_strength=job.get("cover_noise", 0.0))
        elif task == "complete":
            tracks = " | ".join(t.upper() for t in job["tracks"])
            path = run(job, "complete", job["src"], seed=seed,
                       instruction=f"Complete the input track with {tracks}:")
        else:
            raise ValueError(task)
    except Exception as ex:
        print(f"[{i}/{len(jobs)}] FAILED {job['out']}: {ex}")
        continue
    shutil.copy(path, job["out"])
    if args.clean_raw:
        shutil.rmtree(Path(job["out"]).parent / "_raw", ignore_errors=True)
    dt = time.time() - t0
    print(f"[{i}/{len(jobs)}] {task} -> {job['out']} ({dt:.0f}s)")
    with open(log_path, "a") as f:
        f.write(json.dumps({**{k: v for k, v in job.items() if k != "lyrics"}, "config": args.config,
                            "sec": round(dt, 1)}) + "\n")
