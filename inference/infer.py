"""
Multi-GPU frame scoring + frame selection on long-video benchmarks.

Supported benchmarks: longvideobench, mlvu, videomme, lvbench, egoschema

Pipeline:
  1. Each GPU worker samples frames at ``--sample_fps`` (default 1), encodes them
     with the frozen encoder (CLIP / SigLIP / SigLIP2, read from the checkpoint;
     cached to ``--embed_dir``), and scores them with the frame
     selector  ->  {output_dir}/{benchmark}_all_scores.json
  2. Evidential keyframe sampling (utils/sampling.py) for every frame budget in
     ``--num_frames`` and every regime in ``--sampling``
         ->  {output_dir}/{benchmark}_{m}_{sampling}.json
     Each item keeps the original annotation fields and adds
     ``selected_frames`` (frame indices in the original video) and ``selected_scores``.

     Sampling regimes (B bins, top-r frames per bin, m = B * r):
       coverage       B = m, r = 1   one frame per temporal bin (paper: Video-MME)
       concentration  B = 1, r = m   global top-m                (paper: LVBench)
       --frames_per_bin R            any intermediate r, saved as ``r{R}``

Usage:
    python inference/infer.py \
        --ckpt_path checkpoints/frame_selector_clip.pth \
        --benchmark longvideobench \
        --anno_path data/eval/longvideobench/lvb_val.json \
        --video_path data/eval/longvideobench/videos \
        --num_frames 8 16 32 64 \
        --sampling coverage concentration \
        --output_dir outputs/longvideobench
"""

import os

os.environ.setdefault("DECORD_EOF_RETRY_MAX", "40960")

import argparse
import glob
import json
import multiprocessing
import sys
from pathlib import Path

import pyarrow as pa
import torch
import torch.nn.functional as F
import tqdm
from torch.multiprocessing import spawn as mp_spawn
from transformers import AutoModel, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model import AttentionFrameSelector
from utils import EMBED_MODEL_CONFIGS, SAMPLING_REGIMES, evidential_sampling, text_processor_kwargs, uniform_sample


# -----------------------------------------------------------------
# Benchmark loaders: return (all_data, video_groups, video_path_fn)
#   video_groups: {video_key: [sample indices]}
# -----------------------------------------------------------------

def load_longvideobench(args):
    with open(args.anno_path, "r") as f:
        all_data = json.load(f)
    video_groups = {}
    for idx, sample in enumerate(all_data):
        video_groups.setdefault(sample["video_path"], []).append(idx)

    def video_path_fn(video_key):
        return os.path.join(args.video_path, video_key)
    return all_data, video_groups, video_path_fn


def load_mlvu(args):
    json_dir = Path(args.anno_path) / "json"
    video_dir = Path(args.video_path)
    all_data = []
    for json_file in sorted(glob.glob(str(json_dir / "*.json"))):
        with open(json_file, "r") as f:
            task_data = json.load(f)
        task_name = Path(json_file).stem
        for item in task_data:
            item["task"] = task_name
            item["_video_subdir"] = task_name
            all_data.append(item)
    video_groups = {}
    for idx, sample in enumerate(all_data):
        video_groups.setdefault(sample["video"], []).append(idx)

    def video_path_fn(video_key):
        for subdir in video_dir.iterdir():
            if subdir.is_dir():
                candidate = subdir / video_key
                if candidate.exists():
                    return str(candidate)
        return str(video_dir / video_key)
    return all_data, video_groups, video_path_fn


def load_videomme(args):
    import pandas as pd
    df = pd.read_parquet(Path(args.anno_path) / "test-00000-of-00001.parquet")
    all_data = df.to_dict("records")
    for item in all_data:
        if hasattr(item.get("options", None), "tolist"):
            item["options"] = item["options"].tolist()
    video_groups = {}
    for idx, sample in enumerate(all_data):
        video_id = sample.get("videoID", sample.get("video_id", ""))
        video_groups.setdefault(video_id, []).append(idx)
    video_dir = Path(args.video_path)

    def video_path_fn(video_key):
        return str(video_dir / f"{video_key}.mp4")
    return all_data, video_groups, video_path_fn


def load_egoschema(args):
    with open(args.anno_path, "r") as f:
        all_data = json.load(f)
    video_groups = {}
    for idx, sample in enumerate(all_data):
        video_groups.setdefault(sample["q_uid"], []).append(idx)
    video_dir = Path(args.video_path)

    def video_path_fn(video_key):
        return str(video_dir / f"{video_key}.mp4")
    return all_data, video_groups, video_path_fn


def load_lvbench(args):
    """``anno_path`` is the HF ``lmms-lab/LVBench`` arrow file (lv_bench-train.arrow)."""
    table = pa.ipc.open_stream(args.anno_path).read_all()
    all_data = table.to_pandas().to_dict("records")
    for item in all_data:
        if hasattr(item.get("question_type", None), "tolist"):
            item["question_type"] = item["question_type"].tolist()
    video_groups = {}
    for idx, sample in enumerate(all_data):
        video_groups.setdefault(sample["video_path"], []).append(idx)
    video_dir = Path(args.video_path)

    def video_path_fn(video_key):
        return str(video_dir / video_key)
    return all_data, video_groups, video_path_fn


BENCHMARK_LOADERS = {
    "longvideobench": load_longvideobench,
    "mlvu": load_mlvu,
    "videomme": load_videomme,
    "egoschema": load_egoschema,
    "lvbench": load_lvbench,
}

# Default locations (relative to the repo root); override with --anno_path / --video_path.
BENCHMARK_DEFAULTS = {
    "longvideobench": {"anno_path": "data/eval/longvideobench/lvb_val.json",
                       "video_path": "data/eval/longvideobench/videos"},
    "mlvu": {"anno_path": "data/eval/MLVU",
             "video_path": "data/eval/MLVU/video"},
    "videomme": {"anno_path": "data/eval/Video-MME",
                 "video_path": "data/eval/Video-MME/data"},
    "egoschema": {"anno_path": "data/eval/egoschema/questions.json",
                  "video_path": "data/eval/egoschema/videos"},
    "lvbench": {"anno_path": "data/eval/lvbench/lv_bench-train.arrow",
                "video_path": "data/eval/lvbench/videos"},
}


# -----------------------------------------------------------------
# Model loading
# -----------------------------------------------------------------

def load_model(ckpt_path: str, device: torch.device, embed_model: str = None):
    """Load the frozen encoder and the frame selector from a checkpoint.

    The encoder type is ``embed_model`` if given, else ``cfg["embed_model"]`` from the
    checkpoint, else CLIP.
    """
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get("cfg", {})
    model_cfg = cfg.get("model", {})
    embed_model = embed_model or cfg.get("embed_model", "clip")

    fs_model = AttentionFrameSelector(**model_cfg)
    fs_model.load_state_dict(ckpt["model_state_dict"])
    fs_model = fs_model.to(device).eval()
    print(f"Fusion λ = {fs_model.fusion_lambda.item():.4f} "
          f"({'learnable' if model_cfg.get('learnable_lambda', True) else 'fixed'})")

    model_name = EMBED_MODEL_CONFIGS[embed_model]["model_name"]
    print(f"Loading encoder: {model_name} ({embed_model})")
    enc_model = AutoModel.from_pretrained(model_name).to(device).eval()
    enc_processor = AutoProcessor.from_pretrained(model_name)
    for p in enc_model.parameters():
        p.requires_grad = False
    return enc_model, enc_processor, fs_model, model_cfg, embed_model


# -----------------------------------------------------------------
# Per-GPU worker
# -----------------------------------------------------------------

def _embed_path_for_video(embed_dir, video_key):
    safe_name = os.path.splitext(video_key.replace("/", "_").replace("\\", "_"))[0]
    return os.path.join(embed_dir, f"{safe_name}.pt")


@torch.no_grad()
def encode_frames(pil_frames, enc_model, enc_processor, device, batch_size=256):
    feats = []
    for i in range(0, len(pil_frames), batch_size):
        inputs = enc_processor(images=pil_frames[i:i + batch_size], return_tensors="pt", padding=True)
        pixel_inputs = {k: v.to(device) for k, v in inputs.items() if k.startswith("pixel")}
        feats.append(enc_model.get_image_features(**pixel_inputs))
    return torch.cat(feats, dim=0)  # [T, D]


def worker_fn(rank, world_size, args, all_data, video_groups, save_path):
    os.environ["DECORD_EOF_RETRY_MAX"] = "40960"
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(rank)

    all_video_keys = list(video_groups.keys())
    my_video_keys = all_video_keys[rank::world_size]
    print(f"[GPU {rank}/{world_size}] Processing {len(my_video_keys)} / {len(all_video_keys)} videos")

    shard_path = f"{save_path}.rank{rank}.json"
    shard_results = {}
    if os.path.exists(shard_path):
        with open(shard_path) as f:
            shard_results = json.load(f)
        print(f"[GPU {rank}] Resuming ({len(shard_results)} samples done)")

    embed_dir = args.embed_dir
    if embed_dir:
        os.makedirs(embed_dir, exist_ok=True)

    enc_model, enc_processor, fs_model, model_cfg, embed_model = load_model(
        args.ckpt_path, device, args.embed_model)
    print("Model configuration:", model_cfg)
    _, _, video_path_fn = BENCHMARK_LOADERS[args.benchmark](args)

    def mark_failed(indices):
        for idx in indices:
            shard_results[str(idx)] = {"frame_indices": [], "scores": []}

    pbar = tqdm.tqdm(my_video_keys, desc=f"GPU {rank}", position=rank, leave=True)
    processed_since_save = 0
    for video_key in pbar:
        pending = [idx for idx in video_groups[video_key] if str(idx) not in shard_results]
        if not pending:
            continue

        # ---- frame features (cached) ----
        embed_path = _embed_path_for_video(embed_dir, video_key) if embed_dir else None
        image_features = None
        if embed_path and os.path.exists(embed_path):
            try:
                cached = torch.load(embed_path, map_location=device, weights_only=False)
                image_features = cached["embeddings"].to(device)
                frame_indices = cached["frame_indices"]
            except Exception as e:
                pbar.write(f"[GPU {rank}] Failed to load cached embedding {embed_path}: {e}")

        if image_features is None:
            full_video_path = video_path_fn(video_key)
            if not os.path.exists(full_video_path):
                pbar.write(f"[GPU {rank}] Video not found: {full_video_path}")
                mark_failed(pending)
                processed_since_save += len(pending)
                continue

            pil_frames, frame_indices = uniform_sample(full_video_path, sample_fps=args.sample_fps)
            if len(pil_frames) == 0:
                pbar.write(f"[GPU {rank}] No frames extracted: {full_video_path}")
                mark_failed(pending)
                processed_since_save += len(pending)
                continue

            image_features = encode_frames(pil_frames, enc_model, enc_processor, device)
            if embed_path:
                torch.save({"embeddings": image_features.cpu(), "frame_indices": frame_indices,
                            "num_frames": len(pil_frames), "fps": args.sample_fps}, embed_path)

        T = image_features.shape[0]

        # ---- score every question of this video ----
        with torch.no_grad():
            for idx in pending:
                question = all_data[idx].get("question", "")
                text_inputs = enc_processor(text=[question], return_tensors="pt",
                                            **text_processor_kwargs(embed_model))
                text_inputs = {k: v.to(device) for k, v in text_inputs.items() if not k.startswith("pixel")}
                # NOTE: the raw (un-normalised) text feature is fed to the selector here,
                # matching the setting used to produce the released results.
                text_features = enc_model.get_text_features(**text_inputs)
                if embed_model == "siglip2":
                    # some transformers versions return a model output instead of a tensor
                    text_features = getattr(text_features, "pooler_output", text_features)
                text_features = text_features.float()

                text_normed = text_features / text_features.norm(dim=-1, keepdim=True)
                image_normed = image_features / image_features.norm(dim=-1, keepdim=True)
                clip_scores = F.cosine_similarity(image_normed, text_normed.expand(T, -1), dim=-1)  # [T]

                pred_scores = fs_model(image_features, text_features, clip_scores=clip_scores)  # [T]
                shard_results[str(idx)] = {
                    "frame_indices": [int(x) for x in frame_indices],
                    "scores": pred_scores.cpu().tolist(),
                }
                processed_since_save += 1

        pbar.set_postfix(done=len(shard_results))
        if processed_since_save >= 50:
            with open(shard_path, "w") as f:
                json.dump(shard_results, f)
            processed_since_save = 0

    with open(shard_path, "w") as f:
        json.dump(shard_results, f)
    print(f"\n[GPU {rank}] Done. Shard saved to {shard_path}")


# -----------------------------------------------------------------
# Merge shards / apply selection
# -----------------------------------------------------------------

def merge_shards(save_path, world_size, all_data):
    print("\nMerging shards ...")
    output_data = [item.copy() for item in all_data]
    total = 0
    for rank in range(world_size):
        with open(f"{save_path}.rank{rank}.json") as f:
            shard = json.load(f)
        for idx_str, result in shard.items():
            output_data[int(idx_str)]["frame_indices"] = result["frame_indices"]
            output_data[int(idx_str)]["scores"] = result["scores"]
            total += 1
    with open(save_path, "w") as f:
        json.dump(output_data, f, indent=2)
    print(f"Merged {total} samples -> {save_path}")
    for rank in range(world_size):
        shard_file = f"{save_path}.rank{rank}.json"
        if os.path.exists(shard_file):
            os.remove(shard_file)


def apply_sampling(all_scores_path, out_dir, benchmark, budgets, regimes):
    """regimes: {name: frames_per_bin}; writes {benchmark}_{m}_{name}.json per budget m."""
    with open(all_scores_path, "r") as f:
        all_data = json.load(f)

    for num_frames in budgets:
        for name, frames_per_bin in regimes.items():
            output_data = []
            for item in all_data:
                frame_indices = item.get("frame_indices", [])
                scores = item.get("scores", [])
                out_item = item.copy()
                if len(frame_indices) == 0 or len(scores) == 0:
                    selected_indices, selected_scores = [], []
                else:
                    selected_indices, selected_scores = evidential_sampling(
                        scores, frame_indices, num_frames, frames_per_bin)
                    out_item.pop("frame_indices", None)
                    out_item.pop("scores", None)
                out_item.update(selected_frames=selected_indices, selected_scores=selected_scores,
                                sampling=name, num_frames=num_frames)
                output_data.append(out_item)

            out_path = os.path.join(out_dir, f"{benchmark}_{num_frames}_{name}.json")
            with open(out_path, "w") as f:
                json.dump(output_data, f, indent=2)
            print(f"  -> {out_path}  ({len(output_data)} samples, num_frames={num_frames}, sampling={name})")


# -----------------------------------------------------------------
# Main
# -----------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser("Frame selector inference")
    p.add_argument("--ckpt_path", type=str, required=True, help="Frame selector checkpoint (.pth)")
    p.add_argument("--benchmark", type=str, required=True, choices=list(BENCHMARK_LOADERS))
    p.add_argument("--anno_path", type=str, default=None, help="Annotation file/dir (see BENCHMARK_DEFAULTS)")
    p.add_argument("--video_path", type=str, default=None, help="Video directory")
    p.add_argument("--num_frames", type=int, nargs="+", default=[8, 16, 32, 64],
                   help="Frame budgets m (multiple allowed)")
    p.add_argument("--sampling", type=str, nargs="+", default=["coverage", "concentration"],
                   choices=list(SAMPLING_REGIMES),
                   help="coverage: one frame per bin (B=m, r=1); concentration: global top-m (B=1, r=m)")
    p.add_argument("--frames_per_bin", type=int, nargs="*", default=[],
                   help="Extra intermediate regimes: r frames per bin, B = m / r (saved as r{R})")
    p.add_argument("--sample_fps", type=int, default=1, help="Candidate frame sampling rate")
    p.add_argument("--num_gpus", type=int, default=-1, help="-1 = all visible GPUs")
    p.add_argument("--output_dir", type=str, default=None,
                   help="Where to write results (default: directory of the checkpoint)")
    p.add_argument("--embed_dir", type=str, default=None,
                   help="Directory to cache / load per-video frame features (one dir per encoder)")
    p.add_argument("--embed_model", type=str, default=None, choices=list(EMBED_MODEL_CONFIGS),
                   help="Frozen encoder (default: read from the checkpoint)")
    return p.parse_args()


def main():
    args = parse_args()
    defaults = BENCHMARK_DEFAULTS[args.benchmark]
    args.anno_path = args.anno_path or defaults["anno_path"]
    args.video_path = args.video_path or defaults["video_path"]

    num_gpus = args.num_gpus if args.num_gpus > 0 else torch.cuda.device_count()
    if num_gpus == 0:
        raise RuntimeError("No CUDA GPUs found.")

    out_dir = args.output_dir or str(Path(args.ckpt_path).parent)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 70)
    print(f"Frame selector -- {args.benchmark} inference")
    print(f"Checkpoint     : {args.ckpt_path}")
    regimes = {name: SAMPLING_REGIMES[name] for name in args.sampling}
    regimes.update({f"r{r}": r for r in args.frames_per_bin})
    print(f"Frame budgets  : {args.num_frames}")
    print(f"Sampling       : {list(regimes)}")
    print(f"GPUs           : {num_gpus}")
    print("=" * 70)

    all_data, video_groups, _ = BENCHMARK_LOADERS[args.benchmark](args)
    print(f"Loaded {len(all_data)} samples, {len(video_groups)} unique videos")

    all_scores_path = os.path.join(out_dir, f"{args.benchmark}_all_scores.json")
    if os.path.exists(all_scores_path):
        print(f"Scores already exist: {all_scores_path} (delete it to re-run scoring)")
    else:
        if num_gpus == 1:
            worker_fn(0, 1, args, all_data, video_groups, all_scores_path)
        else:
            mp_spawn(worker_fn, args=(num_gpus, args, all_data, video_groups, all_scores_path),
                     nprocs=num_gpus, join=True)
        merge_shards(all_scores_path, num_gpus, all_data)

    print("\nApplying evidential keyframe sampling ...")
    apply_sampling(all_scores_path, out_dir, args.benchmark, args.num_frames, regimes)
    print("\nInference complete!")


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    main()
