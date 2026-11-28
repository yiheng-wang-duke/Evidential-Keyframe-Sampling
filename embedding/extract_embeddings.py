"""
Extract 1-FPS frame features (CLIP ViT-L/14, SigLIP-L or SigLIP2-L) for the training videos.

Output: {output_dir}/{video_id}.pt  ->  {"video_id", "embeddings": [T, D], "num_frames", "fps", "resize_shape"}

Videos are read from ``{video_dir}/{video_id}.mp4`` where ``video_id`` comes from the
annotation file. Work is split across all visible GPUs; existing outputs are skipped.

Usage:
    python embedding/extract_embeddings.py \
        --anno_file data/train/llava_mc_2_3.json \
        --video_dir data/train/LLaVA-Video-178K/videos \
        --model clip \
        --output_dir results/embeddings/llava_video_youtube/clip
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import List

import cv2
import torch
import torch.multiprocessing as mp
from transformers import AutoModel, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import EMBED_MODEL_CONFIGS

RESIZE_SHAPE = (512, 512)


def setup_logger(name: str, log_file: str = None) -> logging.Logger:
    fmt = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    ch = logging.StreamHandler(sys.stderr)
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def extract_frames(video_path: str, fps: int = 1, resize_shape=RESIZE_SHAPE, logger=None):
    """Decode a video with OpenCV and keep one RGB frame every ``round(video_fps / fps)`` frames."""
    if not os.path.exists(video_path):
        if logger:
            logger.warning(f"Video not found: {video_path}")
        return None
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        if logger:
            logger.error(f"Cannot open video: {video_path}")
        return None
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 0:
        if logger:
            logger.error(f"Invalid FPS ({video_fps}): {video_path}")
        cap.release()
        return None

    interval = max(1, int(round(video_fps / fps)))
    frames, frame_idx = [], 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % interval == 0:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if resize_shape is not None:
                frame_rgb = cv2.resize(frame_rgb, (resize_shape[1], resize_shape[0]), interpolation=cv2.INTER_LINEAR)
            frames.append(frame_rgb)
        frame_idx += 1
    cap.release()
    return frames or None


@torch.no_grad()
def image_features(model, processor, frames, batch_size, embed_model):
    feats = []
    for i in range(0, len(frames), batch_size):
        batch = frames[i:i + batch_size]
        if embed_model in ("siglip", "siglip2"):
            inputs = processor(images=batch, padding="max_length", truncation=True, max_length=64,
                               return_tensors="pt")
            inputs = {k: v.to(model.device) for k, v in inputs.items() if k.startswith("pixel")}
        else:
            inputs = processor(images=batch, return_tensors="pt").to(model.device)
        feats.append(model.get_image_features(**inputs))
    return torch.cat(feats, dim=0)


def worker(gpu_id: int, video_ids: List[str], video_dir: str, output_dir: str,
           embed_model: str, batch_size: int, fps: int, shared_dict):
    logger = setup_logger(f"GPU_{gpu_id}", os.path.join(output_dir, f"gpu_{gpu_id}.log"))
    torch.cuda.set_device(gpu_id)
    device = f"cuda:{gpu_id}"
    logger.info(f"Starting - {len(video_ids)} videos on GPU {gpu_id}")

    model_name = EMBED_MODEL_CONFIGS[embed_model]["model_name"]
    model = AutoModel.from_pretrained(model_name, device_map=device).eval()
    processor = AutoProcessor.from_pretrained(model_name)

    for idx, video_id in enumerate(video_ids):
        out_path = os.path.join(output_dir, f"{video_id}.pt")
        if os.path.exists(out_path):
            shared_dict[video_id] = "skip"
            continue
        video_path = os.path.join(video_dir, f"{video_id}.mp4").replace(".mp4.mp4", ".mp4")
        try:
            frames = extract_frames(video_path, fps=fps, logger=logger)
            if not frames:
                shared_dict[video_id] = "error"
                continue
            embeddings = image_features(model, processor, frames, batch_size, embed_model)
            torch.save({"video_id": video_id, "embeddings": embeddings.cpu(), "num_frames": len(frames),
                        "fps": fps, "resize_shape": RESIZE_SHAPE}, out_path)
            shared_dict[video_id] = "done"
        except Exception as exc:
            logger.error(f"Error on {video_id}: {exc}", exc_info=True)
            shared_dict[video_id] = "error"
        if (idx + 1) % 20 == 0:
            logger.info(f"Progress: {idx + 1}/{len(video_ids)}")
    logger.info(f"Done - GPU {gpu_id}")


def split_list(lst: list, n: int) -> List[list]:
    k, m = divmod(len(lst), n)
    return [lst[i * k + min(i, m): (i + 1) * k + min(i + 1, m)] for i in range(n)]


def main():
    parser = argparse.ArgumentParser(description="Extract 1-FPS frame features for training videos")
    parser.add_argument("--model", type=str, default="clip", choices=list(EMBED_MODEL_CONFIGS))
    parser.add_argument("--anno_file", type=str, required=True, help="Annotation json with a 'video_id' field")
    parser.add_argument("--video_dir", type=str, required=True, help="Directory containing {video_id}.mp4")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--fps", type=int, default=1)
    args = parser.parse_args()

    logger = setup_logger("MAIN")
    mp.set_start_method("spawn", force=True)
    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.anno_file, "r", encoding="utf-8") as f:
        video_ids = sorted({entry["video_id"] for entry in json.load(f)})
    remaining = [v for v in video_ids if not os.path.exists(os.path.join(args.output_dir, f"{v}.pt"))]
    logger.info(f"Total videos: {len(video_ids)} | already extracted: {len(video_ids) - len(remaining)} "
                f"| remaining: {len(remaining)}")
    if not remaining:
        return

    num_gpus = torch.cuda.device_count()
    if num_gpus == 0:
        raise RuntimeError("No CUDA GPUs detected.")

    shared_dict = mp.Manager().dict()
    processes = []
    for gpu_id, chunk in enumerate(split_list(remaining, num_gpus)):
        p = mp.Process(target=worker, args=(gpu_id, chunk, args.video_dir, args.output_dir,
                                            args.model, args.batch_size, args.fps, shared_dict))
        p.start()
        processes.append(p)
    for p in processes:
        p.join()

    counts = {}
    for v in shared_dict.values():
        counts[v] = counts.get(v, 0) + 1
    logger.info(f"Summary: {counts}")


if __name__ == "__main__":
    main()
