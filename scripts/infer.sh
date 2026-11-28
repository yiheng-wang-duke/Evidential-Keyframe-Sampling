#!/usr/bin/env bash
# Score frames and run evidential keyframe sampling on long-video benchmarks.
# The paper uses --sampling coverage for Video-MME and --sampling concentration for LVBench.
# Set the annotation / video locations in inference/infer.py (BENCHMARK_DEFAULTS)
# or pass --anno_path / --video_path explicitly.
set -e
cd "$(dirname "$0")/.."

GPU_COUNT=8
EMBED_MODEL=clip   # must match the encoder the checkpoint was trained with
CKPT=checkpoints/frame_selector_clip.pth
OUT_DIR=outputs/frame_selector_$EMBED_MODEL

for BENCHMARK in videomme lvbench longvideobench mlvu; do
    python inference/infer.py \
        --ckpt_path $CKPT \
        --benchmark $BENCHMARK \
        --num_frames 8 16 32 64 \
        --sampling coverage concentration \
        --num_gpus $GPU_COUNT \
        --output_dir $OUT_DIR \
        --embed_model $EMBED_MODEL \
        --embed_dir results/embeddings/$BENCHMARK/$EMBED_MODEL
done
