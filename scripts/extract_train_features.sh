#!/usr/bin/env bash
# Extract 1-FPS frame features for the LLaVA-Video training videos.
# EMBED_MODEL: clip | siglip | siglip2
set -e
cd "$(dirname "$0")/.."

EMBED_MODEL=clip
ANNO=data/train/llava_mc_2_3.json
VIDEO_DIR=data/train/LLaVA-Video-178K/videos          # contains {video_id}.mp4
OUT_DIR=results/embeddings/llava_video_youtube/$EMBED_MODEL

python embedding/extract_embeddings.py \
    --anno_file $ANNO \
    --video_dir $VIDEO_DIR \
    --model $EMBED_MODEL \
    --output_dir $OUT_DIR
