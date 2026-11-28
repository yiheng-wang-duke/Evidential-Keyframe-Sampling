#!/usr/bin/env bash
# Train the frame selector with the released configuration
# (1 layer, causal window 4, 4 attention heads, 4 cosine heads, InfoNCE tau=0.01,
#  lr 5e-5, 5 epochs, batch 128/GPU x 8 GPUs, learnable fusion lambda init logit 0).
set -e
cd "$(dirname "$0")/.."

export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=1

GPU_COUNT=8
EMBED_MODEL=clip   # clip | siglip | siglip2 (features must be extracted with the same encoder)
OUTPUT_DIR=checkpoints/${EMBED_MODEL}_1layers_cw4_h4_ch4_infonce_T0.01_LR5e-5_learnlam0.0_llavavideo

torchrun --master_port=29500 --nproc_per_node=$GPU_COUNT \
    training/train.py \
    --llava_video_anno data/train/llava_mc_2_3.json \
    --llava_video_feats_path results/embeddings/llava_video_youtube/$EMBED_MODEL \
    --embed_model $EMBED_MODEL \
    --epochs 5 \
    --batch_size 128 \
    --lr 5e-5 \
    --pe_type rope \
    --num_layers 1 \
    --num_heads 4 \
    --window_size 4 \
    --num_cosine_heads 4 \
    --infonce_temperature 0.01 \
    --init_lambda 0.0 \
    --output_dir $OUTPUT_DIR
