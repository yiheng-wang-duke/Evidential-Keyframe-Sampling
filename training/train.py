#!/usr/bin/env python3
"""
Train the AttentionFrameSelector on LLaVA-Video clue annotations.

Model: Causal Window Attention + QGEG + Multi-Head Scaled Cosine Estimator
       + score fusion  final = lambda * clip_cos + (1 - lambda) * model_score
Loss:  multi-positive InfoNCE over frames of each video.

Launch (8 GPUs):
    torchrun --nproc_per_node=8 training/train.py \
        --llava_video_anno data/train/llava_mc_2_3.json \
        --llava_video_feats_path results/embeddings/llava_video_youtube/clip \
        --embed_model clip \
        --output_dir checkpoints/my_run
"""

import argparse
import logging
import math
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoModel, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_utils import build_datasets
from model import AttentionFrameSelector
from utils import EMBED_MODEL_CONFIGS, text_processor_kwargs
from utils.metrics import compute_metrics_at_k, select_frames_concentration, select_frames_coverage

logger = logging.getLogger("train")


def setup_logging(output_dir: str, rank: int):
    handlers = [logging.StreamHandler()]
    if rank == 0:
        os.makedirs(output_dir, exist_ok=True)
        handlers.append(logging.FileHandler(os.path.join(output_dir, "train.log")))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", handlers=handlers)


def parse_args():
    p = argparse.ArgumentParser(description="Train AttentionFrameSelector")

    # Data
    p.add_argument("--llava_video_anno", type=str, required=True,
                   help="LLaVA-Video annotation json with clue_segments (e.g. llava_mc_2_3.json)")
    p.add_argument("--llava_video_feats_path", type=str, required=True,
                   help="Directory with pre-extracted frame features ({video_id}.pt) of --embed_model")
    p.add_argument("--sample_length", type=int, default=180, help="Temporal window length")
    p.add_argument("--total_samples", type=int, default=None,
                   help="Samples per epoch (default: number of annotations)")

    # Frozen encoder (must match the encoder used to extract --llava_video_feats_path)
    p.add_argument("--embed_model", type=str, default="clip", choices=list(EMBED_MODEL_CONFIGS))

    # Model
    p.add_argument("--hidden_dim", type=int, default=768)
    p.add_argument("--num_heads", type=int, default=4, help="Heads in the causal window transformer")
    p.add_argument("--num_layers", type=int, default=1, help="Causal window transformer layers")
    p.add_argument("--window_size", type=int, default=4, help="Causal attention window size")
    p.add_argument("--num_cosine_heads", type=int, default=4, help="Heads in the scaled cosine estimator")
    p.add_argument("--pe_type", type=str, default="rope", choices=["cosine", "rope"])
    p.add_argument("--init_lambda", type=float, default=0.0,
                   help="Initial logit of the learnable fusion lambda (0.0 -> lambda=0.5)")
    p.add_argument("--fixed_lambda", type=float, default=None,
                   help="Use a fixed (non-learnable) fusion lambda in [0, 1]; overrides --init_lambda")

    # Loss
    p.add_argument("--infonce_temperature", type=float, default=0.01)

    # Optimisation
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=128, help="Batch size per GPU")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight_decay", type=float, default=0.001)
    p.add_argument("--warmup_ratio", type=float, default=0.1, help="Warmup fraction of total steps")
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--num_workers", type=int, default=4)

    # Validation (a held-out split of the training annotations)
    p.add_argument("--validate", action="store_true",
                   help="Hold out --val_ratio of annotations and evaluate every --eval_freq epochs")
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--eval_freq", type=int, default=1)
    p.add_argument("--eval_num_frames", type=int, nargs="+", default=[8, 16, 32, 64])

    # Checkpointing
    p.add_argument("--output_dir", type=str, default="checkpoints/frame_selector")
    p.add_argument("--save_freq", type=int, default=1)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def setup_distributed():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank, world_size, local_rank = (int(os.environ[k]) for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"))
    else:
        rank, world_size, local_rank = 0, 1, 0
    if world_size > 1:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank


def get_lr_scheduler(optimizer, warmup_steps, total_steps):
    """Linear warmup followed by cosine decay."""
    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(progress * 3.14159))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def encode_text_queries(queries, enc_model, enc_processor, device, embed_model="clip"):
    """L2-normalised text features from the frozen encoder, [B, D]."""
    queries = [q if q is not None else "" for q in queries]
    inputs = enc_processor(text=queries, return_tensors="pt", **text_processor_kwargs(embed_model))
    inputs = {k: v.to(device) for k, v in inputs.items() if not k.startswith("pixel")}
    text_features = enc_model.get_text_features(**inputs).float()
    return text_features / text_features.norm(dim=-1, keepdim=True)


def infonce_loss(logits, labels, temperature):
    """Multi-positive InfoNCE over the frames of each sample.

    logits, labels: [B, T]. Samples without positives (or only positives) are skipped.
    """
    total, count = 0.0, 0
    for i in range(logits.shape[0]):
        pos_mask = labels[i] > 0.5
        n_pos = pos_mask.sum()
        if n_pos == 0 or logits.shape[1] <= n_pos:
            continue
        log_denom = torch.logsumexp(logits[i] / temperature, dim=0)
        total += (-logits[i][pos_mask] / temperature + log_denom).mean()
        count += 1
    return total / count if count > 0 else torch.tensor(0.0, device=logits.device)


def forward_batch(model, batch, enc_model, enc_processor, device, embed_model):
    """Run the model on a batch, returning per-frame scores [B, T] and labels [B, T]."""
    vision_features = batch["feats"].to(device)          # [B, T, D] raw image features
    labels = batch["labels"].to(device).float()          # [B, T]
    text_features = encode_text_queries(batch["query"], enc_model, enc_processor, device, embed_model)  # [B, D]
    clip_scores = F.cosine_similarity(vision_features, text_features.unsqueeze(1), dim=-1)    # [B, T]

    logits = torch.stack([
        model(vision_features[i], text_features[i:i + 1], clip_scores=clip_scores[i])
        for i in range(vision_features.shape[0])
    ], dim=0)
    return logits, labels


def train_epoch(model, loader, optimizer, scheduler, enc_model, enc_processor, device, epoch, args, rank):
    model.train()
    raw_model = model.module if hasattr(model, "module") else model
    total_loss, num_batches, lambda_sum = 0.0, 0, 0.0

    for batch_idx, batch in enumerate(loader):
        optimizer.zero_grad()
        logits, labels = forward_batch(model, batch, enc_model, enc_processor, device, args.embed_model)
        loss = infonce_loss(logits, labels, args.infonce_temperature)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        num_batches += 1
        lam = raw_model.fusion_lambda.item()
        lambda_sum += lam

        if rank == 0 and (batch_idx + 1) % 10 == 0:
            logger.info(f"Epoch [{epoch + 1}/{args.epochs}] Batch [{batch_idx + 1}/{len(loader)}] "
                        f"InfoNCE: {loss.item():.4f} LR: {scheduler.get_last_lr()[0]:.6f} λ: {lam:.4f}")

    if rank == 0 and num_batches:
        logger.info(f"Epoch [{epoch + 1}] Average fusion λ: {lambda_sum / num_batches:.4f}")
    return total_loss / max(num_batches, 1)


@torch.no_grad()
def evaluate(model, loader, enc_model, enc_processor, device, rank, select_nums, embed_model):
    """Frame-level precision / recall / F1 of the coverage and concentration sampling regimes."""
    model.eval()
    all_scores, all_labels = [], []
    for batch in loader:
        logits, labels = forward_batch(model, batch, enc_model, enc_processor, device, embed_model)
        all_scores.append(logits.cpu())
        all_labels.append(labels.cpu())

    all_scores = torch.cat(all_scores)
    all_labels = torch.cat(all_labels)
    padding_mask = torch.ones_like(all_labels, dtype=torch.bool)
    gt_binary = (all_labels > 0.5).float()

    metrics = compute_metrics_at_k(all_scores, all_labels, k_values=list(select_nums),
                                   padding_mask=padding_mask, methods=["coverage", "concentration"])
    metrics["avg_gt_frames"] = all_labels.sum(dim=1).mean().item()
    for k in select_nums:
        metrics[f"coverage_k{k}_avg_selected_gt"] = (select_frames_coverage(all_scores, k, padding_mask).float() * gt_binary).sum(1).mean().item()
        metrics[f"concentration_k{k}_avg_selected_gt"] = (select_frames_concentration(all_scores, k, padding_mask).float() * gt_binary).sum(1).mean().item()

    if rank == 0:
        raw_model = model.module if hasattr(model, "module") else model
        logger.info(f"Validation (fusion λ={raw_model.fusion_lambda.item():.4f}), "
                    f"avg GT frames/sample: {metrics['avg_gt_frames']:.2f}")
        for k in select_nums:
            for m, name in (("coverage", "Coverage"), ("concentration", "Concentration")):
                logger.info(f"  {name}-{k}: P={metrics[f'{m}_k{k}_precision']:.4f} "
                            f"R={metrics[f'{m}_k{k}_recall']:.4f} F1={metrics[f'{m}_k{k}_f1']:.4f} "
                            f"SelGT={metrics[f'{m}_k{k}_avg_selected_gt']:.2f}")
    return metrics


def save_checkpoint(path, epoch, raw_model, optimizer, model_config, embed_model, metrics=None):
    ckpt = {
        "epoch": epoch,
        "model_state_dict": raw_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "fusion_lambda": raw_model.fusion_lambda.item(),
        "cfg": {"model": model_config, "embed_model": embed_model},
    }
    if metrics is not None:
        ckpt["metrics"] = metrics
    torch.save(ckpt, path)


def main():
    args = parse_args()
    rank, world_size, local_rank = setup_distributed()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    setup_logging(args.output_dir, rank)
    torch.manual_seed(args.seed + rank)

    if rank == 0:
        logger.info("=" * 70)
        logger.info("Training AttentionFrameSelector")
        logger.info(f"world_size={world_size}  device={device}")
        logger.info(f"args: {vars(args)}")
        logger.info("=" * 70)

    # ---------------- data ----------------
    train_dataset, val_dataset = build_datasets(
        annotation_file=args.llava_video_anno,
        feats_path=args.llava_video_feats_path,
        sample_length=args.sample_length,
        use_validation=args.validate,
        val_ratio=args.val_ratio,
        total_samples=args.total_samples,
        seed=args.seed,
    )
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=train_sampler,
                              shuffle=train_sampler is None, num_workers=args.num_workers, pin_memory=True)
    val_loader = None
    if val_dataset is not None:
        val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False) if world_size > 1 else None
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, sampler=val_sampler,
                                shuffle=False, num_workers=args.num_workers, pin_memory=True)

    # ---------------- frozen text encoder ----------------
    embed_cfg = EMBED_MODEL_CONFIGS[args.embed_model]
    if rank == 0:
        logger.info(f"Loading text encoder: {embed_cfg['model_name']} ({args.embed_model})")
    enc_model = AutoModel.from_pretrained(embed_cfg["model_name"]).to(device).eval()
    enc_processor = AutoProcessor.from_pretrained(embed_cfg["model_name"])
    for p in enc_model.parameters():
        p.requires_grad = False

    # ---------------- model ----------------
    learnable_lambda = args.fixed_lambda is None
    model_config = {
        "vision_dim": embed_cfg["dim"],
        "text_dim": embed_cfg["dim"],
        "model_dim": args.hidden_dim,
        "nhead": args.num_heads,
        "num_layers": args.num_layers,
        "window_size": args.window_size,
        "num_cosine_heads": args.num_cosine_heads,
        "pe_type": args.pe_type,
        "rope_base": 10000.0,
        "dropout": 0.1,
        "learnable_lambda": learnable_lambda,
        "init_lambda": args.init_lambda if learnable_lambda else args.fixed_lambda,
    }
    model = AttentionFrameSelector(**model_config).to(device)
    if rank == 0:
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"Model config: {model_config}")
        logger.info(f"Trainable parameters: {n_params:,}  initial λ={model.fusion_lambda.item():.4f} "
                    f"({'learnable' if learnable_lambda else 'fixed'})")

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    raw_model = model.module if world_size > 1 else model

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_lr_scheduler(optimizer, warmup_steps, total_steps)
    if rank == 0:
        logger.info(f"Training steps: {total_steps} (warmup: {warmup_steps})  "
                    f"Loss: InfoNCE (tau={args.infonce_temperature})")

    start_epoch = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        for _ in range(start_epoch * len(train_loader)):
            scheduler.step()
        if rank == 0:
            logger.info(f"Resumed from {args.resume} (next epoch {start_epoch + 1})")

    if val_loader is not None:
        if rank == 0:
            logger.info("Evaluating untrained model (baseline)")
        evaluate(model, val_loader, enc_model, enc_processor, device, rank, args.eval_num_frames, args.embed_model)

    # ---------------- training loop ----------------
    best_f1 = 0.0
    for epoch in range(start_epoch, args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        train_dataset.set_epoch(epoch)
        if rank == 0:
            logger.info(f"\nEpoch {epoch + 1}/{args.epochs}")

        train_loss = train_epoch(model, train_loader, optimizer, scheduler,
                                 enc_model, enc_processor, device, epoch, args, rank)
        if rank == 0:
            logger.info(f"Epoch [{epoch + 1}/{args.epochs}] Train Loss: {train_loss:.4f} "
                        f"fusion λ: {raw_model.fusion_lambda.item():.4f}")

        if val_loader is not None and (epoch + 1) % args.eval_freq == 0:
            metrics = evaluate(model, val_loader, enc_model, enc_processor, device, rank,
                               args.eval_num_frames, args.embed_model)
            best_m = 64 if 64 in args.eval_num_frames else max(args.eval_num_frames)
            f1 = metrics[f"coverage_k{best_m}_f1"]
            if rank == 0 and f1 > best_f1:
                best_f1 = f1
                save_checkpoint(os.path.join(args.output_dir, "best_model.pth"),
                                epoch, raw_model, optimizer, model_config, args.embed_model, metrics)
                logger.info(f"Saved best model (Coverage-{best_m} F1={best_f1:.4f})")

        if rank == 0 and (epoch + 1) % args.save_freq == 0:
            path = os.path.join(args.output_dir, f"checkpoint_epoch_{epoch + 1}.pth")
            save_checkpoint(path, epoch, raw_model, optimizer, model_config, args.embed_model)
            logger.info(f"Saved checkpoint: {path} (fusion λ={raw_model.fusion_lambda.item():.4f})")

    if rank == 0:
        logger.info(f"Training completed. Final fusion λ: {raw_model.fusion_lambda.item():.4f}")
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
