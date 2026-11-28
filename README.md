# Query-Conditioned Evidential Keyframe Sampling for MLLM-Based Long-Form Video Understanding

[![arXiv](https://img.shields.io/badge/arXiv-2604.01002-b31b1b.svg)](https://arxiv.org/abs/2604.01002)
[![WACV 2027](https://img.shields.io/badge/WACV-2027-blue.svg)](https://arxiv.org/abs/2604.01002)

**Yiheng Wang<sup>1</sup>, Lichen Zhu<sup>1</sup>, Yueqian Lin<sup>1</sup>, Yudong Liu<sup>1</sup>,
Jingyang Zhang<sup>2</sup>, Hai "Helen" Li<sup>1</sup>, Yiran Chen<sup>1</sup>**

<sup>1</sup>Duke University &nbsp;&nbsp; <sup>2</sup>Independent Researcher &nbsp;&nbsp;

Official code for the WACV 2027 paper. This repository contains the query-conditioned evidence
scoring network, its training code, the released CLIP checkpoint, and the evidential keyframe
sampling pipeline for long-video benchmarks.

## Overview

A one-hour video sampled at 1 FPS gives 3,600 frames, far more than an MLLM's context window can
hold. To answer a question, the model needs the few frames that contain the **evidence** for the
answer, and these are not always the frames most semantically similar to the question.

We start from an information-theoretic objective: pick the frames `S` that maximize the conditional
mutual information `I(S; O | Q)` between the frames and the answer `O`, given the query `Q`. A modular
singleton-gain surrogate turns this into a frame-wise criterion. We implement that criterion with a
lightweight **query-conditioned evidence scoring network**, about 10M trainable parameters on top
of a frozen CLIP encoder. It is trained with a multi-positive contrastive loss on annotated
answer-supporting segments, with no MLLM in the loop and no RL.

With Qwen2.5-VL-7B and a 32-frame budget, our sampling beats uniform sampling by **+10.1** points on
LVBench and **+4.4** points on the Video-MME long subset.

## Method

For a video with 1-FPS frame features `v_1..v_T` and query feature `q`, both from the frozen
vision-language encoder, the scoring network `g_θ` has three parts (`model/frame_selector.py`):

| Paper component | What it does | Code |
|---|---|---|
| Temporal evidence aggregator | Causal window attention: frame τ attends to frames `τ-w+1 … τ` (`w = 4`), RoPE positions | `CustomTransformerEncoder` |
| Query-guided evidence gating | `g_i = σ(W_h h_i + W_q q + b)`, `u_i = h_i ⊙ g_i` | `QueryGuidedEvidenceGating` |
| Evidence score head | Cosine similarity in `H = 4` subspaces, each with a learnable temperature `γ_a`, fused with the encoder's own frame–query cosine: `g_θ = λ·cos(v_i, q) + (1-λ)·(1/H)Σ_a s_{i,a}`, with learnable `λ` | `MultiHeadScaledCosineEstimator`, `AttentionFrameSelector.forward` |

**Training.** For every query, frames inside the annotated evidence segments are positives and all
other frames are negatives. The loss is the multi-positive InfoNCE with temperature τ = 0.01.

### Evidential keyframe sampling

At test time the 1-FPS candidates are split into `B` temporal bins, and the `r` highest-scoring
frames are kept from each bin, for a budget of `m = B·r` frames (Eq. 5 in the paper; code in
`utils/sampling.py`). The chosen frames are passed to the MLLM in chronological order. `r` sets the
coverage–concentration trade-off:

| `--sampling` | bins / frames per bin | behaviour | used in the paper for |
|---|---|---|---|
| `coverage` | `B = m`, `r = 1` | one frame per temporal bin; spreads the budget over the whole video | Video-MME |
| `concentration` | `B = 1`, `r = m` | the `m` highest-scoring frames overall; spends the budget on the strongest evidence | LVBench |
| `--frames_per_bin R` | `B = m / R`, `r = R` | anything between the two | – |

```python
from utils import evidential_sampling

frames, frame_scores = evidential_sampling(scores, frame_indices, num_frames=32, frames_per_bin=1)     # coverage
frames, frame_scores = evidential_sampling(scores, frame_indices, num_frames=32, frames_per_bin=None)  # concentration
```

## Results

Results from the paper, measured as QA accuracy (%) with [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval).
"Uniform" is our reproduction of each backbone with uniformly sampled frames.

| MLLM | Frames | LVBench<br>Uniform → Ours | Video-MME Long<br>Uniform → Ours | Video-MME Avg<br>Uniform → Ours |
|---|:---:|:---:|:---:|:---:|
| Qwen2-VL-7B | 32 | 39.1 → **49.1** | 48.7 → **51.4** | 58.0 → **60.1** |
| Qwen2.5-VL-7B | 32 | 37.6 → **47.7** | 50.6 → **55.0** | 60.7 → **63.6** |
| LLaVA-Video-7B | 64 | 41.7 → **49.4** | – | – |
| InternVL-3-8B | 32 | 44.0 → **52.3** | – | 64.9 → **66.0** |
| InternVL-3.5-8B | 32 | 41.0 → **51.0** | – | 63.7 → **64.5** |
| Qwen3-VL-8B | 32 | 39.3 → **53.5** | – | 65.6 → **66.9** |
| Gemini-2.5-Flash | 64 | 42.6 → **51.8** | – | – |

With Qwen3-VL-8B on LVBench, 300 frames chosen by our sampling reach 57.9%, close to the 58.0%
reported with about 2K uniformly sampled frames, using roughly one third of the visual tokens.
See the paper for the comparison with other keyframe samplers and the ablations on encoder, frame
budget, window size and sampling regime.

## Repository layout

```
model/frame_selector.py          # evidence scoring network (AttentionFrameSelector)
data_utils/dataset.py            # Seeker-173K / LLaVA-Video evidence dataset + per-epoch resampling
training/train.py                # (DDP) training
inference/infer.py               # multi-GPU scoring + evidential keyframe sampling on benchmarks
embedding/extract_embeddings.py  # 1-FPS frame features (CLIP / SigLIP / SigLIP2) for training videos
utils/sampling.py                # evidential keyframe sampling (coverage / concentration)
utils/                           # also: encoder registry, video decoding, frame-level P/R/F1
scripts/                         # extract_train_features.sh, train.sh, infer.sh
checkpoints/frame_selector_clip.pth   # released weights
```

## Installation

```bash
conda create -n evidential-ks python=3.10 -y
conda activate evidential-ks
pip install -r requirements.txt
```

Tested with PyTorch 2.10 and transformers 4.57. The frozen encoder is downloaded from the
Hugging Face Hub on first use:

| `--embed_model` | Hugging Face model | feature dim |
|---|---|---|
| `clip` (default, released) | `openai/clip-vit-large-patch14` | 768 |
| `siglip` | `google/siglip-large-patch16-384` | 1024 |
| `siglip2` | `google/siglip2-large-patch16-512` | 1024 |

Use the same encoder for feature extraction, training and inference. The checkpoint records its
encoder in `cfg["embed_model"]`, and `inference/infer.py` reads it from there by default.

## Released checkpoint

`checkpoints/frame_selector_clip.pth` contains `model_state_dict`, `cfg` and `fusion_lambda`:

| setting | value |
|---|---|
| encoder | CLIP ViT-L/14 (frozen) |
| temporal evidence aggregator | 1 layer, 4 heads, causal window `w = 4`, RoPE |
| evidence score head | `H = 4` subspaces |
| fusion λ | learnable, init σ(0) = 0.5 → final 0.494 |
| loss | multi-positive InfoNCE, τ = 0.01 |
| training data | LLaVA-Video subset of Seeker-173K (`llava_mc_2_3.json`, 264,554 QA pairs) |
| optimisation | AdamW, lr 5e-5, wd 1e-3, 10% linear warmup + cosine decay, 5 epochs, batch 128 per GPU × 8 GPUs |

Minimal usage:

```python
import torch
from model import AttentionFrameSelector
from utils import evidential_sampling

ckpt = torch.load("checkpoints/frame_selector_clip.pth", map_location="cpu", weights_only=False)
model = AttentionFrameSelector(**ckpt["cfg"]["model"])
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

# frame_feats: [T, 768] CLIP image features at 1 FPS; text_feat: [1, 768] CLIP text feature
with torch.no_grad():
    scores = model(frame_feats, text_feat).tolist()   # [T] evidence scores
frames, _ = evidential_sampling(scores, list(range(len(scores))), num_frames=32, frames_per_bin=1)
```

## Data preparation

### Training

* Annotations: `llava_mc_2_3.json`, the LLaVA-Video subset of
  [Seeker-173K](https://arxiv.org/abs/2601.23224). Each entry has `video_id`, `question`, `options`,
  `answer` and `clue_segments` (the evidence segments, in seconds).
* Videos: the matching YouTube videos from LLaVA-Video-178K (`2_3_m_youtube_v0_1`).

```
data/train/llava_mc_2_3.json
data/train/LLaVA-Video-178K/videos/{video_id}.mp4
```

Extract 1-FPS frame features (one `{video_id}.pt` file per video). Set `EMBED_MODEL` in the
script to `clip`, `siglip` or `siglip2`:

```bash
bash scripts/extract_train_features.sh   # -> results/embeddings/llava_video_youtube/$EMBED_MODEL/
```

### Evaluation benchmarks

The default locations are listed in `BENCHMARK_DEFAULTS` in `inference/infer.py`. You can override
them with `--anno_path` / `--video_path`.

| benchmark | `--anno_path` | `--video_path` |
|---|---|---|
| Video-MME | dir containing `test-00000-of-00001.parquet` | dir of `{videoID}.mp4` |
| LVBench | HF `lmms-lab/LVBench` arrow file (`lv_bench-train.arrow`) | video dir |
| LongVideoBench | `lvb_val.json` | video dir |
| MLVU | MLVU root (with `json/`) | `MLVU/video` |
| EgoSchema | `questions.json` | dir of `{q_uid}.mp4` |

## Training

```bash
bash scripts/train.sh
```

This reproduces the released configuration on 8 GPUs. To train on SigLIP or SigLIP2 features,
set `EMBED_MODEL=siglip` or `EMBED_MODEL=siglip2` in the script; this passes `--embed_model` and
picks the matching feature directory. To report frame-level P/R/F1 for both sampling regimes on a
10% held-out split each epoch, add `--validate`.

## Inference: evidential keyframe sampling

```bash
bash scripts/infer.sh
# or
python inference/infer.py \
    --ckpt_path checkpoints/frame_selector_clip.pth \
    --benchmark videomme \
    --num_frames 8 16 32 64 \
    --sampling coverage concentration \
    --output_dir outputs/frame_selector_clip \
    --embed_dir results/embeddings/videomme/clip
```

Add `--frames_per_bin 2 4` to also write intermediate regimes (saved as `r2`, `r4`).

Outputs in `--output_dir`:

* `{benchmark}_all_scores.json`: the original annotations plus `frame_indices` (frame numbers of the
  1-FPS candidates in the source video) and `scores` (evidence scores).
* `{benchmark}_{m}_{sampling}.json`: the original annotations plus `selected_frames` (frame numbers in
  the source video, chronological) and `selected_scores`, e.g. `videomme_32_coverage.json`,
  `lvbench_32_concentration.json`.

Scores are computed once. Sampling is re-run from `{benchmark}_all_scores.json`, so changing
`--num_frames` / `--sampling` / `--frames_per_bin` needs no GPU work. Frame features are cached in
`--embed_dir`, so later runs skip video decoding; use a separate directory for each encoder.

To evaluate an MLLM, load `selected_frames` from the output JSON in place of uniformly sampled
frames, for example in an lmms-eval task. The paper's setting is `coverage` for Video-MME and
`concentration` for LVBench.

## Citation

```bibtex
@inproceedings{wang2027evidential,
  title     = {Query-Conditioned Evidential Keyframe Sampling for MLLM-Based Long-Form Video Understanding},
  author    = {Wang, Yiheng and Zhu, Lichen and Lin, Yueqian and Liu, Yudong and Zhang, Jingyang and Li, Hai Helen and Chen, Yiran},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

## Acknowledgments

This work was supported in part by NSF 2625580, NSF IIS-2332744, and ARO W911NF-23-2-0224. We thank
the Gemini Academic Program for API credits. Training annotations come from Seeker-173K / Video-o3
and videos from LLaVA-Video-178K. Evaluation uses lmms-eval.
