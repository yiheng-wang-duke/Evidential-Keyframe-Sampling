"""
Training data: LLaVA-Video (YouTube) multiple-choice QA with clue segments.

Each annotation entry:
    {
      "video_id":      "ytb_ViX-vjU7eaQ",
      "question":      "What is the person wearing while working in the garden?",
      "options":       ["A. ...", "B. ...", "C. ...", "D. ..."],
      "clue_segments": [[2, 6], [10, 15], ...],   # seconds
      "answer":        "D"
    }

Pre-extracted 1-FPS CLIP features are expected at ``{feats_path}/{video_id}.pt``
(see ``embedding/extract_embeddings.py``), so frame index == second.
"""

import json
import os
import random
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset


def load_json_or_jsonl(file_path: str) -> List[Dict[str, Any]]:
    if file_path.endswith(".jsonl"):
        with open(file_path, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    if file_path.endswith(".json"):
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    raise ValueError(f"Unsupported file format: {file_path}. Only .json and .jsonl are supported.")


class LLaVAVideoDataset(Dataset):
    """Returns a fixed-length window of frame features with binary relevance labels."""

    def __init__(
        self,
        annotation_file: str,
        feats_path: str,
        split: str = "train",
        sample_length: int = 180,
        indices: Optional[List[int]] = None,
        include_options: bool = True,
    ):
        """
        Args:
            annotation_file : Path to the annotation json (e.g. llava_mc_2_3.json).
            feats_path      : Directory with pre-extracted ``{video_id}.pt`` features.
            split           : "train" (random window) or "val" (window centred on clues).
            sample_length   : Temporal window length fed to the model.
            indices         : Optional subset of annotation indices (train/val split).
            include_options : Append answer options to the text query.
        """
        self.split = split
        self.feats_path = feats_path
        self.sample_length = sample_length
        self.include_options = include_options

        all_annotations = load_json_or_jsonl(annotation_file)
        self.annotations = [all_annotations[i] for i in indices] if indices is not None else all_annotations

        unique_videos = len({a["video_id"] for a in self.annotations})
        print(f"LLaVAVideoDataset [{split}]: {len(self.annotations)} samples, {unique_videos} unique videos")

    def _format_query(self, question: str, options: List[str]) -> str:
        if self.include_options:
            return f"{question} {' '.join(options)}"
        return question

    @staticmethod
    def _positive_frame_set(clue_segments: List[List[float]], num_frames: int) -> set:
        positives = set()
        for seg in clue_segments:
            start_f = max(0, int(seg[0]))
            end_f = min(num_frames - 1, int(seg[1]))
            positives.update(range(start_f, end_f + 1))
        return positives

    def _sample_window(self, features: torch.Tensor, clue_segments: List[List[float]]):
        """Sample a ``sample_length`` window and build 0/1 labels.

        Train: window placed randomly so that the clue centre lies in 20%-80% of it.
        Val:   window centred on the clue centre.
        Short videos are padded by repeating the last frame.
        """
        num_frames, feat_dim = features.shape
        positive_frames = self._positive_frame_set(clue_segments, num_frames)
        center = int(np.mean(sorted(positive_frames))) if positive_frames else num_frames // 2

        if num_frames <= self.sample_length:
            sampled = torch.zeros(self.sample_length, feat_dim, dtype=features.dtype)
            sampled[:num_frames] = features
            if num_frames < self.sample_length:
                sampled[num_frames:] = features[-1].unsqueeze(0).expand(self.sample_length - num_frames, -1)
            labels = torch.zeros(self.sample_length, dtype=torch.long)
            for f in positive_frames:
                if f < self.sample_length:
                    labels[f] = 1
            return sampled, labels

        centred_start = max(0, min(center - self.sample_length // 2, num_frames - self.sample_length))
        if self.split == "train":
            min_start = max(0, center - int(self.sample_length * 0.8))
            max_start = min(num_frames - self.sample_length, center - int(self.sample_length * 0.2))
            start_idx = random.randint(min_start, max_start) if max_start >= min_start else centred_start
        else:
            start_idx = centred_start
        start_idx = max(0, min(start_idx, num_frames - self.sample_length))

        sampled = features[start_idx: start_idx + self.sample_length]
        labels = torch.zeros(self.sample_length, dtype=torch.long)
        for f in positive_frames:
            rel = f - start_idx
            if 0 <= rel < self.sample_length:
                labels[rel] = 1
        return sampled, labels

    def __len__(self) -> int:
        return len(self.annotations)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.annotations[idx]
        video_id = item["video_id"]
        feat_file = os.path.join(self.feats_path, f"{video_id}.pt")
        try:
            features = torch.load(feat_file, weights_only=True)["embeddings"]
        except Exception as exc:
            raise FileNotFoundError(f"Cannot load feature file {feat_file}: {exc}") from exc

        sampled_feats, labels = self._sample_window(features, item["clue_segments"])
        return {
            "video_id": video_id,
            "query": self._format_query(item["question"], item["options"]),
            "question": item["question"],
            "answer": item["answer"],
            "feats": sampled_feats,   # [sample_length, D]
            "labels": labels,         # [sample_length]
        }


class ResampledDataset(Dataset):
    """Draws ``total_samples`` items with replacement from one or more datasets
    according to ``sampling_ratios``. Call ``set_epoch`` each epoch to redraw.
    """

    def __init__(
        self,
        datasets: Dict[str, Dataset],
        sampling_ratios: Dict[str, float],
        total_samples: Optional[int] = None,
        seed: int = 42,
    ):
        if set(datasets) != set(sampling_ratios):
            raise ValueError("Dataset names and sampling ratio keys must match.")
        ratio_sum = sum(sampling_ratios.values())
        if ratio_sum <= 0:
            raise ValueError(f"Sampling ratios must be positive, got {sampling_ratios}")

        self.datasets = datasets
        self.sampling_ratios = {k: v / ratio_sum for k, v in sampling_ratios.items()}
        self.dataset_sizes = {name: len(ds) for name, ds in datasets.items()}
        self.total_samples = total_samples if total_samples is not None else sum(self.dataset_sizes.values())
        self.seed = seed
        self._generate_sampling_plan()

    def _generate_sampling_plan(self):
        rng = np.random.RandomState(self.seed)
        names = list(self.datasets.keys())
        probs = [self.sampling_ratios[n] for n in names]
        self.sampling_plan = []
        for _ in range(self.total_samples):
            name = rng.choice(names, p=probs)
            self.sampling_plan.append((name, rng.randint(0, self.dataset_sizes[name])))

    def set_epoch(self, epoch: int):
        self.seed = epoch
        self._generate_sampling_plan()

    def __len__(self) -> int:
        return self.total_samples

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        name, ds_idx = self.sampling_plan[idx]
        sample = self.datasets[name][ds_idx]
        sample["dataset_source"] = name
        return sample


def train_val_split(annotation_file: str, val_ratio: float = 0.1, split_seed: int = 42) -> Dict[str, List[int]]:
    """Deterministic train/val split of annotation indices."""
    n_total = len(load_json_or_jsonl(annotation_file))
    n_val = max(1, int(n_total * val_ratio))
    perm = np.random.RandomState(split_seed).permutation(n_total).tolist()
    return {"train": sorted(perm[: n_total - n_val]), "val": sorted(perm[n_total - n_val:])}


def build_datasets(
    annotation_file: str,
    feats_path: str,
    sample_length: int = 180,
    use_validation: bool = False,
    val_ratio: float = 0.1,
    total_samples: Optional[int] = None,
    seed: int = 42,
):
    """Build (train_dataset, val_dataset). ``val_dataset`` is None without validation,
    in which case all annotations are used for training."""
    train_idx, val_idx = None, None
    if use_validation:
        split = train_val_split(annotation_file, val_ratio)
        train_idx, val_idx = split["train"], split["val"]
        print(f"Split {os.path.basename(annotation_file)}: {len(train_idx)} train + {len(val_idx)} val")

    train_ds = ResampledDataset(
        {"llava_video": LLaVAVideoDataset(annotation_file, feats_path, "train", sample_length, train_idx)},
        {"llava_video": 1.0},
        total_samples=total_samples,
        seed=seed,
    )
    val_ds = None
    if use_validation:
        val_ds = ResampledDataset(
            {"llava_video": LLaVAVideoDataset(annotation_file, feats_path, "val", sample_length, val_idx)},
            {"llava_video": 1.0},
            total_samples=total_samples // 10 if total_samples else None,
            seed=seed + 1000,
        )
    return train_ds, val_ds
