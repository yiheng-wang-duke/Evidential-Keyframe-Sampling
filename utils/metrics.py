"""
Frame Selection Metrics

Implements precision, recall, and F1 metrics for frame selection evaluation.
Selection follows the two sampling regimes of utils/sampling.py on padded batches:
coverage (one frame per bin) and concentration (the k highest-scoring frames overall).
"""

import torch
from typing import List, Tuple


def select_frames_concentration(scores: torch.Tensor, k: int, padding_mask: torch.Tensor = None) -> torch.Tensor:
    """
    Concentration regime: select the k highest-scoring frames.

    Args:
        scores: [B, T] frame scores
        k: number of frames to select
        padding_mask: [B, T] boolean mask (True for valid positions)

    Returns:
        selected_mask: [B, T] boolean mask with k True values per sample
    """
    B, T = scores.shape
    selected_mask = torch.zeros_like(scores, dtype=torch.bool)

    for i in range(B):
        if padding_mask is not None:
            valid_scores = scores[i].clone()
            valid_scores[~padding_mask[i]] = float('-inf')
        else:
            valid_scores = scores[i]

        _, top_indices = torch.topk(valid_scores, min(k, T), largest=True)
        selected_mask[i, top_indices] = True

    return selected_mask


def select_frames_coverage(scores: torch.Tensor, k: int, padding_mask: torch.Tensor = None) -> torch.Tensor:
    """
    Coverage regime: divide the sequence into k equal bins and
    select the highest-scoring frame in each bin.

    Args:
        scores: [B, T] frame scores
        k: number of bins (and frames to select)
        padding_mask: [B, T] boolean mask (True for valid positions)

    Returns:
        selected_mask: [B, T] boolean mask with k True values per sample
    """
    B, T = scores.shape
    selected_mask = torch.zeros_like(scores, dtype=torch.bool)

    for i in range(B):
        if padding_mask is not None:
            valid_length = padding_mask[i].sum().item()
        else:
            valid_length = T

        if valid_length == 0:
            continue

        # Calculate bin size
        bin_size = valid_length / k

        for bin_idx in range(k):
            # Calculate bin boundaries
            start_idx = int(bin_idx * bin_size)
            end_idx = int((bin_idx + 1) * bin_size) if bin_idx < k - 1 else valid_length

            if start_idx >= end_idx:
                continue

            # Scores in this bin
            bin_scores = scores[i, start_idx:end_idx].clone()

            # Highest-scoring frame in the bin
            max_idx_in_bin = torch.argmax(bin_scores).item()
            global_idx = start_idx + max_idx_in_bin

            selected_mask[i, global_idx] = True

    return selected_mask


def compute_precision_recall_f1(
    scores: torch.Tensor,
    labels: torch.Tensor,
    k: int,
    padding_mask: torch.Tensor = None,
    method: str = 'coverage'
) -> Tuple[float, float, float]:
    """
    Compute precision, recall, and F1 score for frame selection.

    Args:
        scores: [B, T] predicted frame scores
        labels: [B, T] binary labels (1 for positive, 0 for negative)
        k: number of frames to select
        padding_mask: [B, T] boolean mask (True for valid positions)
        method: sampling regime, 'coverage' or 'concentration'

    Returns:
        precision: precision score
        recall: recall score (positive sample coverage)
        f1: F1 score
    """
    if method == 'concentration':
        selected_mask = select_frames_concentration(scores, k, padding_mask)
    elif method == 'coverage':
        selected_mask = select_frames_coverage(scores, k, padding_mask)
    else:
        raise ValueError(f"Unknown selection method: {method}")

    # Apply padding mask to labels and selected_mask
    if padding_mask is not None:
        labels = labels * padding_mask.float()
        selected_mask = selected_mask & padding_mask

    # Convert to float for computation
    selected = selected_mask.float()
    ground_truth = (labels > 0.5).float()

    # Compute true positives, false positives, false negatives
    tp = (selected * ground_truth).sum()
    fp = (selected * (1 - ground_truth)).sum()
    fn = ((1 - selected) * ground_truth).sum()

    # Compute precision and recall
    precision = tp / (tp + fp + 1e-10)
    recall = tp / (tp + fn + 1e-10)

    # Compute F1
    f1 = 2 * precision * recall / (precision + recall + 1e-10)

    return precision.item(), recall.item(), f1.item()


def compute_metrics_at_k(
    scores: torch.Tensor,
    labels: torch.Tensor,
    k_values: List[int] = [5, 10, 20],
    padding_mask: torch.Tensor = None,
    methods: List[str] = ['coverage', 'concentration']
) -> dict:
    """
    Compute precision, recall, and F1 for multiple k values and methods.

    Args:
        scores: [B, T] predicted frame scores
        labels: [B, T] binary labels
        k_values: list of k values to evaluate
        padding_mask: [B, T] boolean mask (True for valid positions)
        methods: list of sampling regimes to use

    Returns:
        metrics: dictionary of metrics
    """
    metrics = {}

    for method in methods:
        for k in k_values:
            precision, recall, f1 = compute_precision_recall_f1(
                scores, labels, k, padding_mask, method
            )

            prefix = f"{method}_k{k}"
            metrics[f"{prefix}_precision"] = precision
            metrics[f"{prefix}_recall"] = recall
            metrics[f"{prefix}_f1"] = f1

    return metrics


