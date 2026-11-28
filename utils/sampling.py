"""
Evidential keyframe sampling (Eq. 5 of the paper).

The candidate frames (1 FPS) are partitioned into ``B`` temporal bins and the ``r``
frames with the highest evidence scores are kept from every bin, giving a budget of
``m = B * r`` frames. ``r`` controls the coverage-concentration trade-off:

* ``coverage``      (B = m, r = 1): one frame per bin, spreads the budget over the video.
* ``concentration`` (B = 1, r = m): global top-m, spends the budget on the strongest evidence.

Any ``r`` between the two (``m`` divisible by ``r``) gives an intermediate regime.
The selected frames are returned in chronological order.
"""

from typing import List, Optional, Sequence, Tuple

import torch

# name -> frames per bin (None = the whole budget, i.e. a single bin)
SAMPLING_REGIMES = {"coverage": 1, "concentration": None}


def _uniform_anchors(t: int, n: int) -> List[int]:
    """``n`` evenly spaced integer positions in [0, t]."""
    if n <= 0:
        return []
    if n == 1:
        return [t]
    step = t / (n - 1)
    return [round(i * step) for i in range(n)]


def evidential_sampling(scores: Sequence[float], frame_indices: Sequence[int], num_frames: int,
                        frames_per_bin: Optional[int] = 1) -> Tuple[list, list]:
    """Select ``num_frames`` frames as the top-``frames_per_bin`` frames of each temporal bin.

    Args:
        scores: evidence score of every candidate frame (length T).
        frame_indices: frame number of every candidate in the source video (length T).
        num_frames: frame budget ``m``.
        frames_per_bin: ``r``; ``None`` means ``r = m`` (a single bin).

    Bins are formed by placing ``B = ceil(m / r)`` evenly spaced anchors over the candidates
    and assigning every candidate to its nearest anchor. If the video has at most ``m``
    candidates, all of them are returned.

    Returns:
        (selected frame indices, their scores), both in chronological order.
    """
    T = len(scores)
    m = min(num_frames, T)
    if T <= m:
        return list(frame_indices), list(scores)

    r = m if frames_per_bin is None else max(1, min(frames_per_bin, m))
    num_bins = -(-m // r)

    scores_t = torch.tensor(scores)
    positions = torch.arange(T)
    if num_bins == 1:
        bin_ids = torch.zeros(T, dtype=torch.long)
    else:
        anchors = torch.tensor(_uniform_anchors(T - 1, num_bins))
        bin_ids = torch.tensor([torch.argmin(torch.abs(p - anchors)) for p in positions])

    keep = []
    for b in torch.unique(bin_ids):
        members = positions[bin_ids == b]
        if r == 1:
            keep.append(members[scores_t[members].argmax()].item())
        else:
            top = torch.topk(scores_t[members], min(r, len(members))).indices
            keep.extend(members[top].tolist())
    keep.sort()
    return [frame_indices[i] for i in keep], [scores[i] for i in keep]
