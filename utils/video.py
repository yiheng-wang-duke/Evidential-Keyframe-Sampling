import os

os.environ.setdefault("DECORD_EOF_RETRY_MAX", "40960")

import decord
import numpy as np
from PIL import Image


def uniform_sample(video_path, sample_fps=1, max_num_frames=None):
    """Uniformly sample frames from a video with decord.

    Returns:
        (frames, indices): list of PIL Images and the corresponding frame numbers
        in the original video. Both are empty lists if the video cannot be decoded.
    """
    decord.bridge.set_bridge("torch")
    try:
        vr = decord.VideoReader(video_path)
        total_frames = len(vr)
        video_fps = vr.get_avg_fps()

        step = max(int(round(video_fps / sample_fps)), 1)
        indices = np.arange(0, total_frames, step)
        if max_num_frames is not None and len(indices) > max_num_frames:
            indices = np.linspace(0, indices[-1], max_num_frames, dtype=int)

        indices = indices.astype(int)
        frames = vr.get_batch(indices.tolist()).numpy()
        return [Image.fromarray(f) for f in frames], indices.tolist()
    except Exception as e:
        print(f"Decord failed for {video_path}: {e}")
        return [], []
