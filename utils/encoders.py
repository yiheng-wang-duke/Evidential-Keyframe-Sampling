"""Frozen image-text encoders supported by the frame selector."""

EMBED_MODEL_CONFIGS = {
    "clip": {"model_name": "openai/clip-vit-large-patch14", "dim": 768},
    "siglip": {"model_name": "google/siglip-large-patch16-384", "dim": 1024},
    "siglip2": {"model_name": "google/siglip2-large-patch16-512", "dim": 1024},
}


def text_processor_kwargs(embed_model: str) -> dict:
    """SigLIP / SigLIP2 text towers are trained with fixed-length (64) padded inputs."""
    if embed_model in ("siglip", "siglip2"):
        return dict(truncation=True, max_length=64, padding="max_length")
    return dict(padding=True, truncation=True)
