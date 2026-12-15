"""TruthLens AI: multimodal misinformation, out-of-context and deepfake verification."""

__version__ = "0.1.0"

VERDICTS = ("Supported", "Contradicted", "Misleading", "Insufficient Evidence")


def verify(text, image=None, video=None, **kwargs):
    """Convenience entry point. Builds a pipeline from the default config on first use."""
    from .pipeline import get_default_pipeline

    return get_default_pipeline().verify(text, image=image, video=video, **kwargs)
