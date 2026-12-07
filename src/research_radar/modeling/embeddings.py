"""Explicit CPU embedding generation; importing this module loads no model."""

import os
from pathlib import Path

import numpy as np

from research_radar.config import Settings


class EmbeddingError(RuntimeError):
    """Embedding dependencies, weights, or inference are unavailable."""


def encode_abstracts(abstracts: list[str], settings: Settings) -> np.ndarray:
    """Encode nonempty abstracts with a revision-pinned pretrained transformer."""
    if not abstracts or any(not text.strip() for text in abstracts):
        raise ValueError("Embeddings require nonempty abstracts.")
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(
            settings.model,
            revision=settings.revision,
            device="cpu",
            cache_folder=str(Path(os.getenv("HF_HOME", ".cache/huggingface"))),
            trust_remote_code=False,
        )
        model.max_seq_length = 256
        embeddings = np.asarray(
            model.encode(
                abstracts,
                batch_size=16,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )
        if (
            embeddings.ndim != 2
            or embeddings.shape[0] != len(abstracts)
            or embeddings.shape[1] == 0
            or not np.isfinite(embeddings).all()
        ):
            raise ValueError("Model returned invalid embedding vectors.")
        return embeddings
    except Exception as exc:
        raise EmbeddingError(
            "Embedding generation failed. Install the ml extra, check the model "
            "ID/revision, and allow the first model download. Details: " + str(exc)
        ) from exc
