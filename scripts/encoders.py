"""Text encoders, all with the `encode(texts)` interface of SentenceTransformer."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from common import normalize

HASHING = "hashing"


class HashingEncoder:
    """Deterministic encoder that needs no model: hashed groups of 3 to 5 letters.

    It sees spelling, not meaning: "frein" is close to "freinage", not to "arrêt". It is meant for
    trying the pipeline, for tests, and for machines without access to a model.
    """

    def __init__(self, dimension: int = 2048):
        self._vectorizer = HashingVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), n_features=dimension, preprocessor=normalize, dtype=np.float32
        )

    def encode(self, texts: Sequence[str], **_ignored) -> np.ndarray:
        return self._vectorizer.transform(texts).toarray()


def load_encoder(name: str):
    """Return the hashing encoder, or the SentenceTransformer model called *name*."""
    if name == HASHING:
        return HashingEncoder()
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)
