"""Helpers shared by the numbered scripts, so that every step reads, compares and names entries the same way."""

from __future__ import annotations

import random
import unicodedata
from pathlib import Path
from typing import Iterable, List, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from rapidfuzz.distance.JaroWinkler import normalized_similarity as jw_sim  # noqa: F401
from text_unidecode import unidecode

LEVEL_SEPARATOR = " | "
SUMMARY_SHEET = "Summary"
MAX_SHEET_NAME = 31


def normalize(text: str) -> str:
    """Return *text* NFKC-normalized, accent-stripped and lower-cased ('' for a missing value)."""
    if not isinstance(text, str):
        return ""
    return unidecode(unicodedata.normalize("NFKC", text)).lower()


def load_labels(path: str | Path) -> List[str]:
    """Return one label per taxonomy row: its non-empty levels joined with ' | '.

    02 and 03 embed and compare this same string, so every later step has to use it too.
    """
    df = pd.read_csv(path, sep=",", header=None, dtype=str, keep_default_na=False)
    return [LEVEL_SEPARATOR.join(c for c in row if c.strip()) for row in df.values.tolist()]


def find_subject(subject: str, labels: Sequence[str]) -> int | None:
    """Return the first entry whose label, or one of whose levels, is *subject*."""
    wanted = normalize(subject)
    levels = [[normalize(level) for level in label.split(LEVEL_SEPARATOR)] for label in labels]
    for idx, label in enumerate(labels):
        if normalize(label) == wanted:
            return idx
    return next((idx for idx, parts in enumerate(levels) if wanted in parts), None)


def unit_vectors(embeddings: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.clip(norms, a_min=1e-12, a_max=None)


def merge_probabilities(
    clf, label: str, embedding: np.ndarray, labels: Sequence[str], embeddings: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compare *label* with every entry of *labels* (unit embeddings): (probability, lexical, cosine)."""
    lexical = np.array([jw_sim(label, other) for other in labels], dtype=float)
    cosine = np.asarray(embeddings @ embedding, dtype=float)
    return clf.predict_proba(np.column_stack([lexical, cosine]))[:, 1], lexical, cosine


def sample_negative_pairs(n, positives, count, seed=42):
    """Return up to *count* random pairs (i < j) of entries that no merge pair links, in either direction."""
    excluded = {(min(i, j), max(i, j)) for i, j in positives}
    target = min(count, n * (n - 1) // 2 - len(excluded))
    rng = random.Random(seed)
    negatives = {}  # a dict keeps the drawing order, so a seed always gives the same list
    while len(negatives) < target:
        i, j = sorted(rng.sample(range(n), 2))
        if (i, j) not in excluded:
            negatives[(i, j)] = None
    return list(negatives)


def unique_name(name: str, used: Iterable[str]) -> str:
    """Return *name*, with ' (2)', ' (3)'... appended if it is already in *used*."""
    used = set(used)
    candidate, n = name, 2
    while candidate in used:
        candidate, n = f"{name} ({n})", n + 1
    return candidate


def sheet_name(title: str, used: Set[str]) -> str:
    """Return an Excel-compatible sheet name for *title* that is not in *used*, and record it there.

    Excel allows 31 characters and ignores case when it compares names. Two titles that become equal
    once shortened would otherwise be written over each other in one sheet.
    """
    base = "".join(c for c in title if c.isalnum() or c in " _")[:MAX_SHEET_NAME].strip() or "Sheet"
    taken = {name.lower() for name in used} | {SUMMARY_SHEET.lower()}
    candidate, n = base, 2
    while candidate.lower() in taken:
        suffix = f" {n}"
        candidate, n = base[: MAX_SHEET_NAME - len(suffix)].rstrip() + suffix, n + 1
    used.add(candidate)
    return candidate
