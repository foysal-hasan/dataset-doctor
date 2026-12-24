"""Runs as a separate program: reads a lesson as JSON from standard input and writes what it learned.

It imports nothing from this service, so scikit-learn is never loaded into the API or the worker, and a lesson
that takes too long or too much memory can be stopped."""

from __future__ import annotations

import json
import re
import resource
import sys
import unicodedata
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

MEMORY = 1024 * 1024 * 1024
NO_MEMORY = 3  # exit code
BLOCK = 256
MAX_PAIRS = 2000
MAX_LETTER_FEATURES = 200_000
MAX_WEIGHTS = 500_000  # words x labels: this decides how much memory the model needs
MAX_LABELS = 50
FOLDS = 5
# Python's \w leaves out marks, which are the vowels of many scripts.
MARKS = "".join(c for c in map(chr, range(sys.maxunicode + 1)) if unicodedata.category(c)[0] == "M")
WORD = re.compile(rf"[\w{MARKS}]+")
type Pair = tuple[int, int, float]


def near_pairs(texts: Sequence[str], threshold: float) -> tuple[list[Pair], int, np.ndarray]:
    """The most similar pairs, how many more there are, and for each text the number of its group.
    Texts that are connected through similar pairs form a group."""
    groups = np.arange(len(texts))
    vectorizer = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, dtype=np.float32, max_features=MAX_LETTER_FEATURES
    )
    try:
        x = vectorizer.fit_transform(texts).tocsr()
    except ValueError:  # No text is long enough.
        return [], 0, groups
    found, total = np.empty((0, 3)), 0
    for start in range(0, len(texts), BLOCK):
        block = (x[start : start + BLOCK] @ x.T).tocoo()
        a, b = block.row + start, block.col
        similar = (block.data >= threshold - 1e-6) & (a < b)
        a, b, similarity = a[similar], b[similar], np.minimum(block.data[similar].astype(float), 1).round(3)
        if not len(a):
            continue
        total += len(a)
        groups = _join(groups, a, b)
        better = similarity > found[-1, 2] if len(found) == MAX_PAIRS else slice(None)
        found = np.vstack([found, np.column_stack([a, b, similarity])[better]])
        found = found[np.lexsort((found[:, 1], found[:, 0], -found[:, 2]))][:MAX_PAIRS]
    return [(int(a), int(b), float(s)) for a, b, s in found], total - len(found), groups


def _join(groups: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    size = len(groups)
    left, right = groups[a], groups[b]
    _, joined = connected_components(coo_array((np.ones(len(left)), (left, right)), shape=(size, size)), directed=False)
    return joined[groups]


def suspects(
    texts: Sequence[str], labels: Sequence[str], groups: Sequence[int]
) -> tuple[list[tuple[int, str, float, float]], dict[str, Any]]:
    """Rows whose label a model doubts that never saw them.

    A row is suspect when the model prefers another label at least as confidently as it does, on average, for
    rows that carry that label. Similar texts share a fold, so a copy cannot vouch for its own label.
    """
    distinct = Counter(label for label, _ in set(zip(labels, groups, strict=True)))
    usable = sorted(label for label, n in distinct.items() if n >= FOLDS)
    keep = [i for i, label in enumerate(labels) if distinct[label] >= FOLDS]
    info: dict[str, Any] = {"checked": len(keep), "skipped_labels": sorted(distinct.keys() - set(usable))}
    if len(usable) < 2:
        return [], info | {"checked": 0, "skipped": "it needs at least two labels with five different texts each"}
    if len(usable) > MAX_LABELS:
        return [], info | {"checked": 0, "skipped": f"it works for up to {MAX_LABELS} labels"}
    x, group = np.array([texts[i] for i in keep], dtype=object), np.array([groups[i] for i in keep])
    given = np.searchsorted(usable, [labels[i] for i in keep])
    try:
        shares = _predict(x, given, group, len(usable))
    except ValueError:
        return [], info | {"checked": 0, "skipped": "the texts contain no words to learn from"}
    best = shares.argmax(1)
    accuracy, baseline = float((best == given).mean()), float(np.bincount(given).max() / len(given))
    info |= {"accuracy": accuracy, "baseline": baseline}
    if accuracy < baseline + 0.05:
        reason = "the model barely beats guessing the largest label, so its doubts mean nothing"
        return [], info | {"skipped": reason}
    rows = np.arange(len(given))
    usual = np.array([shares[given == c, c].mean() for c in range(len(usable))])
    # A share of 0 means that the row's own label was not among the rows the model learned from.
    doubtful = (best != given) & (shares[rows, best] >= usual[best]) & (shares[rows, given] > 0)
    found = [(keep[i], usable[best[i]], float(shares[i, best[i]]), float(shares[i, given[i]]))
             for i in np.flatnonzero(doubtful)]
    return sorted(found, key=lambda f: f[3] - f[2]), info


def _predict(x: np.ndarray, given: np.ndarray, groups: np.ndarray, labels: int) -> np.ndarray:
    """For each row, the model's share for every label. Each row is predicted from the other folds."""
    shares = np.zeros((len(x), labels))
    for train, test in StratifiedGroupKFold(FOLDS, shuffle=True, random_state=0).split(x, given, groups):
        if len(set(given[train])) < 2:
            continue
        model = make_pipeline(
            TfidfVectorizer(
                ngram_range=(1, 2), sublinear_tf=True, tokenizer=WORD.findall, token_pattern=None,
                max_features=MAX_WEIGHTS // labels,
            ),
            LogisticRegression(alpha=0.1, max_iter=1000, class_weight="balanced"),
        )
        model.fit(x[train], given[train])
        shares[np.ix_(test, model.classes_)] = model.predict_proba(x[test])
    return shares


def learn(lesson: dict[str, Any]) -> dict[str, Any]:
    pairs, left_out, groups = near_pairs(lesson["different"], lesson["threshold"])
    found, label_check = suspects(lesson["texts"], lesson["labels"], [int(groups[g]) for g in lesson["groups"]])
    return {"pairs": pairs, "pairs_left_out": left_out, "suspects": found, "label_check": label_check}


def main() -> None:
    if sys.platform == "linux":  # macOS does not support this limit.
        resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))
    try:
        result = learn(json.load(sys.stdin))
    except MemoryError:
        sys.exit(NO_MEMORY)
    json.dump(result, sys.stdout)


if __name__ == "__main__":
    main()
