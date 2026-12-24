"""All checks. They only read the data, and propose a fix for each problem.

`inspect` compares exact texts. A model then learns from the texts (see `Lesson` and `Learned`), and `conclude`
puts both together."""

from __future__ import annotations

import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations

from foundation.domain.errors import InvalidInput

from .data import Dataset
from .findings import Finding, Kind, LabelCheck, Report

MAX_LABELS = 500
MAX_LABEL = 200
MAX_SPLITS = 20
NAMES_SHOWN = 6
NO_SPLIT = "(no split)"


@dataclass(frozen=True)
class Basics:
    dataset: Dataset
    texts: list[str]
    labels: list[str]  # in their usual spelling
    splits: list[str]
    usable: list[int]  # rows with a text and a label
    same: list[list[int]]  # usable rows with the same text
    findings: list[Finding]


@dataclass(frozen=True)
class Lesson:
    """What the model learns from. `groups` gives the position in `different` of each text."""

    different: list[str]
    texts: list[str]
    labels: list[str]
    groups: list[int]
    threshold: float


@dataclass(frozen=True)
class Suspect:
    position: int
    better: str
    better_share: float
    current_share: float


@dataclass(frozen=True)
class Learned:
    """Positions refer to the lesson. Pairs are the most similar first."""

    pairs: Sequence[tuple[int, int, float]] = ()
    pairs_left_out: int = 0
    pairs_skipped: str | None = None
    suspects: Sequence[Suspect] = ()
    label_check: LabelCheck = field(default_factory=LabelCheck)


def skipped(reason: str) -> Learned:
    return Learned(pairs_skipped=reason, label_check=LabelCheck(skipped=reason))


def plain(text: str) -> str:
    """Case and punctuation do not matter, unless the text has nothing else. Symbols such as emoji do. So do marks:
    in many scripts vowels are marks, and without them different words look the same."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    kept = "".join(c if c.isalnum() or unicodedata.category(c)[0] in "MS" else " " for c in folded)
    return " ".join(kept.split()) or text.strip()


def inspect(dataset: Dataset) -> Basics:
    columns = dataset.columns
    texts, raw, splits = (dataset.values(c) for c in (columns.text, columns.label, columns.split))
    _check_columns(columns.label, raw, columns.split, splits)
    usable = [i for i in range(len(texts)) if texts[i].strip() and raw[i].strip()]
    findings = _missing(texts, raw)
    labels, spelling = _spelling(raw, usable)
    groups: defaultdict[str, list[int]] = defaultdict(list)
    for i in usable:
        groups[plain(texts[i])].append(i)
    same = list(groups.values())
    findings += spelling
    for rows in same:
        if len(rows) > 1:
            findings += _copies(rows, labels, splits)
    return Basics(dataset, texts, labels, splits, usable, same, findings)


def _check_columns(label: str, labels: Sequence[str], split: str | None, splits: Sequence[str]) -> None:
    if len(set(labels)) > MAX_LABELS or max(map(len, labels)) > MAX_LABEL:
        raise InvalidInput(
            f"“{label}” does not look like a label column: it has {len(set(labels)):,} different values. "
            f"The limit is {MAX_LABELS} labels of up to {MAX_LABEL} characters."
        )
    if len(set(splits)) > MAX_SPLITS:
        raise InvalidInput(
            f"“{split}” does not look like a split column: it has {len(set(splits)):,} different values. "
            f"The limit is {MAX_SPLITS}."
        )


def _missing(texts: Sequence[str], labels: Sequence[str]) -> list[Finding]:
    return [
        Finding(Kind.MISSING, f"Row {i} has no {'label' if text.strip() else 'text'}.", [i], drop=[i], safe=True)
        for i, (text, label) in enumerate(zip(texts, labels, strict=True))
        if not text.strip() or not label.strip()
    ]


def _spelling(raw: Sequence[str], usable: Sequence[int]) -> tuple[list[str], list[Finding]]:
    """Labels in their most common spelling, and the rows that use another one."""
    spellings: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for i in usable:
        spellings[" ".join(raw[i].casefold().split())][raw[i]] += 1
    usual = {v: variants.most_common(1)[0][0] for variants in spellings.values() for v in variants}
    findings = []
    for variants in spellings.values():
        if len(variants) > 1:
            target = variants.most_common(1)[0][0]
            rows = [i for i in usable if raw[i] in variants and raw[i] != target]
            message = f"{_names([f'“{v}”' for v in variants])} look like one label. Use “{target}”."
            relabel = dict.fromkeys(rows, target)
            findings.append(Finding(Kind.LABEL_SPELLING, message, rows, relabel=relabel, safe=True))
    return [usual.get(v, v) for v in raw], findings


def _names(names: Sequence[str]) -> str:
    more = len(names) - NAMES_SHOWN
    return ", ".join(names[:NAMES_SHOWN]) + (f" and {more} more" if more > 0 else "")


def _copies(rows: list[int], labels: Sequence[str], splits: Sequence[str]) -> list[Finding]:
    findings = []
    found = sorted({labels[i] for i in rows})
    kept = splits[max(rows, key=lambda i: _rank(splits[i]))]
    inside, outside = [i for i in rows if splits[i] == kept], [i for i in rows if splits[i] != kept]
    if len(found) > 1:
        message = f"{len(rows)} copies carry {len(found)} labels: {_names(found)}. Decide which is right."
        findings.append(Finding(Kind.CONFLICT, message, rows))
    if outside:
        others = _names(sorted({splits[i] or NO_SPLIT for i in outside}))
        name = kept or NO_SPLIT
        message = f"The same text is in {name} and {others}. Keep the {name} copy."
        findings.append(Finding(Kind.LEAKAGE, message, rows, drop=outside, safe=True))
    if len(inside) > 1 and len(found) == 1:
        message = f"{len(inside)} copies of the same text. Keep the first."
        findings.append(Finding(Kind.DUPLICATE, message, inside, drop=inside[1:], safe=True))
    return findings


def _rank(split: str) -> int:
    """The copy that measures quality stays: test, then validation, then the rest."""
    name = split.strip().lower()
    return 2 if name.startswith("test") else 1 if name.startswith(("val", "dev", "eval")) else 0


def lesson(basics: Basics, threshold: float) -> Lesson:
    group = {i: n for n, rows in enumerate(basics.same) for i in rows}
    return Lesson(
        different=[plain(basics.texts[rows[0]]) for rows in basics.same],
        texts=[basics.texts[i] for i in basics.usable],
        labels=[basics.labels[i] for i in basics.usable],
        groups=[group[i] for i in basics.usable],
        threshold=threshold,
    )


def conclude(basics: Basics, learned: Learned) -> tuple[Report, list[Finding]]:
    counts = Counter(basics.labels[i] for i in basics.usable)
    splits: dict[str, Counter[str]] = {}
    if basics.dataset.columns.split is not None:
        for i in basics.usable:
            splits.setdefault(basics.splits[i], Counter())[basics.labels[i]] += 1
    findings = [
        *basics.findings,
        *(_near(basics, *pair) for pair in learned.pairs),
        *(_suspect(basics, suspect) for suspect in learned.suspects),
        *_imbalance(counts),
        *_drift(splits),
    ]
    report = Report(
        labels=dict(counts.most_common()), splits={name: splits[name].total() for name in sorted(splits)},
        label_check=learned.label_check, near_duplicates_left_out=learned.pairs_left_out,
        near_duplicates_skipped=learned.pairs_skipped,
    )
    return report, findings


def _near(basics: Basics, first: int, second: int, similarity: float) -> Finding:
    """Never accepted by default: “order 12” and “order 13” can both be real."""
    labels, splits = basics.labels, basics.splits
    a, b = basics.same[first], basics.same[second]
    # The copies that stay when a leak is fixed. Dropping another copy would change nothing.
    i, j = (max(rows, key=lambda x: _rank(splits[x])) for rows in (a, b))
    message = f"{similarity:.0%} similar."
    if {splits[x] for x in a} != {splits[x] for x in b}:
        message += " They are in different splits."
    if labels[i] != labels[j]:
        message += f" Labels differ: {labels[i]} and {labels[j]}."
    drop = j if _rank(splits[j]) <= _rank(splits[i]) else i
    return Finding(Kind.NEAR_DUPLICATE, message, [i, j], drop=[drop], score=similarity)


def _suspect(basics: Basics, suspect: Suspect) -> Finding:
    i = basics.usable[suspect.position]
    current = basics.labels[i]
    message = (
        f"Labelled {current} ({suspect.current_share:.0%}), but reads like {suspect.better} "
        f"({suspect.better_share:.0%})."
    )
    return Finding(
        Kind.LABEL_ERROR, message, [i], relabel={i: suspect.better},
        score=suspect.better_share - suspect.current_share, current=current, suggested=suspect.better,
    )


def _imbalance(counts: Counter[str]) -> list[Finding]:
    if len(counts) == 1:
        return [Finding(Kind.IMBALANCE, "Every row has the same label, so there is nothing to learn.")]
    if not counts:
        return []
    ordered = counts.most_common()
    (big, most), (small, least) = ordered[0], ordered[-1]
    if most / least < 5:
        return []
    message = (
        f"{big} has {most} rows and {small} has {least} ({most / least:.0f} to 1). Collect more {small}, use class "
        "weights, and report recall for each label instead of accuracy."
    )
    return [Finding(Kind.IMBALANCE, message)]


def _drift(splits: Mapping[str, Counter[str]]) -> list[Finding]:
    findings = []
    for a, b in combinations(sorted(splits), 2):
        total_a, total_b = splits[a].total(), splits[b].total()
        labels = splits[a].keys() | splits[b].keys()
        gap = sum(abs(splits[a][x] / total_a - splits[b][x] / total_b) for x in labels) / 2
        if gap > 0.15 and min(total_a, total_b) >= 20:
            message = (
                f"{a or NO_SPLIT} and {b or NO_SPLIT} differ on {gap:.0%} of their label mix. "
                "Split again, with the same mix in each part."
            )
            findings.append(Finding(Kind.SPLIT_DRIFT, message))
    return findings
