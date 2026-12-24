"""Applies the accepted findings. Dropping a row wins over changing its label."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from .data import Dataset, Values
from .findings import Kind


@dataclass(frozen=True)
class Fix:
    """The part of an accepted finding that changes data."""

    kind: Kind
    drop: Sequence[int]
    relabel: Mapping[int, str]


@dataclass(frozen=True)
class Plan:
    drop: Mapping[int, Kind]
    relabel: Mapping[int, tuple[str, Kind]]


def plan(fixes: Iterable[Fix]) -> Plan:
    drop: dict[int, Kind] = {}
    relabel: dict[int, tuple[str, Kind]] = {}
    for fix in fixes:
        for i in fix.drop:
            drop.setdefault(i, fix.kind)
        for i, label in fix.relabel.items():
            # A corrected label outranks a corrected spelling.
            if i not in relabel or fix.kind is Kind.LABEL_ERROR:
                relabel[i] = (label, fix.kind)
    return Plan(drop, {i: change for i, change in relabel.items() if i not in drop})


def cleaned(dataset: Dataset, plan: Plan) -> list[Values]:
    column = dataset.columns.label
    # In JSONL a label can be a number, and it must stay one.
    original = {str(v): v for row in reversed(dataset.rows) if (v := row.get(column)) is not None}
    rows = []
    for i, row in enumerate(dataset.rows):
        if i in plan.relabel:
            label = plan.relabel[i][0]
            row = {**row, column: original.get(label, label)}
        if i not in plan.drop:
            rows.append(row)
    return rows


def changes(dataset: Dataset, plan: Plan) -> list[tuple[int, str, str, str, str]]:
    """Row, action, reason, old label and new label."""
    labels = dataset.values(dataset.columns.label)
    dropped = [(i, "drop", kind.value, labels[i], "") for i, kind in plan.drop.items()]
    changed = [(i, "relabel", kind.value, labels[i], new) for i, (new, kind) in plan.relabel.items()]
    return sorted(dropped + changed)
