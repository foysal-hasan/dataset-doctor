"""Reads labelled text and writes it back without changing anything else."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import islice
from typing import Any

from foundation.domain.errors import InvalidInput
from foundation.domain.files import json_object, text_lines

MAX_ROWS = 20_000
type Values = dict[str, Any]


class Format(StrEnum):
    CSV = "csv"
    JSONL = "jsonl"

    @classmethod
    def of(cls, file_name: str) -> Format:
        return cls.JSONL if file_name.lower().endswith((".jsonl", ".ndjson")) else cls.CSV


@dataclass(frozen=True)
class Columns:
    text: str
    label: str
    split: str | None = None


@dataclass(frozen=True)
class Dataset:
    """Row numbers everywhere are positions in `rows`, starting at 0."""

    rows: Sequence[Values]
    names: Sequence[str]
    columns: Columns

    def values(self, column: str | None) -> list[str]:
        return ["" if column is None or (v := row.get(column)) is None else str(v) for row in self.rows]


def parse(content: str, form: Format, columns: Columns) -> Dataset:
    rows, names = _read_jsonl(content) if form is Format.JSONL else _read_csv(content)
    if not rows:
        raise InvalidInput("The file has no data rows.")
    if len(rows) > MAX_ROWS:
        raise InvalidInput(f"The file has more than {MAX_ROWS:,} rows. Check a sample.")
    if columns.split is None and "split" in names:
        columns = Columns(columns.text, columns.label, "split")
    used = [c for c in (columns.text, columns.label, columns.split) if c is not None]
    for column in used:
        if column not in names:
            raise InvalidInput(f"There is no column “{column}”. The file has: {', '.join(names[:20])[:500]}.")
    if len(set(used)) < len(used):
        raise InvalidInput("The text, the label and the split must be different columns.")
    return Dataset(rows, names, columns)


def _read_jsonl(content: str) -> tuple[list[Values], list[str]]:
    rows = []
    for n, line in islice(text_lines(content), MAX_ROWS + 1):
        try:
            rows.append(json_object(line))
        except ValueError as e:
            raise InvalidInput(f"Line {n} cannot be used: {e}.") from e
    return rows, list(dict.fromkeys(name for row in rows for name in row))


def _read_csv(content: str) -> tuple[list[Values], list[str]]:
    reader = csv.DictReader(io.StringIO(content, newline=""), strict=True)
    try:
        names = list(reader.fieldnames or [])
        rows = list(islice(reader, MAX_ROWS + 1))
    except csv.Error as e:
        raise InvalidInput(f"The CSV could not be read: {e}.") from e
    if len(set(names)) < len(names):
        raise InvalidInput("Two columns have the same name. Rename one of them.")
    for n, row in enumerate(rows, 1):
        if None in row:
            raise InvalidInput(f"Data row {n} has more fields than the header. Check the quotes.")
    return rows, names


def dump(rows: Iterable[Values], names: Sequence[str], form: Format) -> str:
    """Cells stay exactly as they were, because they train a model."""
    if form is Format.JSONL:
        return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, names, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()
