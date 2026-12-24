import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

from foundation.domain.errors import InvalidInput
from products.dataset_doctor.domain.checks import Learned, Lesson, Suspect, conclude, inspect, lesson, skipped
from products.dataset_doctor.domain.data import MAX_ROWS, Columns, Dataset, Format, dump, parse
from products.dataset_doctor.domain.findings import Finding, Kind, LabelCheck, Report
from products.dataset_doctor.domain.fixes import Fix, changes, cleaned, plan
from products.dataset_doctor.domain.opinion import Opinion, build_prompt, verify
from products.dataset_doctor.infrastructure import learner
from products.dataset_doctor.infrastructure.learner import ChildProcessLearner
from products.dataset_doctor.infrastructure.learning_child import WORD, learn, near_pairs, suspects
from products.dataset_doctor.module import load_sample
from tests.dataset_tickets import build

COLUMNS = Columns("text", "label")
SPLIT = Columns("text", "label", "split")


def make(*rows: tuple[str, ...], columns: Columns = COLUMNS) -> Dataset:
    names = ["text", "label", "split"]
    return Dataset([dict(zip(names, r, strict=False)) for r in rows], names, columns)


def examine(dataset: Dataset, threshold: float = 0.9) -> tuple[Report, list[Finding]]:
    basics = inspect(dataset)
    result = learn(asdict(lesson(basics, threshold)))
    learned = Learned(result["pairs"], result["pairs_left_out"], None, [Suspect(*s) for s in result["suspects"]],
                      LabelCheck(**result["label_check"]))
    return conclude(basics, learned)


def kinds(dataset: Dataset) -> set[Kind]:
    return {f.kind for f in conclude(inspect(dataset), skipped("not needed"))[1]}


def test_planted_problems_are_found() -> None:
    rows, planted = build(3)
    sample = load_sample()
    data = parse(sample.content, sample.form, sample.columns)
    assert data.rows == rows
    report, findings = examine(data)
    for kind in (Kind.LEAKAGE, Kind.DUPLICATE, Kind.MISSING):
        assert {i for f in findings if f.kind is kind for i in f.drop} == set(planted[kind])
    assert report.labels == {"billing": 139, "delivery": 87, "account": 85, "other": 4}
    assert report.splits == {"test": 61, "train": 254} and report.label_check.skipped_labels == ["other"]
    assert sum(f.kind is Kind.NEAR_DUPLICATE for f in findings) == 17
    assert not any(f.safe for f in findings if f.kind in (Kind.NEAR_DUPLICATE, Kind.LABEL_ERROR))


def test_most_wrong_labels_are_found_and_reports_are_right() -> None:
    """Run with -s to see the numbers that the documentation gives."""
    hits = planted_total = found_total = 0
    for seed in range(20, 32):
        rows, planted = build(seed)
        _, findings = examine(Dataset(rows, list(rows[0]), SPLIT))
        found = {f.rows[0] for f in findings if f.kind is Kind.LABEL_ERROR}
        hits += len(found & set(planted["label_error"]))
        planted_total += len(planted["label_error"])
        found_total += len(found)
    print(f"\n{hits} of {planted_total} planted errors found, {found_total - hits} wrong reports")
    assert hits >= 0.75 * planted_total and hits >= 0.95 * found_total


def test_leakage_keeps_the_test_copy() -> None:
    data = make(("Hello there!", "a", "train"), ("hello THERE", "a", "test"), ("bye", "b", "train"), columns=SPLIT)
    [leak] = [f for f in inspect(data).findings if f.kind is Kind.LEAKAGE]
    assert leak.drop == [0] and leak.safe


def test_conflicting_copies_are_never_fixed_automatically() -> None:
    [conflict] = inspect(make(("same", "a"), ("same", "b"))).findings
    assert conflict.kind is Kind.CONFLICT and not conflict.drop and not conflict.safe


def test_texts_of_symbols_are_not_merged() -> None:
    assert Kind.CONFLICT not in kinds(make((":)", "good"), (":(", "bad")))


def test_near_duplicates() -> None:
    text = "please help me to reset the password of my work account{} today"
    pairs, left_out, groups = near_pairs([text.format(""), text.format("s"), "a parcel is late"], 0.85)
    assert [(a, b) for a, b, _ in pairs] == [(0, 1)] and left_out == 0
    assert groups[0] == groups[1] != groups[2]
    assert near_pairs([], 0.9)[0] == near_pairs(["", ""], 0.9)[0] == []


def test_many_near_duplicates_are_cut() -> None:
    pairs, left_out, groups = near_pairs(["thank you for the help"] * 300, 0.9)
    assert len(pairs) == 2000 and left_out == 300 * 299 / 2 - 2000 and len(set(groups)) == 1


def test_labels_are_not_doubted_when_nothing_can_be_learned() -> None:
    assert "at least two labels" in suspects(["a b"] * 3, ["x", "y", "x"], [0, 1, 2])[1]["skipped"]
    words = [f"word{i}" for i in range(40)]
    found, info = suspects(words, ["x", "y"] * 20, list(range(40)))
    assert found == [] and "barely beats" in info["skipped"]
    assert "no words" in suspects(["!"] * 40, ["x", "y"] * 20, list(range(40)))[1]["skipped"]
    many = [str(i // 5) for i in range(255)]
    assert "up to 50 labels" in suspects(many, many, list(range(255)))[1]["skipped"]


def test_imbalance_and_different_splits() -> None:
    rows = [(f"text number {i}", "a" if i < 60 else "b", "train" if i < 40 else "test") for i in range(66)]
    assert {Kind.IMBALANCE, Kind.SPLIT_DRIFT} <= kinds(make(*rows, columns=SPLIT))
    assert kinds(make(("a", "x"), ("b", "x"))) == {Kind.IMBALANCE}
    assert kinds(make(("", "x"))) == {Kind.MISSING}


def test_columns_that_cannot_be_labels_or_splits_are_refused() -> None:
    with pytest.raises(InvalidInput, match="label column"):
        inspect(make(*((f"t{i}", f"l{i}") for i in range(501))))
    with pytest.raises(InvalidInput, match="split column"):
        inspect(make(*((f"t{i}", "l", f"s{i}") for i in range(21)), columns=SPLIT))


def test_dropping_wins_over_relabelling() -> None:
    data = make(("t", "a"), ("u", "a"), ("=1", "A"))
    fixes = plan([
        Fix(Kind.DUPLICATE, [0], {}), Fix(Kind.LABEL_ERROR, [], {0: "b", 1: "b"}),
        Fix(Kind.LABEL_SPELLING, [], {1: "c"}),
    ])
    assert [(r["text"], r["label"]) for r in cleaned(data, fixes)] == [("u", "b"), ("=1", "A")]
    assert changes(data, fixes) == [(0, "drop", "duplicate", "a", ""), (1, "relabel", "label_error", "a", "b")]
    assert data.rows[1]["label"] == "a"


def test_files_come_back_unchanged() -> None:
    text = 'text,label\n"a, ""b""\nc",x\n=1+1,y\n'
    data = parse(text, Format.CSV, COLUMNS)
    assert dump(data.rows, data.names, Format.CSV) == text
    lines = '{"text": "é\u2028", "label": 1, "extra": [1.5]}\n{"text": "b", "label": 0}\n'
    data = parse(lines, Format.JSONL, COLUMNS)
    assert dump(data.rows, data.names, Format.JSONL) == lines
    relabelled = cleaned(data, plan([Fix(Kind.LABEL_ERROR, [], {0: "0"})]))
    assert relabelled[0]["label"] == 0  # A number stays a number.


@pytest.mark.parametrize(("content", "form", "reason"), [
    ("", Format.CSV, "no data rows"),
    ("text,label\na,b,c\n", Format.CSV, "more fields"),
    ("text,label,label\na,b,c\n", Format.CSV, "same name"),
    ("x,y\n1,2\n", Format.CSV, "The file has: x, y"),
    ('text,label\n"a', Format.CSV, "could not be read"),
    ("{", Format.JSONL, "Line 1"),
    ("[1]", Format.JSONL, "not a JSON object"),
    ("text,label\n" + "a,b\n" * (MAX_ROWS + 1), Format.CSV, "more than 20,000"),
])
def test_unusable_files(content: str, form: Format, reason: str) -> None:
    with pytest.raises(InvalidInput, match=reason):
        parse(content, form, COLUMNS)


def test_a_column_has_one_job() -> None:
    with pytest.raises(InvalidInput, match="different columns"):
        parse("text\na\n", Format.CSV, Columns("text", "text"))


def test_a_second_opinion_is_blind_and_checked() -> None:
    def verdict(**answer: Any) -> str:
        opinion = Opinion(reason="r", **answer)
        return verify(opinion, "I was charged  twice", "delivery", "billing", ["billing", "delivery", "spam"]).verdict

    assert verdict(label="billing", quote="charged twice") == "agrees with the suggestion"
    assert verdict(label="delivery", quote="charged") == "agrees with the current label"
    assert verdict(label="spam", quote="charged") == "picks another label"
    assert verdict(label="unclear", quote="") == "unclear"
    for answer in ({"label": "billing", "quote": "paid 5 times"}, {"label": "billing", "quote": ""},
                   {"label": "billing", "quote": "harge"}, {"label": "other", "quote": "charged"}):
        assert verdict(**answer) == "rejected"
    prompt = build_prompt("text", ["b", "a"])
    assert "current" not in prompt and "suggest" not in prompt


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_the_learning_program_is_stopped_when_it_takes_too_long(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    small = Lesson(["a"], ["a"], ["x"], [0], 0.9)
    learned = await ChildProcessLearner().learn(small)
    assert learned.pairs_skipped is None and "two labels" in (learned.label_check.skipped or "")
    child = tmp_path / "child.py"
    monkeypatch.setattr(learner, "CHILD", child)
    child.write_text("import time; time.sleep(60)")
    assert "longer than 0.5 seconds" in ((await ChildProcessLearner(0.5).learn(small)).pairs_skipped or "")
    child.write_text("import sys; sys.exit(3)")
    assert "memory" in ((await ChildProcessLearner().learn(small)).pairs_skipped or "")
    child.write_text("raise ValueError('secret text')")
    with pytest.raises(RuntimeError, match=r"failed: ValueError$"):
        await ChildProcessLearner().learn(small)


def test_the_service_never_loads_scikit_learn() -> None:
    code = "import sys, entrypoints.api, entrypoints.worker; print({'sklearn', 'scipy'} & set(sys.modules))"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "set()"


def test_words_that_differ_only_in_marks_or_emoji_are_not_copies() -> None:
    """In Bengali, Hindi and Thai, vowels and tones are marks. Merging such texts would delete good rows."""
    for one, other in (("কলা", "কল"), ("की", "कि"), ("ปา", "ป่า"), ("nice 👍", "nice 👎")):
        assert Kind.DUPLICATE not in kinds(make((one, "a"), (other, "a"))), one
    assert WORD.findall("कितनी देर") == ["कितनी", "देर"]


def test_a_near_duplicate_of_a_test_row_removes_the_training_row() -> None:
    data = make(("a b c", "x", "train"), ("a b d", "x", "train"), ("a b d", "x", "test"), columns=SPLIT)
    findings = conclude(inspect(data), Learned(pairs=[(0, 1, 0.95)]))[1]
    [near] = [f for f in findings if f.kind is Kind.NEAR_DUPLICATE]
    assert near.rows == [0, 2] and near.drop == [0]  # Row 1 goes already, because its copy is in test.
