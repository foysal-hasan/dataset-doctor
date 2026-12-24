"""Runs the learning program in a child process with limits on time and memory."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from pathlib import Path

from foundation.infrastructure.children import run_child
from products.dataset_doctor.domain.checks import Learned, Lesson, Suspect, skipped
from products.dataset_doctor.domain.findings import LabelCheck

CHILD = Path(__file__).with_name("learning_child.py")
SECONDS = 240
MEMORY_MB = 1000  # as in the program
NO_MEMORY = 3  # as in the program
ONE_THREAD = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}


class ChildProcessLearner:
    def __init__(self, seconds: float = SECONDS):
        self._seconds = seconds

    async def learn(self, lesson: Lesson) -> Learned:
        if not lesson.texts:
            return skipped("there are no rows with a text and a label")
        data = await asyncio.to_thread(lambda: json.dumps(asdict(lesson)).encode())
        ended = await run_child(CHILD, data=data, seconds=self._seconds, memory_mb=MEMORY_MB, env=ONE_THREAD)
        if ended.code is None:
            return skipped(f"it took longer than {self._seconds:g} seconds. Check a sample")
        if ended.killed or ended.code == NO_MEMORY:
            return skipped("it needed too much memory. Check a sample")
        if ended.code:
            # Only the type of the error: its message can contain the customer's text.
            kind = ended.errors.decode(errors="replace").strip().rpartition("\n")[2].partition(":")[0]
            raise RuntimeError(f"The learning program failed: {kind}")
        result = json.loads(ended.output)
        return Learned(
            pairs=[(a, b, similarity) for a, b, similarity in result["pairs"]],
            pairs_left_out=result["pairs_left_out"],
            suspects=[Suspect(*s) for s in result["suspects"]],
            label_check=LabelCheck(**result["label_check"]),
        )
