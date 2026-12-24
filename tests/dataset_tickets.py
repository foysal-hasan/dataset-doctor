"""Invented support tickets with planted problems, whose row numbers are known."""

import random
from typing import Any

PARTS = {
    "billing": (
        ["I was charged twice for", "The invoice is wrong for", "Please send a receipt for",
         "My card was declined paying for", "I need a refund for"],
        ["my subscription", "the annual plan", "last month's payment", "the extra seats", "order {n}"],
    ),
    "delivery": (
        ["The courier never arrived with", "Tracking has not moved for", "The parcel was damaged:",
         "It was shipped to the wrong address:", "When will you ship"],
        ["my package", "the blue lamp", "two boxes", "the replacement part", "parcel {n}"],
    ),
    "account": (
        ["I cannot log in to", "The password reset email is missing for", "Please delete",
         "Two-step sign-in is locked on", "Change the email address on"],
        ["my account", "our team login", "my profile", "the admin user", "user {n}"],
    ),
}
TAILS = ["Please help.", "This is urgent.", "Thanks in advance.", "It happened this morning.", "Any update?",
         "I already tried twice.", "Kind regards.", ""]
OTHER = ("I love the new design", "Can you sponsor our school fair?", "Do you have open jobs?",
         "What are your opening hours?")


def build(seed: int) -> tuple[list[dict[str, Any]], dict[str, list[int]]]:
    """The rows, and the planted rows for each kind of problem."""
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    seen = set()
    for label, count in (("billing", 130), ("delivery", 90), ("account", 80)):
        made = 0
        while made < count:
            start, end = rng.choice(PARTS[label][0]), rng.choice(PARTS[label][1]).format(n=rng.randint(1000, 9999))
            text = f"{start} {end}. {rng.choice(TAILS)}".strip()
            if text not in seen:
                seen.add(text)
                made += 1
                rows.append({"text": text, "label": label})
    rows += [{"text": text, "label": "other"} for text in OTHER]
    rng.shuffle(rows)
    for i, row in enumerate(rows):
        row["split"] = "test" if i % 5 == 0 else "train"
    planted = {"label_error": sorted(rng.sample([i for i, r in enumerate(rows) if r["label"] != "other"], 12))}
    for i in planted["label_error"]:
        rows[i]["label"] = rng.choice([x for x in PARTS if x != rows[i]["label"]])
    clean = [i for i in range(len(rows)) if i not in planted["label_error"]]
    test, train = ([i for i in clean if rows[i]["split"] == name] for name in ("test", "train"))
    planted["leakage"] = list(range(len(rows), len(rows) + 5))
    rows += [{**rows[i], "text": rows[i]["text"].upper(), "split": "train"} for i in test[:5]]
    planted["duplicate"] = list(range(len(rows), len(rows) + 6))
    rows += [dict(rows[i]) for i in train[:6]]
    for i in train[10:14]:
        rows[i]["label"] = rows[i]["label"].title()
    planted["missing"] = [len(rows)]
    rows.append({"text": "", "label": "billing", "split": "train"})
    return rows, planted
