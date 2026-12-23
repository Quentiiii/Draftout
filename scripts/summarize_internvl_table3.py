"""Validate both InternVL runs and write Table 3 with unrounded GRPO deltas.

Usage: python scripts/summarize_internvl_table3.py ROOT
Reads ROOT/{grpo,draftout}/evaluation/{emoset,emotion6,emo8,abstract}/.
"""

import argparse
import csv
import io
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import fmean

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from emotion_eval.abstract_data import ABSTRACT_LABELS, ANNOTATION_LABELS  # noqa: E402
from emotion_eval.data import LABELS  # noqa: E402
from emotion_eval.metrics import parse_boxed_prediction  # noqa: E402

REFERENCE = PROJECT / "outputs/emoset_draft_grpo_2b_module2/evaluation/step2000_greedy"
DATASETS = {"EmoSet": 17716, "Emotion6": 1980, "Emo8": 8930, "Abstract": 280}
METHODS = ("GRPO", "Draftout")
MODEL = "InternVL3.5-2B-Instruct"


def records(folder: Path):
    path = folder / "predictions.jsonl"
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            if row["dataset"] != folder.name:
                raise ValueError(f"{path}:{number}: wrong dataset")
            yield row


def reference(dataset: str, count: int) -> dict:
    """Read only IDs, image paths and annotations from the previous test run."""
    expected = {}
    fields = ("image_path", "label")
    if dataset == "abstract":
        fields += ("votes", "ground_truth_candidates")
    for row in records(REFERENCE / dataset):
        key = row["sample_id"]
        if key in expected:
            raise ValueError(f"{dataset}: duplicate reference ID {key}")
        expected[key] = {field: row[field] for field in fields}
    if len(expected) != count:
        raise ValueError(f"{dataset}: expected {count} reference images, found {len(expected)}")
    return expected


def validate(folder: Path, expected: dict) -> tuple[float, float]:
    """Reparse answers, resolve Abstract votes and independently count TP, support and predictions."""
    dataset = folder.name
    labels = ABSTRACT_LABELS if dataset == "abstract" else LABELS[dataset]
    config = folder / "config.json"
    if config.exists() and json.loads(config.read_text(encoding="utf-8")).get("do_sample", False) is not False:
        raise ValueError(f"{folder}: expected greedy decoding")
    remaining = expected.copy()
    support, predicted, tp = Counter(), Counter(), Counter()
    ties = 0
    for row in records(folder):
        key = row["sample_id"]
        truth = remaining.pop(key, None)
        if truth is None:
            raise ValueError(f"{folder}: duplicate or unknown sample {key}")
        for field, value in truth.items():
            if row[field] != value:
                raise ValueError(f"{folder}: {key}: {field} differs from reference")
        if not isinstance(row["raw_output"], str):
            raise ValueError(f"{folder}: {key}: expected text in raw_output")
        pred = parse_boxed_prediction(row["raw_output"], labels)
        gold = row["label"]
        if row["prediction"] != pred or row["correct"] is not (None if gold is None else pred == gold):
            raise ValueError(f"{folder}: {key}: prediction or correctness disagrees with raw output")
        if dataset == "abstract":
            votes = row["votes"]
            maximum = max(votes.values())
            winners = [label for label in ANNOTATION_LABELS if votes[label] == maximum]
            if row["ground_truth_candidates"] != winners:
                raise ValueError(f"{folder}: {key}: candidates disagree with CSV vote order")
            ties += len(winners) > 1
            gold = winners[0]
        if gold not in labels:
            raise ValueError(f"{folder}: {key}: invalid label {gold!r}")
        support[gold] += 1
        predicted[pred] += 1
        tp[gold] += pred == gold
    if remaining:
        raise ValueError(f"{folder}: {len(remaining)} missing samples, including {next(iter(remaining))}")

    accuracy = sum(tp.values()) / len(expected)
    macro_f1 = fmean(2 * tp[c] / (support[c] + predicted[c]) if support[c] + predicted[c] else 0 for c in labels)
    checks = {
        "dataset": dataset,
        "num_samples": len(expected),
        "num_correct": sum(tp.values()),
        "num_invalid": predicted[None],
        "accuracy": accuracy,
        "macro_f1": macro_f1,
    }
    if dataset == "abstract":
        if ties != 51:
            raise ValueError(f"{folder}: expected 51 ties, found {ties}")
        checks.update(tie_policy="first-column", num_tied_max_samples=ties)
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    for field, expected_value in checks.items():
        actual = metrics[field]
        if isinstance(expected_value, float) and math.isclose(actual, expected_value, rel_tol=0, abs_tol=1e-12):
            continue
        if actual != expected_value:
            raise ValueError(f"{folder}: {field} is {actual!r}, recomputed {expected_value!r}")
    return accuracy * 100, macro_f1 * 100


def with_arrow(value: float, delta: float) -> str:
    arrow = "↑" if delta > 0 else "↓"
    return f"{value:.2f} {arrow}{abs(delta):.2f}" if round(delta, 2) else f"{value:.2f}"


def summarize(root: Path) -> None:
    scores = {method: [] for method in METHODS}
    for display, count in DATASETS.items():
        dataset = display.lower()
        expected = reference(dataset, count)
        for method, row in scores.items():
            row.extend(validate(root / method.lower() / "evaluation" / dataset, expected))

    columns = [f"{name} {metric}" for name in (*DATASETS, "Average") for metric in ("ACC", "F1")]
    fields = [column.lower().replace(" ", "_") for column in columns]
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(["model", "G", "method", *fields, *(f"{field}_delta_pp" for field in fields)])
    lines = [
        f"# Table 3. {MODEL} (G = 4)",
        "",
        "| Method | " + " | ".join(columns) + " |",
        "|:---|" + "---:|" * len(columns),
    ]
    for row in scores.values():
        row.extend((fmean(row[::2]), fmean(row[1::2])))
    for method, row in scores.items():
        deltas = [value - base for value, base in zip(row, scores["GRPO"], strict=True)]
        writer.writerow([MODEL, 4, method, *(f"{x:.2f}" for x in (*row, *deltas))])
        cells = [with_arrow(value, delta) for value, delta in zip(row, deltas, strict=True)]
        lines.append(f"| {method} | " + " | ".join(cells) + " |")
    lines.extend([
        "",
        "ACC and macro-F1 are percentages. Arrows give changes from GRPO in percentage points.",
        "Averages weight all four datasets equally. Differences and averages use unrounded scores.",
        "Abstract includes all 280 images. The first maximum in CSV order resolves 51 ties.",
        "",
    ])
    markdown = "\n".join(lines)
    for suffix, content in (("csv", buf.getvalue()), ("md", markdown)):
        path = root / f"table3.{suffix}"
        temp = path.with_suffix(f".{suffix}.tmp")
        temp.write_text(content, encoding="utf-8")
        temp.replace(path)
    print(markdown)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    summarize(parser.parse_args().root)
