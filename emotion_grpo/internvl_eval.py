"""Resumable greedy InternVL evaluation with the same test protocol as Qwen."""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

from emotion_eval.abstract_data import ABSTRACT_LABELS, ANNOTATION_LABELS, load_abstract
from emotion_eval.abstract_infer import annotation_record, read_saved, score_records, scoring_rows
from emotion_eval.data import LABELS, load_emo8, load_emoset, load_emotion6
from emotion_eval.infer import DEFAULT_DATA, data_fingerprint, read_predictions, write_json
from emotion_eval.metrics import classification_metrics, parse_angles_response, parse_boxed_prediction
from emotion_eval.prompts import EMOTION_ANALYSIS_DRAFT_PROMPT, GRPO_PROMPT

DATASETS = {
    "emoset": (load_emoset, "EMOSET", "official_test", 17716),
    "emotion6": (load_emotion6, "Emotion6", "all_images_no_official_test_split", 1980),
    "emo8": (load_emo8, "EMO8", "all_train_val_test_as_test", 8930),
    "abstract": (load_abstract, "Abstract", "all_local_images", 280),
}
PROMPTS = {"grpo": GRPO_PROMPT, "draftout": EMOTION_ANALYSIS_DRAFT_PROMPT}


def _resume(directory: Path, samples: list, config: dict) -> list[dict]:
    """Verify the run and repair a truncated final JSONL line with the shared readers."""
    abstract = config["dataset"] == "abstract"
    if abstract:
        digest = hashlib.sha256()
        for sample in samples:
            digest.update(json.dumps(annotation_record(sample), sort_keys=True).encode())
            digest.update(hashlib.sha256(sample.image_path.read_bytes()).digest())
        config.update(
            images_and_votes_sha256=digest.hexdigest(),
            annotation_column_order=list(ANNOTATION_LABELS),
            tie_policy="first-column",
        )
    else:
        config["samples_sha256"] = data_fingerprint(samples)
    directory.mkdir(parents=True, exist_ok=True)
    settings = directory / "config.json"
    path = directory / "predictions.jsonl"
    if settings.exists():
        previous = json.loads(settings.read_text(encoding="utf-8"))
        if config != previous:
            changed = sorted(k for k in config.keys() | previous.keys() if config.get(k) != previous.get(k))
            raise ValueError(f"Cannot resume {directory} with changed settings: {changed}")
    elif path.exists():
        raise ValueError(f"Missing {settings} for saved predictions")
    else:
        write_json(settings, config)
    if abstract:
        return read_saved(path, samples)
    return read_predictions(path, samples, LABELS[config["dataset"]], prediction_parser=parse_boxed_prediction)


def _record(sample, raw: str, method: str, labels: tuple[str, ...]) -> dict:
    prediction = parse_boxed_prediction(raw, labels)
    if sample.dataset == "abstract":
        row = annotation_record(sample)
    else:
        row = {
            "dataset": sample.dataset,
            "sample_id": sample.sample_id,
            "image_path": str(sample.image_path),
            "label": sample.label,
            "draft": None,
        }
        if method == "draftout":
            # Format diagnostics do not change the boxed-label correctness criterion.
            row["draft"], row["analysis"], _ = parse_angles_response(raw, labels)
    row.update(
        raw_output=raw,
        prediction=prediction,
        correct=prediction == sample.label if sample.label is not None else None,
    )
    return row


def evaluate(
    root: Path,
    method: str,
    predict: Callable[[list[Path], str], list[str]],
    batch_size: int,
    model: Path,
) -> dict[str, dict]:
    """Evaluate 'grpo' or 'draftout'. The callback adds the image and chat template.

    Pass the saved checkpoint path as model. The callback must decode greedily
    and return one raw response per image in the original order.
    """
    if method not in PROMPTS:
        raise ValueError(f"Unknown method {method!r}, expected one of {tuple(PROMPTS)}")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    output = root / method / "evaluation"
    summary = {}
    for dataset, (loader, folder, split, count) in DATASETS.items():
        directory = output / dataset
        samples = loader(DEFAULT_DATA / folder)
        if len(samples) != count:
            raise ValueError(f"{dataset}: expected {count} images, found {len(samples)}")
        labels = ABSTRACT_LABELS if dataset == "abstract" else LABELS[dataset]
        prompt = PROMPTS[method].format(labels=", ".join(labels))
        config = {
            "dataset": dataset,
            "split": split,
            "num_samples": len(samples),
            "model": str(model.resolve()),
            "prompt_style": "grpo" if method == "grpo" else "draft_grpo",
            "prompt": prompt,
            "labels": list(labels),
            "batch_size": batch_size,
            "do_sample": False,
        }
        records = _resume(directory, samples, config)
        seen = {r["sample_id"] for r in records}
        pending = [s for s in samples if s.sample_id not in seen]
        print(f"[{method}/{dataset}] {len(records)}/{count} already evaluated", flush=True)
        with (directory / "predictions.jsonl").open("a", encoding="utf-8", buffering=1) as handle:
            for start in range(0, len(pending), batch_size):
                batch = pending[start : start + batch_size]
                answers = predict([sample.image_path for sample in batch], prompt)
                if (
                    not isinstance(answers, list)
                    or len(answers) != len(batch)
                    or not all(isinstance(answer, str) for answer in answers)
                ):
                    raise ValueError(f"{dataset}: predict must return exactly one string per image")
                for sample, raw in zip(batch, answers, strict=True):
                    row = _record(sample, raw, method, labels)
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    records.append(row)
                if start == 0 or len(records) == count or len(records) % 128 < len(batch):
                    print(f"[{method}/{dataset}] {len(records)}/{count}", flush=True)
        if dataset == "abstract":
            metrics = score_records(records, "first-column")
            path = directory / "scored_predictions.jsonl"
            tmp = path.with_suffix(".jsonl.tmp")
            with tmp.open("w", encoding="utf-8") as handle:
                for row in scoring_rows(records, "first-column"):
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            tmp.replace(path)
        else:
            metrics = {"dataset": dataset, "split": split, **classification_metrics(records, labels)}
        write_json(directory / "metrics.json", metrics)
        summary[dataset] = metrics
        print(
            f"[{method}/{dataset}] accuracy={metrics['accuracy']:.4f}, macro_f1={metrics['macro_f1']:.4f}, "
            f"invalid={metrics['num_invalid']}/{count}",
            flush=True,
        )
    write_json(output / "summary.json", summary)
    return summary
