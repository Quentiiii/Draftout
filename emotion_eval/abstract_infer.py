"""Evaluate emotion models on Abstract while preserving ambiguous vote labels."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .abstract_data import ABSTRACT_LABELS, ANNOTATION_LABELS, load_abstract
from .infer import write_json
from .metrics import classification_metrics, parse_boxed_prediction
from .prompts import EMOR3_PROMPT, EMOTION_ANALYSIS_DRAFT_PROMPT, GRPO_PROMPT
from .vllm_predictor import VLLMPredictor, engine_settings

PROJECT = Path(__file__).resolve().parents[1]


def annotation_record(sample):
    return {
        "dataset": "abstract", "sample_id": sample.sample_id,
        "image_path": str(sample.image_path),
        "votes": dict(zip(ANNOTATION_LABELS, sample.votes, strict=True)),
        "ground_truth_candidates": list(sample.top_labels),
        "label": sample.top_labels[0] if len(sample.top_labels) == 1 else None,
    }


def read_saved(path, samples):
    if not path.exists():
        return []
    expected = {s.sample_id: annotation_record(s) for s in samples}
    records, seen = [], set()
    with path.open("rb+") as handle:
        while True:
            start = handle.tell()
            line = handle.readline()
            if not line:
                break
            try:
                record = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if not line.endswith(b"\n") and not handle.read(1):
                    handle.truncate(start)
                    break
                raise
            key = record.get("sample_id")
            if key in seen or key not in expected:
                raise ValueError(f"Duplicate or unknown saved image: {key}")
            if any(record.get(k) != v for k, v in expected[key].items()):
                raise ValueError(f"Saved annotation mismatch: {key}")
            if not isinstance(record.get("raw_output"), str):
                raise ValueError(f"Missing raw prediction: {key}")
            if "prediction" not in record or record["prediction"] != parse_boxed_prediction(record["raw_output"], ABSTRACT_LABELS):
                raise ValueError(f"Saved prediction/parser mismatch: {key}")
            record["correct"] = (record["prediction"] == record["label"]) if record["label"] is not None else None
            if not line.endswith(b"\n"):
                handle.write(b"\n")
            seen.add(key)
            records.append(record)
    return records


def scoring_rows(records, tie_policy):
    if tie_policy not in ("unique-max", "first-column"):
        raise ValueError(f"Unknown vote tie policy: {tie_policy}")
    selected = [r for r in records if len(r["ground_truth_candidates"]) == 1] if tie_policy == "unique-max" else records
    return [{**r, "unique_max_label": r["label"], "label": r["ground_truth_candidates"][0],
             "correct": r["prediction"] == r["ground_truth_candidates"][0], "tie_policy": tie_policy}
            for r in selected]


def score_records(records, tie_policy):
    unique = [r for r in records if len(r["ground_truth_candidates"]) == 1]
    selected = scoring_rows(records, tie_policy)
    if tie_policy == "unique-max":
        policy = "Unique maximum-vote samples only; tied maxima excluded from single-label metrics."
    else:
        policy = "Maximum vote; ties resolved by the first maximum in the original CSV column order."
    full_correct = sum(r["prediction"] in r["ground_truth_candidates"] for r in records)
    return {
        "dataset": "abstract", "split": "all_local_images",
        "label_policy": policy, "tie_policy": tie_policy,
        "num_images_inferred": len(records), "num_unique_max_samples": len(unique),
        "num_tied_max_samples": len(records) - len(unique),
        **classification_metrics(selected, ABSTRACT_LABELS),
        "all_images_tie_aware": {
            "definition": "Prediction matches any maximum-vote category; invalid outputs count as incorrect.",
            "num_samples": len(records), "num_correct": full_correct,
            "accuracy": full_correct / len(records),
            "num_invalid": sum(r["prediction"] is None for r in records),
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("/data/xiyan.zhao/work/model/Qwen3.5-2B-GRPO-step2000"))
    parser.add_argument("--data-root", type=Path, default=Path("/data/xiyan.zhao/work/dataset/Abstract"))
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "outputs/emoset_grpo/evaluation/step2000_abstract")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--prompt-style", choices=("grpo", "draft_grpo", "emor3"), default="grpo")
    parser.add_argument("--tie-policy", choices=("unique-max", "first-column"), default="unique-max")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.max_new_tokens < 1:
        parser.error("Batch size and output token budget must be positive.")
    args.model = args.model.resolve()
    args.data_root = args.data_root.resolve()
    args.output_dir = args.output_dir.resolve()
    if not args.model.is_dir():
        parser.error(f"Missing local model: {args.model}")
    for key, value in dict(
        do_sample=False, temperature=1.0, top_p=1.0,
        top_k=0, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0,
        seed=42, min_pixels=65536, max_pixels=262144, dtype="bfloat16", device="cuda:0",
    ).items():
        setattr(args, key, value)
    samples = load_abstract(args.data_root)
    unique = [s for s in samples if len(s.top_labels) == 1]
    print(json.dumps({"images": len(samples), "unique_max": len(unique),
                      "tied_max": len(samples) - len(unique),
                      "unique_max_class_counts": dict(Counter(s.top_labels[0] for s in unique))}), flush=True)
    if args.dry_run:
        return 0
    template = {
        "grpo": GRPO_PROMPT, "draft_grpo": EMOTION_ANALYSIS_DRAFT_PROMPT, "emor3": EMOR3_PROMPT,
    }[args.prompt_style]
    prompt = template.format(labels=", ".join(ABSTRACT_LABELS))
    fingerprint = hashlib.sha256()
    for sample in samples:
        fingerprint.update(json.dumps(annotation_record(sample), sort_keys=True).encode())
        fingerprint.update(hashlib.sha256(sample.image_path.read_bytes()).digest())
    config = {
        "format_version": {"grpo": 1, "draft_grpo": 2, "emor3": 3}[args.prompt_style],
        "dataset": "abstract", "model": str(args.model),
        "data_root": str(args.data_root), "images": len(samples),
        "images_and_votes_sha256": fingerprint.hexdigest(),
        "prompt": prompt, "enable_thinking": False, "prompt_style": args.prompt_style,
        "labels": list(ABSTRACT_LABELS), "annotation_column_order": list(ANNOTATION_LABELS),
        "backend": "vllm", "vllm_engine": engine_settings(args),
        "batch_size": args.batch_size, "max_new_tokens": args.max_new_tokens,
        "do_sample": False, "presence_penalty": 0.0, "repetition_penalty": 1.0,
        "min_pixels": args.min_pixels, "max_pixels": args.max_pixels,
    }
    directory = args.output_dir / "abstract"
    directory.mkdir(parents=True, exist_ok=True)
    config_path, predictions = directory / "config.json", directory / "predictions.jsonl"
    if config_path.exists():
        if not args.resume:
            raise FileExistsError("Evaluation already exists; pass --resume or choose a new output directory.")
        if json.loads(config_path.read_text()) != config:
            raise ValueError("Cannot resume: model, images, votes, or inference settings changed.")
    else:
        if predictions.exists():
            raise ValueError("Saved predictions have no configuration.")
        write_json(config_path, config)
    records = read_saved(predictions, samples) if args.resume else []
    seen = {r["sample_id"] for r in records}
    predictor = VLLMPredictor(args) if len(seen) < len(samples) else None
    from tqdm.auto import tqdm
    with predictions.open("a", encoding="utf-8", buffering=1) as handle, tqdm(
        total=len(samples), initial=len(seen), desc="abstract", unit="image",
    ) as progress:
        for offset in range(0, len(samples), args.batch_size):
            batch = samples[offset:offset + args.batch_size]
            if all(s.sample_id in seen for s in batch):
                continue
            outputs = predictor.predict(batch, prompt)
            metadata = predictor.last_generation_metadata
            if len(outputs) != len(batch) or len(metadata) != len(batch):
                raise RuntimeError("Model returned the wrong number of answers.")
            for sample, raw, details in zip(batch, outputs, metadata, strict=True):
                if sample.sample_id in seen:
                    continue
                row = annotation_record(sample)
                prediction = parse_boxed_prediction(raw, ABSTRACT_LABELS)
                row.update(prediction=prediction, raw_output=raw,
                           correct=(prediction == row["label"]) if row["label"] is not None else None,
                           generated_tokens=details["generated_tokens"], finish_reason=details["finish_reason"])
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                records.append(row)
                seen.add(sample.sample_id)
                progress.update(1)
    assert len(records) == len(samples)
    metrics = score_records(records, args.tie_policy)
    scored_path = directory / "scored_predictions.jsonl"
    temporary = scored_path.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in scoring_rows(records, args.tie_policy):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(scored_path)
    write_json(directory / "metrics.json", metrics)
    write_json(args.output_dir / "summary.json", {"abstract": metrics})
    print(json.dumps({k: metrics[k] for k in (
        "tie_policy", "num_images_inferred", "num_samples", "accuracy", "macro_f1", "num_invalid",
        "all_images_tie_aware",
    )}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
