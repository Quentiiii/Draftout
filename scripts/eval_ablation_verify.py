"""Prepare a local single-GPU 2B checkpoint and audit the two ablation datasets."""
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from emotion_eval.infer import write_json  # noqa: E402
from emotion_eval.metrics import classification_metrics, parse_boxed_prediction  # noqa: E402

REFERENCE = PROJECT / "outputs/emoset_draft_grpo_2b_module2/evaluation/step2000_greedy"
COUNTS = {"emoset": 17716, "emo8": 8930}


def read(path):
    return json.loads(path.read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def prepare(actor, model, out):
    src = actor / "model_world_size_1_rank_0.pt"
    config = read(actor / "huggingface/config.json")
    require(config["model_type"] == "qwen3_5" and config["text_config"]["hidden_size"] == 2048
            and config["text_config"]["num_hidden_layers"] == 24, "Expected Qwen3.5-2B")
    with src.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    trace = {"source": str(actor), "model": str(model), "actor_sha256": digest}
    report = out / "merge_validation.json"
    if report.exists():
        old = read(report)
        require(all(old.get(k) == v for k, v in trace.items()), "Checkpoint or path changed on resume")
    else:
        require(not any(out.glob("*/predictions.jsonl")), "Existing predictions lack model provenance")

    # Publish a complete HF directory in one rename. Never merge over unrelated files.
    stage = model
    if not model.exists() or not any(model.iterdir()):
        model.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=f".{model.name}.", dir=model.parent))
        merger = PROJECT.parent / "emo-r3/scripts/model_merger.py"
        subprocess.run([sys.executable, "-IB", str(merger), "--local_dir", str(actor),
                        "--output_dir", str(stage)], check=True)
    info = read(stage / "merge-info.json")
    require(info["source_checkpoint"] == str(actor) and info["world_size"] == 1
            and info["checkpoint_keys_and_shapes_verified"] and info["tied_weights_verified"],
            "Merged model does not match the requested actor")

    import torch
    from safetensors import safe_open
    from transformers import AutoProcessor, GenerationConfig

    state = torch.load(src, map_location="cpu", weights_only=False, mmap=True)
    with safe_open(stage / "model.safetensors", framework="pt", device="cpu") as hf:
        aliases = {"lm_head.weight": "model.language_model.embed_tokens.weight"}
        require(set(hf.keys()) == set(state) - aliases.keys() and len(state) == info["num_state_dict_tensors"],
                "Incorrect tensor keys")
        for name, tensor in state.items():
            original = getattr(tensor, "_local_tensor", tensor)
            saved = hf.get_tensor(aliases.get(name, name))
            require(saved.dtype == original.dtype == torch.bfloat16 and torch.equal(original, saved), name)
    for name in ("tokenizer.json", "tokenizer_config.json", "processor_config.json", "chat_template.jinja"):
        require((stage / name).read_bytes() == (actor / "huggingface" / name).read_bytes(), name)
    tokenizer = AutoProcessor.from_pretrained(stage, local_files_only=True).tokenizer
    tokens = {"eos_token_id": 248046, "pad_token_id": 248044}
    generation = GenerationConfig.from_pretrained(stage, local_files_only=True)
    for key, value in tokens.items():
        require(getattr(tokenizer, key) == config[key] == read(stage / "config.json")[key] == value, key)
        setattr(generation, key, value)
    if stage != model:
        generation.save_pretrained(stage)
        write_json(stage / "merge-info.json", {**info, "generation_tokens": tokens})
        stage.rename(model)
    saved = read(model / "generation_config.json")
    require(all(saved.get(k) == v for k, v in tokens.items()), "Generation EOS/PAD mismatch")
    write_json(report, {**trace, "status": "passed", "world_size": 1, **tokens,
                        "source_state_tensors": len(state), "all_rank_values_shapes_dtypes_verified": True})
    print(f"Verified {len(state)} source tensors and generation tokens for {actor}")


def verify_dataset(directory, model, dataset):
    cfg = read(directory / "config.json")
    expected = read(REFERENCE / dataset / "config.json")
    expected["model"] = str(model)
    require(cfg == expected, f"{dataset} settings differ from the 2B module2 protocol")
    labels, seen, rows = cfg["labels"], set(), []
    digest = hashlib.sha256()
    with (directory / "predictions.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            uid, label = row["sample_id"], row["label"]
            pred = parse_boxed_prediction(row["raw_output"], labels)
            require(uid not in seen and row["dataset"] == dataset and label in labels
                    and row["prediction"] == pred and row["correct"] is (pred == label), uid)
            seen.add(uid)
            digest.update((json.dumps([uid, row["image_path"], label]) + "\n").encode())
            rows.append({"label": label, "prediction": pred})
    require(len(rows) == COUNTS[dataset] and digest.hexdigest() == cfg["samples_sha256"],
            f"{dataset} sample count or source mismatch")
    metrics = {"dataset": dataset, "split": cfg["split"], **classification_metrics(rows, labels)}
    require(metrics == read(directory / "metrics.json"), f"{dataset} metrics mismatch")
    return metrics


def results(actor, model, out):
    report = read(out / "merge_validation.json")
    require(report["status"] == "passed" and report["source"] == str(actor)
            and report["model"] == str(model), "Unexpected checkpoint")
    summary = {ds: verify_dataset(out / ds, model, ds) for ds in COUNTS}
    require(summary == read(out / "summary.json"), "Unexpected summary")
    fields = ["dataset", "num_samples", "num_correct", "accuracy", "macro_f1", "num_invalid"]
    tmp = out / "results.csv.tmp"
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summary.values())
    tmp.replace(out / "results.csv")
    print((out / "results.csv").read_text().strip())
    retire_temporary_weights(actor, model, out)


def retire_temporary_weights(actor, model, out):
    """Only retire explicitly marked scratch jobs after both datasets passed verification."""
    folder = out.parents[1]
    marker = folder / "temporary_weights.json"
    if not marker.is_file():
        return
    target = read(marker)
    scratch = Path(target["scratch"])
    require(scratch.parent == Path("/tmp") and scratch.name.startswith("xz_ab.")
            and scratch == scratch.resolve() and scratch.stat().st_uid == os.getuid(), "Wrong scratch root")
    local = scratch / target["variant"]
    ckpt = local / "ckpt"
    require(local.parent == scratch and local.name in ("flat", "tree", "sae", "sae_vs", "sae_sd")
            and folder == PROJECT / "outputs/ablation_2b_g4" / local.name
            and out == folder / "evaluation/step2000_greedy"
            and actor == ckpt / "global_step_2000/actor" and model == local / "merged"
            and actor.resolve() == actor and model.resolve() == model, "Unexpected ablation paths")
    state = read(folder / "status.json")
    tracker = ckpt / "latest_checkpointed_iteration.txt"
    require(state["phase"] == "evaluating" and state["checkpoint"] == str(ckpt)
            and tracker.read_text().strip() == "2000" and (out / "results.csv").is_file()
            and read(folder / "draft_advantage_state.json")["global_step"] == 2000
            and read(model / "merge-info.json")["source_checkpoint"] == str(actor), "Incomplete ablation")
    steps = [p for p in ckpt.iterdir() if re.fullmatch(r"global_step_[0-9]+", p.name)]
    require(all(p.is_dir() and not p.is_symlink() for p in steps), "Invalid temporary checkpoint")
    shutil.rmtree(model)
    for step in steps:
        shutil.rmtree(step)
    tracker.unlink()
    write_json(out / "cleanup.json", {"model": str(model), "training_steps_removed": sorted(p.name for p in steps)})
    marker.unlink()


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    {"merge": prepare, "results": results}[mode](*(Path(a).resolve() for a in args))
