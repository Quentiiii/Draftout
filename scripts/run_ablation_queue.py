"""Run one ablation at a time per GPU, sharing pending work via local file locks."""
import argparse
import csv
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/ablation_2b_g4"
NAMES = ("flat", "tree", "sae", "sae_vs", "sae_sd")
EVAL = "evaluation/step2000_greedy"
FULL = ROOT / "outputs/emoset_draft_grpo_2b_module2" / EVAL
BASE = ROOT / "outputs/emoset_grpo_emor3_aligned" / EVAL


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read(path):
    return json.loads(path.read_text())


def atomic_json(path, value):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def publish():
    """Calculate means from unrounded source values. Empty cells are pending."""
    rows = [("GRPO", BASE), *((name, OUT / name / EVAL) for name in NAMES), ("sae_vs_sd", FULL)]
    with (OUT / "table.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        tmp = OUT / "ablation.csv.tmp"
        with tmp.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["variant", "EmoSet_ACC", "EmoSet_Macro_F1", "Emo8_ACC", "Emo8_Macro_F1",
                             "Average_ACC", "Average_Macro_F1", "source"])
            for name, folder in rows:
                source = folder / "results.csv"
                if not source.exists():
                    writer.writerow([name] + [""] * 7)
                    continue
                with source.open() as results:
                    metrics = {r["dataset"]: r for r in csv.DictReader(results)}
                values = []
                for dataset, n in (("emoset", 17716), ("emo8", 8930)):
                    cfg = read(folder / dataset / "config.json")
                    if (int(metrics[dataset]["num_samples"]) != n or cfg["do_sample"]
                            or cfg["samples_sha256"] != read(FULL / dataset / "config.json")["samples_sha256"]):
                        raise ValueError(f"Unexpected evaluation protocol in {folder}")
                    values += [float(metrics[dataset][key]) for key in ("accuracy", "macro_f1")]
                values += [(values[i] + values[i+2]) / 2 for i in range(2)]
                writer.writerow([name, *(f"{v*100:.2f}" for v in values), str(source.relative_to(ROOT))])
        tmp.replace(OUT / "ablation.csv")


def run_one(name, gpu, scratch, lock):
    folder = OUT / name
    local = scratch / name
    checkpoint = local / "ckpt"
    actor = checkpoint / "global_step_2000/actor"
    tracker = checkpoint / "latest_checkpointed_iteration.txt"
    model = local / "merged"
    evaluation = folder / EVAL
    state = dict(variant=name, gpu=gpu, started_at=now(), pid=os.getpid(), checkpoint=str(checkpoint))

    def update(phase, **kwargs):
        state.update(phase=phase, updated_at=now(), **kwargs)
        atomic_json(folder / "status.json", state)
        print(now(), name, phase, kwargs, flush=True)

    def invoke(command, logfile):
        with (folder / logfile).open("a") as handle:
            print(now(), *command, file=handle, flush=True)
            return subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                                  pass_fds=(lock.fileno(),)).returncode

    def complete_step():
        return int(tracker.read_text().strip()) if tracker.is_file() else 0

    try:
        if (folder / "checkpoints").resolve() != checkpoint or not checkpoint.is_dir():
            raise RuntimeError("Missing scratch checkpoint directory")
        if "CPU preflight passed" not in (folder / "check.log").read_text():
            raise RuntimeError("Missing successful preflight")
        for attempt in range(2):
            if complete_step() == 2000:
                break
            update("training", attempt=attempt + 1, resumed_step=complete_step())
            code = invoke(["bash", "scripts/train_draft_ablation.sh", name, str(gpu), str(folder), str(local)],
                          "train.log")
            if code == 0 and complete_step() == 2000:
                break
            if attempt or complete_step() == 0 or complete_step() >= 2000:
                raise RuntimeError(f"Trainer exit {code}, step {complete_step()}")
            update("retry_training", last_exit=code)
            time.sleep(45)
        if complete_step() != 2000 or not (actor / "model_world_size_1_rank_0.pt").is_file():
            raise RuntimeError("Final 2B checkpoint missing")
        for filename in ("resolved_config.yaml", "prompt_contract.json"):
            shutil.copy2(checkpoint / filename, folder / filename)
        shutil.copy2(actor.parent / "draft_advantage_state.json", folder / "draft_advantage_state.json")
        for attempt in range(2):
            update("evaluating", attempt=attempt + 1)
            code = invoke(["bash", "scripts/eval_draft_ablation.sh", str(actor), str(model), str(evaluation),
                           str(gpu)], "evaluate.log")
            if code == 0 and (evaluation / "results.csv").is_file():
                break
            if attempt:
                raise RuntimeError(f"Evaluation exit {code}")
            time.sleep(30)
        publish()
        # Discard only this job's temporary HF export after both evaluations are verified.
        proof = read(evaluation / "merge_validation.json")
        if (proof["status"] == "passed" and proof["source"] == str(actor) and proof["model"] == str(model)
                and model.resolve() == model and model.parent == local and actor.is_dir()):
            shutil.rmtree(model)
        update("complete", ended_at=now())
    except Exception as error:
        update("failed", error=str(error), failed_phase=state["phase"])
        traceback.print_exc()
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, choices=[6, 7])
    parser.add_argument("--variants", nargs="+", choices=NAMES)
    args = parser.parse_args()
    publish()
    if args.gpu is None:
        return
    scratch = Path((OUT / "scratch.path").read_text().strip())
    if (not scratch.is_dir() or scratch.resolve() != scratch or scratch.parent != Path("/tmp")
            or not scratch.name.startswith("xz_ab.") or scratch.stat().st_uid != os.getuid()):
        raise RuntimeError("Missing private scratch directory")
    order = args.variants or (("flat", "sae_vs", "sae", "sae_sd", "tree") if args.gpu == 6
                              else ("tree", "sae_sd", "sae", "sae_vs", "flat"))
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID")
    with (OUT / f"gpu{args.gpu}.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        failed = []
        for name in order:
            with (OUT / name / "job.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                status = OUT / name / "status.json"
                if status.exists() and read(status)["phase"] in ("complete", "failed") and not args.variants:
                    continue
                if (OUT / name / EVAL / "results.csv").exists():
                    continue
                if not run_one(name, args.gpu, scratch, lock):
                    failed.append(name)
        print(now(), "Queue finished", "failed", failed, flush=True)
        if failed:
            sys.exit(1)


if __name__ == "__main__":
    main()
