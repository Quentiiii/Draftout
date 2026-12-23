"""Recover a single-GPU verl actor and run the four greedy Table 3 evaluations."""
import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from emotion_grpo.internvl_eval import evaluate  # noqa: E402
from verl.utils.internvl import INTERNVL_IMAGE_KWARGS, internvl_images  # noqa: E402


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def merge(actor, model, base):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    path = actor / "model_world_size_1_rank_0.pt"
    source = digest(path)
    if model.exists():
        info = json.loads((model / "merge.json").read_text())
        if info["actor_sha256"] != source or info["merged_sha256"] != digest(model / "model.safetensors"):
            raise ValueError("Existing model or checkpoint has changed")
        return
    tmp = Path(tempfile.mkdtemp(dir=model.parent, prefix=".merge-"))
    # Training uses the same native config, tokenizer and processor as the base.
    for item in base.iterdir():
        if item.suffix in (".json", ".jinja", ".txt") and item.name != "conversion.json":
            shutil.copyfile(item, tmp / item.name)
    weights = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    tensors = {}
    with safe_open(base / "model.safetensors", framework="pt") as reference:
        if set(weights) != set(reference.keys()):
            raise ValueError(f"Checkpoint key mismatch: {set(weights) ^ set(reference.keys())}")
        for name, value in weights.items():
            tensor = getattr(value, "_local_tensor", value)
            if list(tensor.shape) != reference.get_slice(name).get_shape() or tensor.dtype != torch.bfloat16:
                raise ValueError(f"Unexpected shape or dtype of {name}")
            tensors[name] = tensor.contiguous()
    dest = tmp / "model.safetensors"
    save_file(tensors, dest, metadata={"format": "pt"})
    with safe_open(dest, framework="pt") as merged:
        for name, value in tensors.items():
            if not torch.equal(merged.get_tensor(name), value):
                raise ValueError(f"Merge mismatch for {name}")
    info = dict(actor=str(actor), actor_sha256=source, merged_sha256=digest(dest), tensors_verified=len(tensors))
    (tmp / "merge.json").write_text(json.dumps(info, indent=2))
    tmp.rename(model)
    print(info)


def make_predictor(model):
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    processor = AutoProcessor.from_pretrained(model, local_files_only=True)
    engine = LLM(
        model=str(model), tensor_parallel_size=1, dtype="bfloat16", max_model_len=2048, seed=42,
        limit_mm_per_prompt={"image": 1, "video": 0}, mm_processor_kwargs=INTERNVL_IMAGE_KWARGS,
        max_num_seqs=128, gpu_memory_utilization=0.75, enable_prefix_caching=True,
        compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY",
                            "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 64, 128]},
        kernel_config={"enable_flashinfer_autotune": False},
    )
    params = SamplingParams(temperature=0, n=1, max_tokens=1024, repetition_penalty=1.0, presence_penalty=0.0)

    def predict(paths, prompt):
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        chat = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = processor.tokenizer.encode(chat, add_special_tokens=False)
        requests = []
        for path in paths:
            image = internvl_images([{"content": [{"type": "image", "image": path}]}])[0]
            requests.append({"prompt_token_ids": ids.copy(), "multi_modal_data": {"image": image}})
        outputs = engine.generate(requests, params, use_tqdm=False)
        return [out.outputs[0].text for out in outputs]

    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("draftout", "grpo"))
    parser.add_argument("--root", type=Path, default=PROJECT / "outputs/internvl35_2b_g4")
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    run = args.root / args.method
    model = run / "model_step2000"
    if args.merge:
        base = PROJECT.parent / "model/InternVL3_5-2B-Instruct-HF"
        merge(run / "checkpoints/global_step_2000/actor", model, base)
        return
    if not (model / "merge.json").is_file():
        raise ValueError("Expected a verified step-2000 model")
    evaluate(args.root, args.method, make_predictor(model), 128, model)


if __name__ == "__main__":
    main()
