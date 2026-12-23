"""Convert the official InternVL3_5-2B-Instruct checkpoint to the native HF model.

Use only the processor and model configuration from the 2B-HF release. The
Instruct checkpoint is the sole source of all visual, text and projector weights.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, AutoProcessor, InternVLForConditionalGeneration

INSTRUCT_SHA = "3f681b418103d718ca34cc3ee285a3b92a6e557b3895ba14b486887a60f65884"
RENAME = {
    "language_model.lm_head.": "lm_head.",
    "language_model.model.": "model.language_model.",
    "mlp1.0.": "model.multi_modal_projector.layer_norm.",
    "mlp1.1.": "model.multi_modal_projector.linear_1.",
    "mlp1.3.": "model.multi_modal_projector.linear_2.",
    "vision_model.": "model.vision_tower.",
    ".embeddings.class_embedding": ".embeddings.cls_token",
    ".embeddings.position_embedding": ".embeddings.position_embeddings",
    ".embeddings.patch_embedding.": ".embeddings.patch_embeddings.projection.",
    ".encoder.layers.": ".encoder.layer.",
    ".attn.proj.": ".attention.projection_layer.",
    ".ls1": ".lambda_1",
    ".ls2": ".lambda_2",
    ".norm1.": ".layernorm_before.",
    ".norm2.": ".layernorm_after.",
}


def remap(name, tensor):
    for src, dst in RENAME.items():
        name = name.replace(src, dst)
    if ".attn.qkv." in name:
        # InternAttention projects to [batch, patches, 3, heads, head_dim].
        for part, chunk in zip("qkv", tensor.chunk(3, dim=0), strict=True):
            yield name.replace(".attn.qkv.", f".attention.{part}_proj."), chunk
    else:
        yield name, tensor


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("original", "template", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    src, template, dst = args.original, args.template, args.output
    dst.mkdir(parents=True, exist_ok=True)
    if (dst / "model.safetensors").exists():
        raise FileExistsError(dst)
    cfg = json.loads((template / "config.json").read_text())
    cfg["tie_word_embeddings"] = cfg["text_config"]["tie_word_embeddings"] = False
    cfg["pad_token_id"] = cfg["text_config"]["pad_token_id"] = 151643
    cfg["eos_token_id"] = 151645
    (dst / "config.json").write_text(json.dumps(cfg, indent=2))
    for path in template.iterdir():
        if path.name != "config.json" and path.suffix in (".json", ".jinja", ".txt"):
            shutil.copyfile(path, dst / path.name)
    # The EmoSet parquet includes a newline immediately after its image
    # placeholder. Keep the template's newline exactly once in that case.
    chat = dst / "chat_template.jinja"
    chat.write_text(chat.read_text().replace(
        "{{ content['text'] }}",
        "{{ content['text'][1:] if loop.index0 > 0 and message['content'][loop.index0-1]['type'] == 'image' "
        "and content['text'].startswith('\\n') else content['text'] }}",
    ))
    proc = AutoProcessor.from_pretrained(dst, local_files_only=True)
    vocab = proc.tokenizer.get_vocab()
    for file in ("vocab.json", "added_tokens.json"):
        if not json.loads((src / file).read_text()).items() <= vocab.items():
            raise ValueError(f"Token IDs differ from Instruct in {file}")
    if sha(src / "merges.txt") != sha(dst / "merges.txt") or proc.image_token_id != 151671:
        raise ValueError("Incompatible tokenizer")
    if args.prepare_only:
        return
    original = src / "model.safetensors"
    if sha(original) != INSTRUCT_SHA:
        raise ValueError("Unexpected source checkpoint. Expected OpenGVLab/InternVL3_5-2B-Instruct")
    with torch.device("meta"):
        expected = InternVLForConditionalGeneration(AutoConfig.from_pretrained(dst)).state_dict()
    weights = {}
    with safe_open(original, framework="pt", device="cpu") as data:
        for key in data.keys():
            for name, value in remap(key, data.get_tensor(key)):
                if name in weights or value.shape != expected[name].shape or value.dtype != torch.bfloat16:
                    raise ValueError(f"Invalid mapping for {key} -> {name}")
                weights[name] = value
    if weights.keys() != expected.keys():
        raise ValueError(f"Missing tensors {expected.keys() - weights.keys()}")
    temp = dst / "model.safetensors.tmp"
    save_file(weights, temp, metadata={"format": "pt"})
    with safe_open(temp, framework="pt", device="cpu") as converted:
        for name, value in weights.items():
            if not torch.equal(converted.get_tensor(name), value):
                raise ValueError(f"Failed to verify {name}")
    result = dict(source="OpenGVLab/InternVL3_5-2B-Instruct", source_sha256=INSTRUCT_SHA,
                  config_template="OpenGVLab/InternVL3_5-2B-HF", converted_sha256=sha(temp),
                  verified_tensors=len(weights), parameters=sum(v.numel() for v in weights.values()))
    temp.rename(dst / "model.safetensors")
    (dst / "conversion.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
