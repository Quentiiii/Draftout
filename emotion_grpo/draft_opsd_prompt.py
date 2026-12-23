"""Build Qwen teacher-forcing inputs from the actual Draft rollout tokens."""

from collections.abc import Sequence

import torch

from verl.protocol import DataProto


def build_draft_opsd_batch(
    batch: DataProto, tokenizer, row_indices: Sequence[int], hints: Sequence[str | None],
) -> DataProto:
    """Append each hint inside the final user message, before Qwen opens the assistant turn.

    A row may occur twice with different hints. Its sampled draft and continuation
    are already in `responses` and are copied verbatim in both scoring conditions.
    """
    if len(row_indices) == 0 or len(row_indices) != len(hints):
        raise ValueError("Expected one hint (or None for base) per selected rollout row")

    source = batch.batch
    prompt_width = source["prompts"].size(-1)
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if end_id is None or end_id == getattr(tokenizer, "unk_token_id", None):
        raise ValueError("Draft OPSD requires the Qwen <|im_end|> chat delimiter")
    encoded = {
        hint: tokenizer.encode(" " + hint, add_special_tokens=False)
        for hint in set(hints) if hint is not None
    }
    encoded[None] = []
    max_extra = max(len(encoded[hint]) for hint in hints)
    new_prompt_width = prompt_width + max_extra
    total_width = source["input_ids"].size(-1) + max_extra
    n = len(row_indices)
    ids = source["input_ids"].new_full((n, total_width), tokenizer.pad_token_id)
    mask = source["attention_mask"].new_zeros((n, total_width))
    pos = source["position_ids"]
    positions = pos.new_zeros((n, *pos.shape[1:-1], total_width))

    for out, (row, hint) in enumerate(zip(row_indices, hints, strict=True)):
        old_ids, old_mask, old_pos = source["input_ids"][row], source["attention_mask"][row], pos[row]
        hint_ids = encoded[hint]
        extra = len(hint_ids)
        left = max_extra - extra
        # The final live delimiter belongs to the user message in this single-turn
        # recipe. Restrict the search to the prompt (sampled EOS may equal im_end).
        cut = prompt_width
        if extra:
            ends = (old_ids[:prompt_width].eq(end_id) & old_mask[:prompt_width].bool()).nonzero()
            if not ends.numel():
                raise ValueError(f"Rollout row {row} has no closing user turn in its Qwen prompt")
            cut = int(ends[-1, 0])

        start, stop = left + cut, left + cut + extra
        ids[out, left:start] = old_ids[:cut]
        ids[out, start:stop] = ids.new_tensor(hint_ids)
        ids[out, stop:] = old_ids[cut:]
        mask[out, left:start] = old_mask[:cut]
        mask[out, start:stop] = 1
        mask[out, stop:] = old_mask[cut:]
        positions[out, ..., left:start] = old_pos[..., :cut]
        if extra:
            # All image tokens precede this insertion. Text advances by one on
            # each mRoPE axis, preserving the existing offset from the text axis.
            positions[out, ..., start:stop] = old_pos[..., cut : cut + 1] + torch.arange(
                extra, device=pos.device, dtype=pos.dtype,
            )
        positions[out, ..., stop:] = old_pos[..., cut:] + extra * old_mask[cut:].to(pos.dtype)

    # Only pixels/grids are reused, in the scoring row order. In particular the
    # rollout uid must not group distinct teacher prompts into the same prefix.
    media = batch.non_tensor_batch.get("multi_modal_inputs")
    metadata = {"pad_token_id": tokenizer.pad_token_id}
    if "temperature" in batch.meta_info:
        metadata["temperature"] = batch.meta_info["temperature"]
    return DataProto.from_dict(
        tensors={
            "prompts": ids[:, :new_prompt_width],
            "responses": source["responses"][list(row_indices)],
            "response_mask": source["response_mask"][list(row_indices)],
            "input_ids": ids,
            "attention_mask": mask,
            "position_ids": positions,
        },
        non_tensors={"multi_modal_inputs": media[list(row_indices)]} if media is not None else {},
        meta_info=metadata,
    )
