"""Select the OPSD polarity branch and adjust only sampled analysis tokens."""

import math
import re
from bisect import bisect_left

import torch

from emotion_eval.data import LABELS, canonical_label
from emotion_eval.metrics import parse_boxed_prediction


_POSITIVE = {"Amusement", "Awe", "Contentment", "Excitement"}


def emotion_polarity(label: str) -> str:
    label = canonical_label(label, LABELS["emoset"])
    if label is None:
        raise ValueError("Expected one of the eight EmoSet emotion labels")
    return "positive" if label in _POSITIVE else "negative"


def _analysis_tokens(tokenizer, ids: list[int], draft_count: int) -> list[int]:
    """Locate whole sampled tokens between the plan and the first answer marker."""
    suffix = ids[draft_count:]

    def decode(tokens):
        return tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    text = decode(suffix)
    start = 0
    if not draft_count:
        # A fallback has no module-one plan boundary. A fresh fallback branch
        # can still have a textual plan; an unfinished plan has no known body.
        closing = re.search(r"</draft>", text, flags=re.IGNORECASE)
        if closing:
            start = closing.end()
        elif re.search(r"<draft\b", text, flags=re.IGNORECASE):
            return []
    opening = re.match(r"\s*<analysis>", text[start:], flags=re.IGNORECASE)
    if opening:
        start += opening.end()
    ending = re.search(r"(?:\\\(|\\\[|\$+)?\\boxed|</analysis>", text[start:], flags=re.IGNORECASE)

    def prefix_covering(character_count):
        # Sampled IDs need not match a re-encoding. Search decoded ID prefixes:
        # even a Unicode character split over byte-BPE tokens must match in full.
        wanted = text[:character_count]
        return bisect_left(range(len(suffix) + 1), True, key=lambda n: decode(suffix[:n]).startswith(wanted))

    first = prefix_covering(start) if start else 0
    # Drop a token straddling the box boundary, including e.g. ".\\"
    # emitted as a single token. Such a token also contains part of the answer.
    stop = prefix_covering(start + ending.start() + 1) - 1 if ending else len(suffix)
    while first < stop and not decode([suffix[first]]).strip():
        first += 1
    while first < stop and not decode([suffix[stop - 1]]).strip():
        stop -= 1
    special_ids = set(tokenizer.all_special_ids)
    return [draft_count + i for i in range(first, stop) if suffix[i] not in special_ids]


def draft_opsd_targets(batch, tokenizer) -> tuple[torch.Tensor, list[str], list[bool]]:
    """Return the response-aligned body mask, canonical gold labels and branch flags."""
    responses = batch.batch["responses"]
    response_mask = batch.batch["response_mask"]
    counts = batch.non_tensor_batch["draft_token_count"]
    rewards = batch.non_tensor_batch["reward_model"]
    analysis = torch.zeros_like(response_mask, dtype=torch.bool)
    labels, correct = [], []
    for row, (length, count, reward) in enumerate(zip(response_mask.sum(-1).tolist(), counts, rewards, strict=True)):
        ids = responses[row, :length].tolist()
        gold = canonical_label(reward["ground_truth"], LABELS["emoset"])
        if gold is None:
            raise ValueError(f"Unknown ground-truth EmoSet emotion: {reward['ground_truth']!r}")
        # Match the reward manager's decode and boxed parsing, even on fallback rows.
        prediction = parse_boxed_prediction(tokenizer.decode(ids, skip_special_tokens=True), LABELS["emoset"])
        labels.append(gold)
        correct.append(prediction is not None and emotion_polarity(prediction) == emotion_polarity(gold))
        analysis[row, _analysis_tokens(tokenizer, ids, int(count))] = True
    return analysis, labels, correct


@torch.no_grad()
def apply_draft_opsd_advantages(batch, analysis_mask, logp_delta, opsd_alpha: float = 0.05) -> None:
    """Use each selected token's existing suffix advantage as its scalar A."""
    if not math.isfinite(opsd_alpha) or opsd_alpha < 0:
        raise ValueError("opsd_alpha must be finite and nonnegative")
    if opsd_alpha == 0:
        return
    advantages = batch.batch["advantages"]
    if analysis_mask.dtype != torch.bool or not (analysis_mask.shape == logp_delta.shape == advantages.shape):
        raise ValueError("Expected a boolean analysis mask and logp deltas aligned to response advantages")
    if not analysis_mask.any():
        return
    # BF16 module-one advantages are represented exactly in FP32; keep the
    # small OPSD adjustments in FP32 through PPO rather than rounding to BF16.
    adjusted = advantages.float().clone()
    suffix_adv = adjusted[analysis_mask]
    delta = logp_delta[analysis_mask].float()
    if not torch.isfinite(delta).all():
        raise ValueError("Nonfinite OPSD log-probability difference on an analysis token")
    adjusted[analysis_mask] = suffix_adv + opsd_alpha * suffix_adv.abs() * torch.tanh(delta)
    batch.batch["advantages"] = adjusted
