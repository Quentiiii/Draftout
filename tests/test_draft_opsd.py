"""Module-two polarity routing, analysis boundaries, and advantage formula."""

import unittest
from types import SimpleNamespace

import torch

from emotion_grpo.draft_opsd import apply_draft_opsd_advantages, draft_opsd_targets, emotion_polarity


class Tokenizer:
    """Decode sampled byte pieces, including noncanonical splits and special tokens."""

    all_special_ids = [0, 1]

    def __init__(self):
        self.pieces = [b"<pad>", b"<eos>"]

    def id(self, piece):
        if isinstance(piece, str):
            piece = piece.encode()
        if piece not in self.pieces:
            self.pieces.append(piece)
        return self.pieces.index(piece)

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces=False):
        pieces = (self.pieces[i] for i in ids if not skip_special_tokens or i not in self.all_special_ids)
        return b"".join(pieces).decode(errors="replace")


def targets(examples):
    tokenizer = Tokenizer()
    encoded = [[tokenizer.id(p) for p in pieces] + [1] for pieces, _, _ in examples]
    lengths = torch.tensor([len(ids) for ids in encoded])
    responses = torch.zeros(len(encoded), lengths.max(), dtype=torch.long)
    for row, ids in enumerate(encoded):
        responses[row, :len(ids)] = torch.tensor(ids)
    batch = SimpleNamespace(
        batch={"responses": responses, "response_mask": torch.arange(responses.shape[1]) < lengths[:, None]},
        non_tensor_batch={
            "draft_token_count": [count for _, count, _ in examples],
            "reward_model": [{"ground_truth": label} for _, _, label in examples],
        },
    )
    return draft_opsd_targets(batch, tokenizer)


class DraftOPSDTests(unittest.TestCase):
    def test_polarity_and_boxed_predictions(self):
        for gold in ("Amusement", "Awe", "Contentment", "Excitement"):
            self.assertEqual(emotion_polarity(gold), "positive")
        for gold in ("Anger", "Disgust", "Fear", "Sadness"):
            self.assertEqual(emotion_polarity(gold), "negative")
        answers = ["Fear", " contentment ", "AMUSEMENT", "invalid", r"Fear} \boxed{Awe"]
        examples = [
            (["<draft>plan</draft>", "\n", "Evidence", "\n", "\\", "boxed", "{", answer, "}"], 1, " amusement ")
            for answer in answers
        ]
        mask, labels, correct = targets(examples)
        self.assertEqual(labels, ["Amusement"] * 5)
        self.assertEqual(correct, [False, True, True, False, False])
        self.assertEqual(mask.nonzero().tolist(), [[r, 2] for r in range(5)])

    def test_sampled_boundaries_fallback_and_malformed_answers(self):
        examples = [
            # Two sampled byte IDs make a single Unicode character. The third
            # body token also contains the start of the box and is excluded.
            (["<draft>plan</draft>", b"\xc3", b"\xa9", ".\\", "boxed{Fear}"], 1, "Fear"),
            (["<draft>", "plan", "</draft>", "\n", " evidence", "\n", r"\boxed{unknown}"], 0, "Fear"),
            (["<draft>", "unfinished plan"], 0, "Fear"),
            (["opening", "\n", "more", r"\boxed{Fear}"], 0, "Fear"),
            (["<draft>p</draft>", "\n", "evidence", "\n"], 1, "Fear"),
            (["<draft>p</draft>", "<analysis>", "body", "</analysis>", r"$\boxed{Fear}$"], 1, "Fear"),
            (["<draft>p</draft>", "\n", r"\boxed{Fear}"], 1, "Fear"),
        ]
        mask, _, correct = targets(examples)
        self.assertEqual([r.nonzero().flatten().tolist() for r in mask], [[1, 2], [4], [], [0, 1, 2], [2], [2], []])
        self.assertEqual(correct, [True, False, False, True, False, True, True])

    def test_both_signs_zero_and_only_body_changes(self):
        module_one = torch.tensor([[.8, .4, .4, .4, .4], [-.2, -.4, -.4, -.4, -.4], [.1, 0, 0, 0, 0]])
        batch = SimpleNamespace(batch={"advantages": module_one, "returns": module_one.clone()})
        mask = torch.tensor([[False, True, True, True, False]] * 3)
        delta = torch.tensor([float("nan"), -.5, 0, .5, float("nan")]).atanh().expand_as(module_one).requires_grad_()
        apply_draft_opsd_advantages(batch, mask, delta)
        expected = [[.39, .4, .41], [-.41, -.4, -.39], [0, 0, 0]]
        adjusted = batch.batch["advantages"]
        torch.testing.assert_close(adjusted[mask].reshape(3, 3), torch.tensor(expected))
        torch.testing.assert_close(adjusted[~mask], module_one[~mask], rtol=0, atol=0)
        torch.testing.assert_close(batch.batch["returns"], module_one, rtol=0, atol=0)
        self.assertFalse(adjusted.requires_grad)

    def test_zero_alpha_identity_and_default_bound_at_saturation(self):
        original = torch.tensor([[-.796875, -.5, .5, .796875]], dtype=torch.bfloat16)
        mask = torch.ones_like(original, dtype=torch.bool)
        batch = SimpleNamespace(batch={"advantages": original})
        delta = torch.tensor([[-100., 100., -100., 100.]])
        apply_draft_opsd_advantages(batch, mask, delta, opsd_alpha=0)
        self.assertIs(batch.batch["advantages"], original)
        apply_draft_opsd_advantages(batch, mask, delta)
        adjusted = batch.batch["advantages"]
        self.assertEqual(adjusted.dtype, torch.float32)
        torch.testing.assert_close((adjusted - original).abs(), .05 * original.float().abs(), rtol=1e-6, atol=1e-7)
