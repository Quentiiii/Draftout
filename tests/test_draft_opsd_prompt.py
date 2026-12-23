"""Hint insertion into already-tokenized multimodal Draft rollout rows."""

import unittest

import numpy as np
import torch

from emotion_grpo.draft_opsd_prompt import build_draft_opsd_batch
from verl.protocol import DataProto


class Tokenizer:
    pad_token_id = 0

    def convert_tokens_to_ids(self, text):
        assert text == "<|im_end|>"
        return 9

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return {" Polarity.": [40, 41], " Polarity. Label.": [40, 41, 42]}[text]


class DraftOPSDPromptTests(unittest.TestCase):
    def setUp(self):
        # Token 9 is both the delimiter after the user question and response EOS.
        # Row 0 includes a system turn ending earlier; row 1 has more left padding.
        prompts = torch.tensor([[0, 7, 9, 3, 3, 6, 9, 8], [0, 0, 7, 3, 3, 5, 9, 8]])
        responses = torch.tensor([[10, 20, 9, 0], [11, 21, 22, 9]])
        ids = torch.cat([prompts, responses], dim=-1)
        attention = ids.ne(0).long()
        text = (attention.cumsum(-1) - 1).masked_fill(~attention.bool(), 1)
        # Simulate compressed image positions. Subsequent visual-axis text
        # positions differ from the first (linear text) axis by one.
        vision = text.clone()
        vision[:, 4:] -= attention[:, 4:]
        positions = torch.stack([text, vision, vision, vision], dim=1)
        self.source = DataProto.from_dict(
            tensors={
                "prompts": prompts, "responses": responses, "response_mask": responses.ne(0).long(),
                "input_ids": ids, "attention_mask": attention, "position_ids": positions,
            },
            non_tensors={"multi_modal_inputs": np.array([{"image": "a"}, {"image": "b"}], dtype=object)},
            meta_info={"temperature": 1.0},
        )

    def test_mixed_teacher_conditions_keep_exact_sampled_ids_and_images(self):
        source = self.source.batch
        original = source["input_ids"].clone()
        result = build_draft_opsd_batch(self.source, Tokenizer(), [1, 0, 1], ["Polarity. Label.", None, "Polarity."])
        self.assertEqual(
            result.non_tensor_batch["multi_modal_inputs"].tolist(), [{"image": "b"}, {"image": "a"}, {"image": "b"}],
        )
        self.assertEqual(result.batch["prompts"].tolist(), [
            [0, 0, 7, 3, 3, 5, 40, 41, 42, 9, 8],
            [0, 0, 0, 0, 7, 9, 3, 3, 6, 9, 8],
            [0, 0, 0, 7, 3, 3, 5, 40, 41, 9, 8],
        ])
        torch.testing.assert_close(result.batch["responses"], source["responses"][[1, 0, 1]])
        torch.testing.assert_close(result.batch["input_ids"][:, -4:], result.batch["responses"])
        torch.testing.assert_close(result.batch["response_mask"], source["response_mask"][[1, 0, 1]])
        torch.testing.assert_close(result.batch["attention_mask"], result.batch["input_ids"].ne(0).long())
        # All four axes must retain their preexisting offsets throughout the
        # teacher response, even on the repeated copies of an image.
        for scored, row, inserted in [(0, 1, 3), (1, 0, 0), (2, 1, 2)]:
            pos, mask = source["position_ids"][row], source["attention_mask"][row]
            new_pos = result.batch["position_ids"][scored]
            left = 3 - inserted
            torch.testing.assert_close(new_pos[:, left:left + 6], pos[:, :6])
            torch.testing.assert_close(new_pos[:, left + 6:left + 6 + inserted], pos[:, 6:7] + torch.arange(inserted))
            torch.testing.assert_close(new_pos[:, left + 6 + inserted:], pos[:, 6:] + inserted * mask[6:])
        result.batch["input_ids"][0, -4] = 100
        result.meta_info["temperature"] = 0
        torch.testing.assert_close(source["input_ids"], original)
        self.assertEqual(self.source.meta_info["temperature"], 1)

    def test_scalar_positions_and_missing_user_delimiter(self):
        self.source.batch["position_ids"] = self.source.batch["position_ids"][:, 0]
        trial = build_draft_opsd_batch(self.source, Tokenizer(), [0], ["Polarity."])
        mask = trial.batch["attention_mask"].bool()
        expected = torch.arange(mask.sum())
        torch.testing.assert_close(trial.batch["position_ids"][mask], expected)
        self.source.batch["input_ids"][0, :8] = 7
        with self.assertRaisesRegex(ValueError, "closing user turn"):
            build_draft_opsd_batch(self.source, Tokenizer(), [0], ["Polarity."])
