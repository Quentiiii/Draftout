"""CPU checks for the 2B flat, tree and stagewise advantage ablations."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from emotion_grpo.draft_training import DraftTrainingController
from verl.protocol import DataProto


def grpo_config(drafts):
    return {"advantage_mode": "grpo", "num_drafts": drafts, "num_continuations_per_draft": 4 // drafts}


def leaves(branches=2):
    # Two interleaved images, each with four leaves. Only the first image
    # has reward variance. Its first leaf succeeds and the other three fail.
    uid = ["a", "b"] * 4
    draft = [i // 2 // branches for i in range(8)]
    branch = [(i // 2) % branches for i in range(8)]
    responses = torch.tensor([[10 + d, 20 + b, 99, 0] for d, b in zip(draft, branch, strict=True)])
    scores = torch.zeros_like(responses, dtype=torch.float32)
    scores[0, 2] = 1
    scores[1::2, 2] = 1
    return DataProto.from_dict(
        tensors={"responses": responses, "response_mask": responses.ne(0).long(),
                 "token_level_scores": scores, "token_level_rewards": scores.clone()},
        non_tensors={"uid": uid, "image_id": uid, "draft_id": draft,
                     "branch_id": branch, "draft_token_count": [1] * 8},
    )


class AblationAdvantageTests(unittest.TestCase):
    def test_flat_and_tree_use_ordinary_grpo_on_every_active_token(self):
        for drafts in (4, 2):
            with self.subTest(drafts=drafts):
                controller = DraftTrainingController(grpo_config(drafts))
                self.assertIsNone(controller.estimator)
                controller.begin_session(0)
                batch = leaves(branches=4 // drafts)
                for step in (20, 21):
                    controller.prepare_batch(batch, step)
                    self.assertEqual(batch.meta_info["draft_rollout"], step > 20)
                    self.assertTrue(all(info["draft_grpo_warmup"] == (step <= 20)
                                        for info in batch.non_tensor_batch["extra_info"]))
                    result, metrics = controller.compute_advantage(batch, step)
                    # Image a has mean .25 and sample std .5. Image b is constant.
                    scores = torch.tensor([1.5, 0, -.5, 0, -.5, 0, -.5, 0], dtype=torch.bfloat16)
                    expected = scores[:, None] * batch.batch["response_mask"]
                    for key in ("advantages", "returns"):
                        torch.testing.assert_close(result.batch[key], expected, atol=0, rtol=0)
                    self.assertEqual(metrics["draft/warmup"], float(step <= 20))
                    self.assertNotIn("draft/s", metrics)

    def test_fixed_shrink_disables_vs_and_preserves_the_sd_switch(self):
        for alpha in (0., .05):
            with self.subTest(alpha=alpha):
                controller = DraftTrainingController({"shrink_min": 1., "opsd_alpha": alpha})
                controller.begin_session(0)
                with patch.object(controller, "_adjust_analysis", return_value={}) as adjust:
                    batch, metrics = controller.compute_advantage(leaves(), 21)
                self.assertEqual(adjust.call_count, int(alpha > 0))
                self.assertEqual(metrics["draft/s"], 1.)
                expected = torch.tensor([[.25, .5, .5, 0], [.25, -.5, -.5, 0],
                                         [-.25, 0, 0, 0], [-.25, 0, 0, 0]], dtype=torch.bfloat16)
                torch.testing.assert_close(batch.batch["returns"][::2], expected, atol=0, rtol=0)
        controller = DraftTrainingController({})
        controller.begin_session(0)
        _, metrics = controller.compute_advantage(leaves(), 21)
        self.assertAlmostEqual(metrics["draft/s"], .1, delta=.001)

    def test_resume_distinguishes_grpo_layouts_and_legacy_sae(self):
        configs = [{}, grpo_config(2), grpo_config(4)]
        with tempfile.TemporaryDirectory() as directory:
            for source in configs:
                controller = DraftTrainingController(source)
                controller.save(directory, 25)
                state = json.loads((Path(directory) / controller.state_filename).read_text())
                self.assertEqual(state["estimator"] is None, source.get("advantage_mode") == "grpo")
                for target in configs:
                    with self.subTest(source=source, target=target):
                        restored = DraftTrainingController(target)
                        if source == target:
                            restored.load(directory, 25)
                        else:
                            with self.assertRaisesRegex(ValueError, "mismatch"):
                                restored.load(directory, 25)

    def test_incompatible_advantage_settings_fail_early(self):
        for config in ({"advantage_mode": "typo"}, {**grpo_config(4), "advantage_mode": "sae"},
                       {**grpo_config(2), "opsd_alpha": .05}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                DraftTrainingController(config)
