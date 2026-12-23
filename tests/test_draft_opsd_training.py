"""Exercise module two through the Draft controller and the distributed scoring adapter."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import torch
from omegaconf import OmegaConf

from emotion_grpo.draft_training import DraftTrainingController
from emotion_grpo.train import check_checkpoint_prompt, prompt_contract
from verl.protocol import DataProto
from verl.trainer.ppo.ray_trainer import RayPPOTrainer


class Tokenizer:
    pieces = ["<pad>", "<|im_end|>", "question", "assistant", "<draft>a</draft>",
              "<draft>b</draft>", "evidence", r"\boxed{Amusement}", r"\boxed{Fear}",
              r"\boxed{Contentment}", " The correct emotional polarity is positive.",
              " The correct emotion label is Amusement."]
    pad_token_id = 0
    all_special_ids = [0, 1]

    def convert_tokens_to_ids(self, token):
        return self.pieces.index(token)

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        assert text == self.pieces[10] or text == self.pieces[10] + self.pieces[11]
        return [10] if text == self.pieces[10] else [10, 11]

    def decode(self, ids, skip_special_tokens=True, clean_up_tokenization_spaces=False):
        return "".join(self.pieces[i] for i in ids if not skip_special_tokens or i not in self.all_special_ids)


def leaves():
    # Rewards disagree within each draft. All four rows have nonzero suffix A.
    responses = torch.tensor([[4, 6, 7, 1], [4, 6, 8, 1], [5, 6, 9, 1], [5, 6, 7, 1]])
    prompts = torch.tensor([[0, 2, 1, 3]] * 4)
    ids = torch.cat((prompts, responses), dim=1)
    mask = ids.ne(0).long()
    scores = torch.zeros(4, 4)
    scores[[0, 3], -1] = 1
    return DataProto.from_dict(
        tensors={"prompts": prompts, "responses": responses, "input_ids": ids,
                 "attention_mask": mask, "position_ids": (mask.cumsum(-1) - 1).clamp_min(0),
                 "response_mask": torch.ones_like(responses), "token_level_scores": scores,
                 "token_level_rewards": scores.clone(), "old_log_probs": torch.full((4, 4), -17.)},
        non_tensors={"uid": ["im"] * 4, "image_id": ["im"] * 4, "draft_id": [0, 0, 1, 1],
                     "branch_id": [0, 1, 0, 1], "draft_token_count": [1] * 4,
                     "reward_model": [{"ground_truth": "Amusement"}] * 4},
    )


class DraftOPSDTrainingTests(unittest.TestCase):
    def test_eight_leaves_reach_the_teacher_after_grpo_warmup(self):
        controller = DraftTrainingController({"num_continuations_per_draft": 4, "opsd_alpha": .05})
        controller.begin_session(0)
        batch = leaves().repeat(repeat_times=2, interleave=True)
        batch.non_tensor_batch["branch_id"] = np.tile(np.arange(4), 2)
        batch = batch[np.array([7, 0, 4, 2, 5, 1, 6, 3])]
        warmup_scorer = Mock(side_effect=AssertionError("Unexpected teacher forward during warmup"))
        controller.compute_advantage(batch, 20, tokenizer=Tokenizer(), score_prompts=warmup_scorer)
        warmup_scorer.assert_not_called()
        self.assertEqual(controller.estimator.num_updates, 0)

        def score(teacher):
            # Two incorrect-polarity responses reuse their cached base likelihood.
            self.assertEqual(len(teacher), 14)
            values = teacher.batch["prompts"].eq(11).any(-1).float()
            return values[:, None].expand_as(teacher.batch["responses"])

        scored, metrics = controller.compute_advantage(
            batch, 21, tokenizer=Tokenizer(), score_prompts=score, base_log_probs=batch.batch["old_log_probs"],
        )
        self.assertEqual(metrics["draft/opsd_scored_rows"], 8)
        self.assertEqual(metrics["draft/opsd_adjusted_tokens"], 8)
        changed = scored.batch["advantages"] != scored.batch["returns"]
        self.assertTrue(changed[:, 1].all())
        self.assertFalse(changed[:, [0, 2, 3]].any())

    def test_same_actor_branch_scores_feed_original_ppo_batch(self):
        for reuse_actor_base in (True, False):
            with self.subTest(reuse_actor_base=reuse_actor_base):
                controller = DraftTrainingController({"opsd_alpha": .05})
                controller.begin_session(0)
                # Deliberately permute rollouts as the trainer's load balancing does.
                batch = leaves()[np.array([2, 0, 3, 1])]
                inputs = batch.batch["input_ids"].clone()
                old = batch.batch["old_log_probs"].clone()
                calls = []

                def score(teacher):
                    prompts = teacher.batch["prompts"]
                    pol, fine = prompts.eq(10).any(-1), prompts.eq(11).any(-1)
                    predictions = teacher.batch["responses"][:, 2]
                    calls.extend(zip(predictions.tolist(), pol.tolist(), fine.tolist(), strict=True))
                    # Correct polarity gets fine - pol = -2. Wrong polarity gets pol - base = +1.
                    values = -3. + pol.float() - 2 * fine.float()
                    return values[:, None].expand_as(teacher.batch["responses"])

                base = torch.full_like(old, -3.) if reuse_actor_base else None
                batch, metrics = controller.compute_advantage(
                    batch, 21, tokenizer=Tokenizer(), score_prompts=score, base_log_probs=base,
                )
                self.assertEqual(len(calls), 7 if reuse_actor_base else 8)
                for pred, pol, fine in calls:
                    self.assertFalse(pred == 8 and fine)
                    self.assertFalse(pred != 8 and not pol)
                self.assertEqual(metrics["draft/opsd_scored_rows"], 4)
                torch.testing.assert_close(batch.batch["input_ids"], inputs)
                torch.testing.assert_close(batch.batch["old_log_probs"], old)
                advantages, original = batch.batch["advantages"], batch.batch["returns"].float()
                torch.testing.assert_close(advantages[:, [0, 2, 3]], original[:, [0, 2, 3]])
                d = torch.where(batch.batch["responses"][:, 2] == 8, 1., -2.)
                expected = original[:, 1] + .05 * original[:, 1].abs() * d.tanh()
                torch.testing.assert_close(advantages[:, 1], expected)

    def test_warmup_zero_alpha_and_zero_suffix_adv_skip_teacher(self):
        for alpha, step in ((.05, 20), (0., 21), (.05, 21)):
            with self.subTest(alpha=alpha, step=step):
                controller = DraftTrainingController({"opsd_alpha": alpha})
                controller.begin_session(0)
                batch = leaves()
                if alpha and step == 21:
                    batch.batch["token_level_scores"].zero_()
                score = Mock(side_effect=AssertionError("Unexpected teacher forward"))
                batch, _ = controller.compute_advantage(batch, step, tokenizer=Tokenizer(), score_prompts=score)
                score.assert_not_called()
                torch.testing.assert_close(batch.batch["advantages"], batch.batch["returns"])

    def test_partial_condition_batch_has_no_singleton_rank_microbatch(self):
        trainer = RayPPOTrainer.__new__(RayPPOTrainer)
        trainer.config = OmegaConf.create({"actor_rollout_ref": {"rollout": {"log_prob_micro_batch_size_per_gpu": 4}}})
        trainer.actor_rollout_wg = Mock()
        trainer._get_dp_size = Mock(return_value=2)
        for count, expected_padded in ((1, 4), (6, 6), (9, 12), (16, 16)):
            with self.subTest(count=count):
                rows = torch.arange(count).reshape(-1, 1).float()
                batch = DataProto.from_dict(tensors={"old_log_probs": rows})

                def score(padded, *, calculate_entropy):
                    self.assertFalse(calculate_entropy)
                    self.assertEqual(len(padded), expected_padded)
                    return padded, 0

                trainer._compute_old_log_prob = score
                torch.testing.assert_close(trainer._score_draft_prompts(batch), rows)

    def test_resume_contract_distinguishes_alpha_and_accepts_old_baseline(self):
        import json

        with tempfile.TemporaryDirectory() as directory:
            config = OmegaConf.create({
                "algorithm": {"adv_estimator": "draft_grpo"},
                "draft_grpo": {**DraftTrainingController({}).estimator.config, "warmup_steps": 20},
                "trainer": {"default_local_dir": directory, "resume_mode": "auto"},
            })
            path = Path(directory) / "prompt_contract.json"
            path.write_text(json.dumps(prompt_contract(config)))
            config.draft_grpo.opsd_alpha = 0.
            check_checkpoint_prompt(config)
            config.draft_grpo.opsd_alpha = .05
            with self.assertRaisesRegex(ValueError, "contract"):
                check_checkpoint_prompt(config)
            path.write_text(json.dumps(prompt_contract(config)))
            check_checkpoint_prompt(config)
            config.draft_grpo.opsd_alpha = .1
            with self.assertRaisesRegex(ValueError, "contract"):
                check_checkpoint_prompt(config)
