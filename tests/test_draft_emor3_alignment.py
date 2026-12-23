"""CPU integration checks for Draft training with the EMO-R3 hyperparameters."""

import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hydra import compose, initialize_config_dir
import numpy as np
from omegaconf import OmegaConf
import torch

from emotion_grpo.draft_training import DraftTrainingController
from emotion_grpo.train import check_checkpoint_prompt, check_config, prompt_contract
from verl import DataProto
from verl.workers.actor.dp_actor import DataParallelPPOActor
from verl.workers.config.actor import FSDPActorConfig


PROJECT = Path(__file__).resolve().parents[1]
LAUNCHER = PROJECT / "scripts/run_emoset_draft_grpo_emor3_aligned.sh"


class DraftEmor3ConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with initialize_config_dir(config_dir=str(PROJECT / "verl/trainer/config"), version_base=None):
            cls.aligned = compose(config_name="emoset_draft_grpo_emor3_aligned")
            cls.ordinary_aligned = compose(config_name="emoset_grpo_emor3_aligned")
            cls.original_draft = compose(config_name="emoset_draft_grpo")

    def test_shared_hyperparameters_match_ordinary_emor3_alignment(self):
        # Compare the resolved sections, including inherited defaults, rather
        # than duplicating the hyperparameter values in a second fixture.
        for section in ("actor", "model", "ref"):
            with self.subTest(section=section):
                self.assertEqual(
                    OmegaConf.to_container(self.aligned.actor_rollout_ref[section], resolve=True),
                    OmegaConf.to_container(self.ordinary_aligned.actor_rollout_ref[section], resolve=True),
                )
        current = OmegaConf.to_container(self.aligned.actor_rollout_ref.rollout, resolve=True)
        reference = OmegaConf.to_container(self.ordinary_aligned.actor_rollout_ref.rollout, resolve=True)
        manager = current["agent"].pop("agent_loop_manager_class")
        self.assertEqual(manager, "emotion_grpo.draft_rollout.DraftAgentLoopManager")
        self.assertEqual(current, reference)
        for field in ("train_batch_size", "val_batch_size", "max_prompt_length", "max_response_length"):
            self.assertEqual(self.aligned.data[field], self.ordinary_aligned.data[field])
        self.assertEqual(self.aligned.draft_grpo, self.original_draft.draft_grpo)
        self.assertEqual(self.aligned.algorithm.adv_estimator, "draft_grpo")
        self.assertFalse(self.aligned.algorithm.norm_adv_by_std_in_grpo)
        self.assertEqual(self.aligned.custom_reward_function.name, "compute_draft_score")
        self.assertEqual(self.aligned.data.train_files, self.original_draft.data.train_files)
        self.assertFalse(self.aligned.actor_rollout_ref.rollout.enable_prefix_caching)

    def test_kl_is_allowed_for_aligned_draft_only(self):
        with patch.dict(os.environ, {"RAY_TMPDIR": "/data/xiyan.zhao/work/.ray_de"}):
            check_config(self.aligned)
            check_config(self.original_draft)
        changed = copy.deepcopy(self.original_draft)
        changed.actor_rollout_ref.actor.use_kl_loss = True
        changed.actor_rollout_ref.actor.kl_loss_coef = 0.01
        with self.assertRaises(ValueError):
            check_config(changed)
        self.assertFalse(self.original_draft.actor_rollout_ref.actor.use_kl_loss)

    def test_aligned_contract_keeps_draft_semantics_and_rejects_old_checkpoint(self):
        current, original = prompt_contract(self.aligned), prompt_contract(self.original_draft)
        self.assertEqual(current["schema_version"], 4)
        self.assertEqual(current["method"], "draft_grpo_emor3_hparams_v1")
        for field in ("prompt", "reward", "warmup", "draft_grpo", "invalid_draft_policy"):
            self.assertEqual(current[field], original[field])
        self.assertIn("alignment", current)
        with tempfile.TemporaryDirectory(prefix="draft-emor3-old-") as directory:
            root = Path(directory)
            checkpoint = root / "global_step_25"
            checkpoint.mkdir()
            (checkpoint / "draft_advantage_state.json").write_text("{}")
            (root / "latest_checkpointed_iteration.txt").write_text("25")
            (root / "prompt_contract.json").write_text(json.dumps(original))
            changed = copy.deepcopy(self.aligned)
            changed.trainer.default_local_dir = directory
            changed.trainer.resume_mode = "auto"
            with self.assertRaisesRegex(ValueError, "contract does not match"):
                check_checkpoint_prompt(changed)

    def test_schema4_resume_still_requires_draft_ema_state(self):
        with tempfile.TemporaryDirectory(prefix="draft-emor3-resume-") as directory:
            root = Path(directory)
            checkpoint = root / "global_step_25"
            checkpoint.mkdir()
            (root / "latest_checkpointed_iteration.txt").write_text("25")
            (root / "prompt_contract.json").write_text(json.dumps(prompt_contract(self.aligned)))
            for mode in ("auto", "resume_path"):
                changed = copy.deepcopy(self.aligned)
                changed.trainer.default_local_dir = directory
                changed.trainer.resume_mode = mode
                changed.trainer.resume_from_path = str(checkpoint) if mode == "resume_path" else None
                state = checkpoint / "draft_advantage_state.json"
                state.unlink(missing_ok=True)
                with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "without EMA state"):
                    check_checkpoint_prompt(changed)
                state.write_text("{}")
                self.assertEqual(check_checkpoint_prompt(changed), prompt_contract(changed))


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = torch.nn.Embedding(16, 16)
        torch.nn.init.zeros_(self.projection.weight)

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(logits=self.projection(input_ids))


def leaf_batch():
    # The two successful leaves share one draft; the unsuccessful leaves share
    # another. Draft advantages are nonzero only on the duplicated prefixes.
    responses = torch.tensor([[2, 3, 4, 9, 0], [2, 3, 5, 6, 9],
                              [7, 8, 4, 9, 0], [7, 8, 5, 6, 9]])
    mask = (responses != 0).long()
    input_ids = torch.cat([torch.ones((4, 2), dtype=torch.long), responses], dim=1)
    scores = torch.zeros((4, 5))
    scores[0, 3] = scores[1, 4] = 1
    return DataProto.from_dict(
        tensors={
            "responses": responses, "response_mask": mask,
            "input_ids": input_ids,
            "attention_mask": torch.cat([torch.ones((4, 2), dtype=torch.long), mask], dim=1),
            "position_ids": torch.arange(7).expand(4, -1),
            "token_level_scores": scores, "token_level_rewards": scores.clone(),
            "old_log_probs": torch.full((4, 5), -math.log(16) - 0.2),
            "ref_log_prob": torch.full((4, 5), -math.log(16) + 0.5),
        },
        non_tensors={
            "image_id": np.array(["image"] * 4, dtype=object),
            "uid": np.array(["image"] * 4, dtype=object),
            "draft_id": np.array([0, 0, 1, 1], dtype=object),
            "branch_id": np.array([0, 1, 0, 1], dtype=object),
            "draft_token_count": np.array([2] * 4, dtype=object),
        },
        meta_info={"temperature": 1.0, "pad_token_id": 0},
    )


class DraftEmor3ActorTests(unittest.TestCase):
    def test_warmup_and_draft_advantages_reach_actor_with_reference_kl(self):
        for step in (20, 21):
            with (
                self.subTest(step=step),
                patch("torch.distributed.get_rank", return_value=0),
                patch("verl.workers.actor.dp_actor.get_device_name", return_value="cpu"),
                patch("verl.workers.actor.dp_actor.get_device_id", return_value=torch.device("cpu")),
                patch("verl.utils.profiler.performance.get_torch_device", return_value=torch.cpu),
                patch("verl.utils.torch_functional.FLAH_ATTN_CROSS_ENTROPY_LOSS_AVAILABLE", False),
                patch("verl.utils.torch_functional.NPU_CROSS_ENTROPY_LOSS_AVAILABLE", False),
            ):
                controller = DraftTrainingController({})
                controller.begin_session(0)
                batch, draft_metrics = controller.compute_advantage(leaf_batch(), step)
                advantages = batch.batch["advantages"].clone()
                self.assertEqual(draft_metrics["draft/warmup"], float(step <= 20))
                if step == 21:
                    self.assertEqual(torch.count_nonzero(advantages[:, 2:]).item(), 0)
                    self.assertEqual(torch.count_nonzero(advantages[:, :2]).item(), 8)
                    self.assertEqual(controller.estimator.num_updates, 1)
                config = FSDPActorConfig(
                    rollout_n=4, ppo_mini_batch_size=4, ppo_micro_batch_size_per_gpu=2,
                    ppo_epochs=1, self_distillation=None, use_torch_compile=False,
                    calculate_entropy=False, entropy_coeff=0.0, use_kl_loss=True,
                    kl_loss_coef=0.01, kl_loss_type="low_var_kl", use_rollout_log_probs=True,
                    loss_agg_mode="token-mean", clip_ratio_low=0.2, clip_ratio_high=0.3, clip_ratio_c=3.0,
                )
                model = TinyPolicy()
                actor = DataParallelPPOActor(config, model, torch.optim.SGD(model.parameters(), lr=0.1))
                before = model.projection.weight.detach().clone()
                with patch.object(actor, "_forward_micro_batch", wraps=actor._forward_micro_batch) as forward:
                    metrics = actor.update_policy(batch)
                seen = torch.cat([call.args[0]["advantages"] for call in forward.call_args_list])
                torch.testing.assert_close(seen, advantages)
                torch.testing.assert_close(batch.batch["advantages"], advantages)
                self.assertAlmostEqual(metrics["actor/ppo_kl"], -0.2, places=5)
                self.assertAlmostEqual(metrics["actor/kl_loss"], math.exp(0.5) - 1.5, places=5)
                self.assertGreater(metrics["actor/grad_norm"], 0)
                self.assertFalse(torch.equal(before, model.projection.weight.detach()))


class DraftEmor3LauncherTests(unittest.TestCase):
    def test_gpu2_launcher_uses_draft_prompt_and_cpu_check_hides_gpu(self):
        with tempfile.TemporaryDirectory(prefix="draft emor3 launcher ") as directory:
            root = Path(directory)
            calls_path, fake_python = root / "calls.jsonl", root / "fake-python"
            fake_python.write_text(
                f"#!{sys.executable}\n"
                "import json, os, sys\n"
                "with open(os.environ['LAUNCHER_CALL_LOG'], 'a') as f:\n"
                " f.write(json.dumps({'args':sys.argv[1:], 'gpu':os.environ.get('CUDA_VISIBLE_DEVICES'), "
                "'ray_tmpdir':os.environ.get('RAY_TMPDIR')})+'\\n')\n"
            )
            fake_python.chmod(0o755)
            env = os.environ.copy()
            for name in ("CUDA_VISIBLE_DEVICES", "RAY_TMPDIR", "BATCH_SIZE", "GRADIENT_ACCUMULATION_STEPS", "ROLLOUT_N"):
                env.pop(name, None)
            env.update(
                PYTHON_BIN=str(fake_python), LAUNCHER_CALL_LOG=str(calls_path),
                DATA_DIR=str(root / "data"), MODEL_PATH=str(root / "model"), EMOSET_ROOT=str(root / "dataset"),
                DRAFT_EMOR3_TRAIN_LOG=str(root / "train.log"),
            )
            for mode in ([], ["--check"]):
                with self.subTest(mode=mode):
                    calls_path.unlink(missing_ok=True)
                    result = subprocess.run(["bash", str(LAUNCHER), *mode], cwd=PROJECT, env=env,
                                            capture_output=True, text=True, timeout=10)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    calls = [json.loads(line) for line in calls_path.read_text().splitlines()]
                    self.assertEqual(len(calls), 2)
                    prepare, train = calls
                    self.assertEqual(prepare["gpu"], "2")
                    self.assertEqual(prepare["args"][prepare["args"].index("--prompt-style") + 1], "draft")
                    self.assertEqual(train["args"][train["args"].index("--config-name") + 1],
                                     "emoset_draft_grpo_emor3_aligned")
                    self.assertEqual(train["gpu"], "" if mode else "2")
                    self.assertEqual("dry_run=true" in train["args"], bool(mode))
                    self.assertIn("data.train_batch_size=8", train["args"])
                    self.assertEqual(train["ray_tmpdir"], "/data/xiyan.zhao/work/.ray_de")
                    from ray._private.utils import validate_socket_filepath

                    socket = Path(train["ray_tmpdir"]) / "ray" / (
                        "session_2026-11-18_12-00-00_000000_2147483647"
                    ) / "sockets/plasma_store"
                    validate_socket_filepath(str(socket))


if __name__ == "__main__":
    unittest.main()
