"""CPU checks for ordinary GRPO using the original EMO-R3 hyperparameters."""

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
from omegaconf import OmegaConf
import torch

from emotion_grpo.train import check_checkpoint_prompt, check_config, prompt_contract
from verl import DataProto
from verl.workers.actor.dp_actor import DataParallelPPOActor
from verl.workers.config.actor import FSDPActorConfig


PROJECT = Path(__file__).resolve().parents[1]
LAUNCHER = PROJECT / "scripts/run_emoset_grpo_emor3_aligned.sh"
REFERENCE = PROJECT.parent / "emo-r3/examples/qwen3_5_2b_emoset.yaml"


class Emor3AlignedConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with initialize_config_dir(config_dir=str(PROJECT / "verl/trainer/config"), version_base=None):
            cls.base = compose(config_name="emoset_grpo")
            cls.aligned = compose(config_name="emoset_grpo_emor3_aligned")

    def test_composed_recipe_matches_original_emor3_parameters(self):
        if not REFERENCE.is_file():
            self.skipTest("The neighboring original EMO-R3 recipe is needed for this cross-repository audit.")
        reference = OmegaConf.load(REFERENCE)
        fields = {
            "data.train_batch_size": "data.rollout_batch_size",
            "data.val_batch_size": "data.val_batch_size",
            "data.max_prompt_length": "data.max_prompt_length",
            "data.max_response_length": "data.max_response_length",
            "actor_rollout_ref.actor.ppo_mini_batch_size": "worker.actor.global_batch_size",
            "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": "worker.actor.micro_batch_size_per_device_for_update",
            "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": "worker.actor.micro_batch_size_per_device_for_experience",
            "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu": "worker.actor.micro_batch_size_per_device_for_experience",
            "actor_rollout_ref.actor.optim.lr": "worker.actor.optim.lr",
            "actor_rollout_ref.actor.optim.weight_decay": "worker.actor.optim.weight_decay",
            "actor_rollout_ref.actor.optim.betas": "worker.actor.optim.betas",
            "actor_rollout_ref.actor.use_kl_loss": "algorithm.use_kl_loss",
            "actor_rollout_ref.actor.kl_loss_coef": "algorithm.kl_coef",
            "actor_rollout_ref.actor.kl_loss_type": "algorithm.kl_penalty",
            "actor_rollout_ref.actor.clip_ratio_low": "worker.actor.clip_ratio_low",
            "actor_rollout_ref.actor.clip_ratio_high": "worker.actor.clip_ratio_high",
            "actor_rollout_ref.actor.clip_ratio_c": "worker.actor.clip_ratio_dual",
            "actor_rollout_ref.actor.ppo_epochs": "worker.actor.ppo_epochs",
            "actor_rollout_ref.actor.grad_clip": "worker.actor.max_grad_norm",
            "actor_rollout_ref.rollout.n": "worker.rollout.n",
            "actor_rollout_ref.rollout.temperature": "worker.rollout.temperature",
            "actor_rollout_ref.rollout.top_p": "worker.rollout.top_p",
            "actor_rollout_ref.rollout.top_k": "worker.rollout.top_k",
            "actor_rollout_ref.rollout.max_model_len": "worker.rollout.max_model_len",
            "actor_rollout_ref.rollout.gpu_memory_utilization": "worker.rollout.gpu_memory_utilization",
            "actor_rollout_ref.rollout.enforce_eager": "worker.rollout.enforce_eager",
            "actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config": "worker.rollout.engine_kwargs.compilation_config",
            "actor_rollout_ref.rollout.val_kwargs.temperature": "worker.rollout.val_override_config.temperature",
            "actor_rollout_ref.rollout.val_kwargs.top_p": "worker.rollout.val_override_config.top_p",
            "actor_rollout_ref.rollout.val_kwargs.n": "worker.rollout.val_override_config.n",
            "trainer.total_epochs": "trainer.total_epochs",
            "trainer.test_freq": "trainer.val_freq",
            "trainer.save_freq": "trainer.save_freq",
        }
        for actual, expected in fields.items():
            with self.subTest(field=actual):
                self.assertEqual(OmegaConf.select(self.aligned, actual), OmegaConf.select(reference, expected))
        for role in ("actor", "ref"):
            for dtype in ("param", "reduce", "buffer"):
                self.assertEqual(
                    OmegaConf.select(self.aligned, f"actor_rollout_ref.{role}.fsdp_config.mixed_precision.{dtype}_dtype"),
                    OmegaConf.select(reference, f"worker.{role}.fsdp.mp_{dtype}_dtype"),
                )
        self.assertEqual(self.aligned.actor_rollout_ref.actor.loss_agg_mode,
                         {"token": "token-mean", "seq": "seq-mean-token-mean"}[reference.worker.actor.loss_avg_mode])
        self.assertTrue(self.aligned.actor_rollout_ref.actor.optim.override_optimizer_config.fused)
        self.assertTrue(self.aligned.actor_rollout_ref.actor.use_rollout_log_probs)
        self.assertFalse(self.aligned.actor_rollout_ref.rollout.calculate_log_probs)
        self.assertFalse(self.aligned.algorithm.rollout_correction.bypass_mode)

    def test_new_recipe_allows_reference_without_changing_ordinary_grpo(self):
        check_config(self.aligned)
        check_config(self.base)
        self.assertFalse(self.base.actor_rollout_ref.actor.use_kl_loss)
        self.assertEqual(self.base.custom_reward_function, self.aligned.custom_reward_function)
        self.assertEqual(self.base.data.train_files, self.aligned.data.train_files)
        self.assertEqual(prompt_contract(self.base)["prompt"], prompt_contract(self.aligned)["prompt"])
        self.assertNotEqual(self.base.trainer.default_local_dir, self.aligned.trainer.default_local_dir)
        changed = copy.deepcopy(self.base)
        changed.actor_rollout_ref.actor.use_kl_loss = True
        with self.assertRaises(ValueError):
            check_config(changed)

    def test_invalid_reference_batches_fail_before_gpu_workers(self):
        for value in (None, 1):
            changed = copy.deepcopy(self.aligned)
            changed.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu = value
            with self.subTest(micro_batch=value), self.assertRaises(ValueError):
                check_config(changed)

    def test_cpu_preflight_rejects_long_ray_socket_paths(self):
        with patch.dict(os.environ, {"RAY_TMPDIR": "/data/xiyan.zhao/work/.ray_grpo_emor3_aligned"}):
            with self.assertRaisesRegex(ValueError, "Ray temporary directory is too long"):
                check_config(self.aligned)
        with patch.dict(os.environ, {"RAY_TMPDIR": f"/tmp/grpo_emor3_{os.getuid()}"}):
            check_config(self.aligned)

    def test_baseline_checkpoint_cannot_be_resumed_as_aligned_experiment(self):
        contract = prompt_contract(self.aligned)
        self.assertEqual(contract["schema_version"], 3)
        self.assertEqual(contract["method"], "ordinary_grpo_emor3_hparams_v1")
        with tempfile.TemporaryDirectory(prefix="grpo-aligned-contract-") as directory:
            root = Path(directory)
            (root / "global_step_25").mkdir()
            (root / "prompt_contract.json").write_text(json.dumps(prompt_contract(self.base)))
            changed = copy.deepcopy(self.aligned)
            changed.trainer.default_local_dir = directory
            changed.trainer.resume_mode = "auto"
            with self.assertRaisesRegex(ValueError, "contract does not match"):
                check_checkpoint_prompt(changed)


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = torch.nn.Embedding(8, 8)
        torch.nn.init.zeros_(self.projection.weight)

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(logits=self.projection(input_ids))


class Emor3AlignedActorTests(unittest.TestCase):
    def test_reference_kl_updates_policy_and_preserves_independent_old_log_probs(self):
        # Zero advantages isolate the KL gradient. A deliberately distinct old
        # policy detects accidental substitution of current_log_probs.detach().
        for use_kl in (False, True):
            with (
                self.subTest(use_kl=use_kl),
                patch("torch.distributed.get_rank", return_value=0),
                patch("verl.workers.actor.dp_actor.get_device_name", return_value="cpu"),
                patch("verl.workers.actor.dp_actor.get_device_id", return_value=torch.device("cpu")),
                patch("verl.utils.profiler.performance.get_torch_device", return_value=torch.cpu),
                patch("verl.utils.torch_functional.FLAH_ATTN_CROSS_ENTROPY_LOSS_AVAILABLE", False),
                patch("verl.utils.torch_functional.NPU_CROSS_ENTROPY_LOSS_AVAILABLE", False),
            ):
                config = FSDPActorConfig(
                    rollout_n=2, ppo_mini_batch_size=2, ppo_micro_batch_size_per_gpu=2,
                    ppo_epochs=1, self_distillation=None, use_torch_compile=False,
                    calculate_entropy=False, entropy_coeff=0.0, use_kl_loss=use_kl,
                    kl_loss_coef=0.01, kl_loss_type="low_var_kl", use_rollout_log_probs=True,
                    loss_agg_mode="token-mean", clip_ratio_low=0.2, clip_ratio_high=0.3, clip_ratio_c=3.0,
                )
                model = TinyPolicy()
                actor = DataParallelPPOActor(config, model, torch.optim.SGD(model.parameters(), lr=0.1))
                before = model.projection.weight.detach().clone()
                input_ids = torch.tensor([[1, 2, 3, 4], [1, 2, 5, 6]])
                batch = DataProto.from_dict(
                    tensors={
                        "input_ids": input_ids,
                        "attention_mask": torch.ones_like(input_ids),
                        "position_ids": torch.arange(4).expand(2, -1),
                        "responses": input_ids[:, -2:],
                        "response_mask": torch.ones(2, 2),
                        "old_log_probs": torch.full((2, 2), -math.log(8) - 0.2),
                        "ref_log_prob": torch.full((2, 2), -math.log(8) + 0.5),
                        "advantages": torch.zeros(2, 2),
                    },
                    meta_info={"temperature": 1.0, "pad_token_id": 0},
                )
                metrics = actor.update_policy(batch)
                self.assertAlmostEqual(metrics["actor/ppo_kl"], -0.2, places=5)
                self.assertEqual(torch.equal(before, model.projection.weight.detach()), not use_kl)
                if use_kl:
                    self.assertAlmostEqual(metrics["actor/kl_loss"], math.exp(0.5) - 1.5, places=5)
                    self.assertGreater(metrics["actor/grad_norm"], 0.0)
                else:
                    self.assertEqual(metrics["actor/kl_loss"], 0.0)


class Emor3AlignedLauncherTests(unittest.TestCase):
    def test_default_gpu4_and_cpu_check_keep_grpo_data_and_new_config(self):
        with tempfile.TemporaryDirectory(prefix="grpo aligned launcher ") as temporary_dir:
            temporary = Path(temporary_dir)
            call_log = temporary / "calls.jsonl"
            fake_python = temporary / "fake-python"
            fake_python.write_text(
                f"#!{sys.executable}\n"
                "import json, os, sys\n"
                "with open(os.environ['LAUNCHER_CALL_LOG'], 'a') as stream:\n"
                "    stream.write(json.dumps({'args': sys.argv[1:], 'gpu': os.environ.get('CUDA_VISIBLE_DEVICES'), "
                "'ray_tmpdir': os.environ.get('RAY_TMPDIR')}) + '\\n')\n"
            )
            fake_python.chmod(0o755)
            env = os.environ.copy()
            for name in ("BATCH_SIZE", "GRADIENT_ACCUMULATION_STEPS", "ROLLOUT_N", "CUDA_VISIBLE_DEVICES", "RAY_TMPDIR"):
                env.pop(name, None)
            env.update(
                PYTHON_BIN=str(fake_python), LAUNCHER_CALL_LOG=str(call_log),
                DATA_DIR=str(temporary / "data with spaces"), MODEL_PATH=str(temporary / "model with spaces"),
                EMOSET_ROOT=str(temporary / "dataset with spaces"),
                GRPO_EMOR3_TRAIN_LOG=str(temporary / "train.log"),
            )
            for mode in ([], ["--check"]):
                with self.subTest(mode=mode):
                    call_log.unlink(missing_ok=True)
                    result = subprocess.run(["bash", str(LAUNCHER), *mode], env=env, cwd=PROJECT,
                                            capture_output=True, text=True, timeout=10)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    calls = [json.loads(line) for line in call_log.read_text().splitlines()]
                    self.assertEqual(len(calls), 2)
                    prepare, train = calls
                    self.assertEqual(prepare["gpu"], "4")
                    self.assertEqual(prepare["args"][prepare["args"].index("--prompt-style") + 1], "grpo")
                    self.assertEqual(train["args"][train["args"].index("--config-name") + 1], "emoset_grpo_emor3_aligned")
                    self.assertIn("data.train_batch_size=8", train["args"])
                    self.assertEqual(train["gpu"], "" if mode else "4")
                    self.assertEqual("dry_run=true" in train["args"], bool(mode))
                    # RAY_TMPDIR is only a base: Ray appends /ray/session_.../
                    # sockets/plasma_store. Check the actual exported path with
                    # Ray's own validator, including a longer future PID.
                    from ray._private.utils import validate_socket_filepath

                    self.assertEqual(prepare["ray_tmpdir"], train["ray_tmpdir"])
                    self.assertTrue(train["ray_tmpdir"])
                    for pid in ("3710593", "2147483647"):
                        socket = Path(train["ray_tmpdir"]) / "ray" / (
                            f"session_2026-11-17_20-45-41_828002_{pid}"
                        ) / "sockets/plasma_store"
                        validate_socket_filepath(str(socket))

                    failed_socket = (
                        "/data/xiyan.zhao/work/.ray_grpo_emor3_aligned/ray/"
                        "session_2026-11-17_20-45-41_828002_3710593/sockets/plasma_store"
                    )
                    with self.assertRaisesRegex(OSError, "AF_UNIX path length"):
                        validate_socket_filepath(failed_socket)


if __name__ == "__main__":
    unittest.main()
