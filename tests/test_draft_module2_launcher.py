"""Compose the shell launchers' actual Hydra overrides on CPU."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[1]


class DraftModule2LauncherTest(unittest.TestCase):
    def config(self, *options, alpha=None, launcher="run_emoset_draft_grpo_4b", expected_gpu=None):
        with tempfile.TemporaryDirectory() as tmp:
            executable = Path(tmp) / "python"
            executable.write_text(
                '#!/bin/bash\n'
                'if [[ "$2" == emotion_grpo.prepare_data ]]; then\n'
                '  printf "%s" "$CUDA_VISIBLE_DEVICES" > "$TRAIN_ARGS.gpus"\n'
                'fi\n'
                'if [[ "$2" == emotion_grpo.train ]]; then\n'
                '  printf "%s\\n" "$@" > "$TRAIN_ARGS"\n'
                'fi\n'
            )
            executable.chmod(0o755)
            args_file = Path(tmp) / "args"
            env = dict(os.environ, PYTHON_BIN=str(executable), TRAIN_ARGS=str(args_file),
                       CUDA_VISIBLE_DEVICES="2,3")
            env.pop("OPSD_ALPHA", None)
            if alpha is not None:
                env["OPSD_ALPHA"] = str(alpha)
            subprocess.run(
                ["bash", f"scripts/{launcher}.sh", *options, "--check"],
                cwd=ROOT, env=env, capture_output=True, check=True, timeout=10,
            )
            args = args_file.read_text().splitlines()
            if expected_gpu is not None:
                self.assertEqual(Path(f"{args_file}.gpus").read_text(), expected_gpu)
        with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
            return compose(config_name=args[3], overrides=args[4:])

    def test_default_and_zero_keep_baseline_parameters_and_separate_checkpoints(self):
        baseline = self.config("--lr-2e-6")
        module2 = self.config("--module2")
        ablation = self.config("--module2", alpha=0)
        self.assertEqual(baseline.draft_grpo.get("opsd_alpha", 0), 0)
        self.assertEqual(module2.draft_grpo.opsd_alpha, 0.05)
        self.assertEqual(ablation.draft_grpo.opsd_alpha, 0)
        self.assertEqual(len({c.trainer.default_local_dir for c in (baseline, module2, ablation)}), 3)
        for cfg in (module2, ablation):
            self.assertEqual(cfg.draft_grpo.shrink_min, 0.1)
            self.assertEqual(cfg.actor_rollout_ref.actor.optim.lr, 2e-6)
            self.assertEqual(cfg.actor_rollout_ref.actor.loss_agg_mode, "token-mean")
            self.assertEqual(OmegaConf.to_container(cfg.actor_rollout_ref, resolve=True),
                             OmegaConf.to_container(baseline.actor_rollout_ref, resolve=True))
            self.assertEqual(cfg.data.train_batch_size, 8)
            self.assertEqual(cfg.trainer.n_gpus_per_node, 2)
            self.assertTrue(cfg.dry_run)

    def test_g8_launchers_match_g4_recipe_at_fixed_image_batch(self):
        for size, baseline_launcher, gpu_ids, micro, ranks in (
            ("2b", "run_emoset_draft_grpo_2b_module2", "6", 16, 1),
            ("4b", "run_emoset_draftout_4b", "6,7", 8, 2),
        ):
            with self.subTest(size=size):
                baseline = self.config(launcher=baseline_launcher)
                cfg = self.config(launcher=f"run_emoset_draftout_{size}_g8", expected_gpu=gpu_ids)
                self.assertTrue(cfg.dry_run)
                self.assertEqual(cfg.trainer.n_gpus_per_node, ranks)
                self.assertEqual(cfg.data.train_batch_size, 8)
                self.assertEqual(cfg.draft_grpo.num_drafts, 2)
                self.assertEqual(cfg.draft_grpo.num_continuations_per_draft, 4)
                self.assertEqual(cfg.draft_grpo.opsd_alpha, baseline.draft_grpo.opsd_alpha)
                self.assertEqual(cfg.draft_grpo.shrink_min, baseline.draft_grpo.shrink_min)
                self.assertEqual(cfg.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu, micro)
                self.assertEqual(cfg.actor_rollout_ref.rollout.n, 8)
                self.assertEqual(cfg.data.train_batch_size * cfg.actor_rollout_ref.rollout.n, micro * ranks * 4)
                self.assertEqual(cfg.actor_rollout_ref.actor.rollout_n, 8)
                self.assertEqual(cfg.actor_rollout_ref.ref.rollout_n, 8)
                actor_rollout_ref = OmegaConf.to_container(cfg.actor_rollout_ref, resolve=False)
                actor_rollout_ref["rollout"]["n"] = baseline.actor_rollout_ref.rollout.n
                self.assertEqual(actor_rollout_ref, OmegaConf.to_container(baseline.actor_rollout_ref, resolve=False))
                self.assertNotEqual(cfg.trainer.default_local_dir, baseline.trainer.default_local_dir)
                self.assertIn(f"{size}_g8_2x4", cfg.trainer.default_local_dir)

                matched = self.config("--64k", launcher=f"run_emoset_draftout_{size}_g8", expected_gpu=gpu_ids)
                self.assertEqual(cfg.trainer.total_epochs, 2)
                self.assertEqual(matched.trainer.total_epochs, 1)
                self.assertIsNone(matched.trainer.total_training_steps)
                self.assertEqual(8000 * matched.trainer.total_epochs // matched.data.train_batch_size, 1000)
                self.assertEqual(8000 * matched.trainer.total_epochs * matched.actor_rollout_ref.rollout.n, 64000)
                self.assertTrue(matched.trainer.default_local_dir.endswith("_64k"))
                self.assertNotEqual(matched.trainer.default_local_dir, cfg.trainer.default_local_dir)
