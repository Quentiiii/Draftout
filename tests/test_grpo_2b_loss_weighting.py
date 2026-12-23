"""Compare the distributed actor update to the actual single-rank GRPO update on CPU."""
import math
import tempfile
import unittest
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel

from verl import DataProto
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.workers.actor.dp_actor import DataParallelPPOActor
from verl.workers.config.actor import FSDPActorConfig


class Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.table = torch.nn.Embedding(8, 8)
        torch.nn.init.zeros_(self.table.weight)

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(logits=self.table(input_ids))


def make_batch():
    generator = torch.Generator().manual_seed(43)
    tokens = torch.randint(8, (32, 17), generator=generator)
    lengths = torch.randint(1, 13, (32,), generator=generator)
    prompt_lengths = torch.randint(1, 6, (32,), generator=generator)
    mask = torch.arange(12) < lengths[:, None]
    prompts = torch.arange(5) >= (5 - prompt_lengths[:, None])
    old_log_probs = -math.log(8) + torch.randn((32, 12), generator=generator) * 0.25
    return DataProto.from_dict(tensors={
        "row": torch.arange(32),
        "input_ids": tokens,
        "attention_mask": torch.cat([prompts, mask], dim=1).long(),
        "position_ids": torch.arange(17).expand(32, -1),
        "responses": tokens[:, -12:],
        "response_mask": mask.float(),
        "old_log_probs": old_log_probs,
        "ref_log_prob": old_log_probs + 0.4,
        "advantages": torch.randn((32, 1), generator=generator).expand(-1, 12),
    }, meta_info={"temperature": 1.0, "pad_token_id": 0})


def balance(batch, world_size, aligned):
    # This is the driver's config, before FSDP normalizes sizes on each worker.
    config = OmegaConf.create({
        "actor_rollout_ref": {"actor": {"align_dp_microbatch_token_mean": aligned,
            "ppo_micro_batch_size_per_gpu": 16 // world_size, "ppo_mini_batch_size": 8},
            "rollout": {"n": 4}},
        "data": {"train_batch_size": 8},
    })
    trainer = SimpleNamespace(config=config, actor_rollout_wg=None, _get_dp_size=lambda *_: world_size)
    RayPPOTrainer._balance_batch(trainer, batch, metrics={})
    return batch


def update(batch, world_size, aligned, *, kl_only=False):
    model = Policy()
    policy = DistributedDataParallel(model) if world_size == 2 else model
    config = FSDPActorConfig(
        rollout_n=4, ppo_mini_batch_size=32 // world_size, ppo_micro_batch_size_per_gpu=16 // world_size,
        ppo_epochs=1, self_distillation=None, use_torch_compile=False, calculate_entropy=True,
        entropy_coeff=0.0, use_kl_loss=True, kl_loss_coef=0.01, kl_loss_type="low_var_kl",
        use_rollout_log_probs=True, loss_agg_mode="token-mean", clip_ratio_low=0.2,
        clip_ratio_high=0.3, clip_ratio_c=3.0, align_dp_microbatch_token_mean=aligned,
    )
    if kl_only:
        batch.batch["advantages"] = torch.zeros_like(batch.batch["advantages"])
    with ExitStack() as stack:
        for function, result in [
            ("verl.workers.actor.dp_actor.get_device_name", "cpu"),
            ("verl.workers.actor.dp_actor.get_device_id", torch.device("cpu")),
            ("verl.utils.profiler.performance.get_torch_device", torch.cpu),
            ("verl.utils.torch_functional.FLAH_ATTN_CROSS_ENTROPY_LOSS_AVAILABLE", False),
            ("verl.utils.torch_functional.NPU_CROSS_ENTROPY_LOSS_AVAILABLE", False),
        ]:
            stack.enter_context(patch(function, result) if isinstance(result, bool) else patch(function, return_value=result))
        actor = DataParallelPPOActor(config, policy, torch.optim.SGD(policy.parameters(), lr=1.0))
        metrics = actor.update_policy(batch)
    reported_losses = torch.tensor([metrics[k] for k in ("actor/pg_loss", "actor/kl_loss", "actor/entropy")])
    if world_size == 2:
        dist.all_reduce(reported_losses)
        reported_losses /= world_size
    # Initial weights are zero, so one unclipped SGD step at lr=1 gives -gradient.
    return -model.table.weight.detach(), reported_losses


def verify_rank(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=60))
    try:
        reference_order = balance(make_batch(), 1, False).batch["row"]
        distributed_order = balance(make_batch(), 2, True).batch["row"]
        torch.testing.assert_close(distributed_order, reference_order)
        for empty_micro, kl_only in [(False, False), (True, False), (False, True)]:
            def layout(size, aligned):
                batch = make_batch()
                if empty_micro:
                    # The first 8 rows on rank zero have no scored tokens, but
                    # its logical single-rank group of 16 has valid tokens.
                    batch.batch["response_mask"][reference_order[:8]] = 0
                ordered = balance(batch, size, aligned)
                return ordered.chunk(2)[rank] if size == 2 else ordered

            expected, reference_metrics = update(layout(1, False), 1, False, kl_only=kl_only)
            actual, metrics = update(layout(2, True), 2, True, kl_only=kl_only)
            assert expected.abs().max().item() > 1e-7
            torch.testing.assert_close(actual, expected, rtol=5e-6, atol=2e-8)
            torch.testing.assert_close(metrics, reference_metrics, rtol=5e-6, atol=2e-8)
            if not empty_micro and not kl_only:
                # Negative control: original dual-rank recipe on identical rollouts.
                legacy, _ = update(layout(2, False), 2, False)
                assert (legacy - expected).abs().max().item() > 1e-5
    finally:
        dist.destroy_process_group()


class TwoRankLossWeightingTest(unittest.TestCase):
    def test_gradient_matches_one_rank_including_kl_and_empty_microbatch(self):
        with tempfile.TemporaryDirectory() as directory:
            uri = (Path(directory) / "rendezvous").as_uri()
            torch.multiprocessing.spawn(verify_rank, args=(uri,), nprocs=2, join=True)


if __name__ == "__main__":
    unittest.main()
