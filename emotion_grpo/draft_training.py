"""Driver-side draft advantages with fresh-start GRPO warmup and optional rewarmup."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from emotion_grpo.draft_advantage import DraftAdvantageEstimator
from emotion_grpo.draft_shape import draft_group_size


def get_opsd_alpha(config) -> float:
    value = config.get("opsd_alpha", 0.0)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError("draft_grpo.opsd_alpha must be a finite nonnegative number")
    return float(value)


def get_advantage_mode(config) -> str:
    """Choose how to assign credit after the shared GRPO warmup."""
    mode = config.get("advantage_mode", "sae")
    if mode not in ("sae", "grpo"):
        raise ValueError("draft_grpo.advantage_mode must be 'sae' or 'grpo'")
    if mode == "grpo" and get_opsd_alpha(config):
        raise ValueError("GRPO advantage ablations require draft_grpo.opsd_alpha=0")
    if mode == "sae" and config.get("num_continuations_per_draft", 2) == 1:
        raise ValueError("SAE requires at least two continuations per draft")
    return mode


class DraftTrainingController:
    state_filename = "draft_advantage_state.json"

    def __init__(self, config):
        self.warmup_steps = int(config.get("warmup_steps", 20))
        if self.warmup_steps != 20:
            raise ValueError("This recipe requires 20 ordinary GRPO updates when warmup is enabled.")
        self.warmup_on_resume = config.get("warmup_on_resume", False)
        if not isinstance(self.warmup_on_resume, bool):
            raise ValueError("warmup_on_resume must be a bool")
        self.advantage_mode = get_advantage_mode(config)
        if self.advantage_mode == "grpo":
            self.grpo_layout = [config.get("num_drafts", 2), config.get("num_continuations_per_draft", 2)]
            draft_group_size(*self.grpo_layout, advantage_mode="grpo")
            self.estimator = None
        else:
            self.estimator = DraftAdvantageEstimator(config)
        self.opsd_alpha = get_opsd_alpha(config)
        self.session_start_step = None

    def begin_session(self, completed_global_step: int) -> None:
        # Track this launch separately; checkpoint EMA state remains untouched.
        self.session_start_step = int(completed_global_step)

    def is_warmup(self, global_step: int) -> bool:
        if self.session_start_step is None:
            raise RuntimeError("begin_session must be called after checkpoint loading")
        session_step = int(global_step) - self.session_start_step
        if session_step <= 0:
            raise ValueError("Training global_step must follow the resumed checkpoint step")
        if self.session_start_step > 0 and not self.warmup_on_resume:
            return False
        return session_step <= self.warmup_steps

    def prepare_batch(self, batch, global_step: int) -> None:
        warmup = self.is_warmup(global_step)
        batch.meta_info["draft_rollout"] = not warmup
        # RewardManager passes extra_info, not batch.meta_info, to the reward fn.
        # Repeated dataset rows can share dictionaries: never mutate them in place.
        original = batch.non_tensor_batch.get("extra_info", [{} for _ in range(len(batch))])
        extras = np.empty(len(batch), dtype=object)
        extras[:] = [dict(info or {}, draft_grpo_warmup=warmup) for info in original]
        batch.non_tensor_batch["extra_info"] = extras

    @torch.no_grad()
    def compute_advantage(self, batch, global_step: int, *, tokenizer=None, score_prompts=None, base_log_probs=None):
        warmup = self.is_warmup(global_step)
        if warmup or self.advantage_mode == "grpo":
            # Both 4x1 and 2x2 pool all leaves by image uid. Each response
            # receives one score across its entire prefix and continuation.
            from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage

            advantages, returns = compute_grpo_outcome_advantage(
                token_level_rewards=batch.batch["token_level_rewards"],
                response_mask=batch.batch["response_mask"],
                index=batch.non_tensor_batch["uid"],
                norm_adv_by_std_in_grpo=True,
            )
            batch.batch["advantages"] = advantages.to(torch.bfloat16)
            batch.batch["returns"] = returns.to(torch.bfloat16)
            # Ordinary GRPO needs no between/within-draft variance estimates.
            metrics = {}
            if self.advantage_mode == "grpo":
                metrics["draft/grpo_advantage"] = 1.0
        else:
            # Ray gathers *all* rollout workers before this driver-side call.
            # _balance_batch may reorder the leaves; estimator reconstructs IDs.
            batch, metrics = self.estimator.compute(batch, global_batch=True)
            if self.opsd_alpha:
                metrics.update(self._adjust_analysis(batch, tokenizer, score_prompts, base_log_probs))
        metrics.update({
            "draft/warmup": float(warmup),
            "draft/session_step": int(global_step) - self.session_start_step,
        })
        return batch, metrics

    def _adjust_analysis(self, batch, tokenizer, score_prompts, base_log_probs):
        """Score both sides of each needed difference before the first optimizer step."""
        from emotion_grpo.draft_opsd import apply_draft_opsd_advantages, draft_opsd_targets, emotion_polarity
        from emotion_grpo.draft_opsd_prompt import build_draft_opsd_batch

        mask, labels, correct = draft_opsd_targets(batch, tokenizer)
        active = mask & batch.batch["advantages"].ne(0)
        rows = active.any(dim=1).nonzero(as_tuple=True)[0].tolist()
        metrics = {
            "draft/opsd_adjusted_tokens": int(active.sum().item()),
            "draft/opsd_polarity_correct_rows": sum(bool(correct[row]) for row in rows),
            "draft/opsd_scored_rows": len(rows),
        }
        if not rows:
            return metrics

        # Pack the higher-information condition first for each row. Reuse a
        # base score only when it came from the same actor teacher-forcing path.
        upper_hints, lower_rows, lower_hints, cached_rows = [], [], [], []
        for row in rows:
            polarity = f"The correct emotional polarity is {emotion_polarity(labels[row])}."
            if correct[row]:
                upper_hints.append(f"{polarity} The correct emotion label is {labels[row]}.")
                lower_rows.append(row)
                lower_hints.append(polarity)
            else:
                upper_hints.append(polarity)
                if base_log_probs is None:
                    lower_rows.append(row)
                    lower_hints.append(None)
                else:
                    cached_rows.append(row)

        scoring_batch = build_draft_opsd_batch(batch, tokenizer, rows + lower_rows, upper_hints + lower_hints)
        scores = score_prompts(scoring_batch).float()
        if scores.shape != scoring_batch.batch["responses"].shape:
            raise ValueError("Draft OPSD log probabilities must align with the sampled response tokens")
        delta = torch.zeros_like(batch.batch["advantages"], dtype=torch.float32)
        delta[rows] = scores[:len(rows)]
        if lower_rows:
            delta[lower_rows] -= scores[len(rows):]
        if cached_rows:
            delta[cached_rows] -= base_log_probs[cached_rows].float()
        apply_draft_opsd_advantages(batch, active, delta, self.opsd_alpha)
        return metrics

    def save(self, checkpoint_dir, global_step: int) -> None:
        path = Path(checkpoint_dir) / self.state_filename
        payload = {
            "version": 1,
            "global_step": int(global_step),
            "warmup_steps_per_launch": self.warmup_steps,
            "warmup_on_resume": self.warmup_on_resume,
            "estimator": self.estimator.state_dict() if self.estimator is not None else None,
        }
        if self.advantage_mode == "grpo":
            payload.update(advantage_mode="grpo", grpo_layout=self.grpo_layout)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)

    def load(self, checkpoint_dir, global_step: int) -> None:
        path = Path(checkpoint_dir) / self.state_filename
        if not path.is_file():
            raise FileNotFoundError(f"Draft checkpoint is missing EMA state: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (payload.get("version") != 1 or payload.get("global_step") != int(global_step)
                or payload.get("warmup_steps_per_launch") != self.warmup_steps):
            raise ValueError(f"Draft EMA checkpoint metadata mismatch: {path}")
        # warmup_on_resume is a launch policy, not an EMA compatibility field.
        # Older checkpoints omit it; current configuration governs either case.
        if payload.get("advantage_mode", "sae") != self.advantage_mode:
            raise ValueError(f"Draft advantage mode mismatch: {path}")
        if self.advantage_mode == "grpo":
            if payload.get("grpo_layout") != self.grpo_layout or payload.get("estimator", {}) is not None:
                raise ValueError(f"Draft GRPO layout or estimator mismatch: {path}")
        else:
            if not isinstance(payload.get("estimator"), dict):
                raise ValueError(f"Missing SAE estimator state: {path}")
            self.estimator.load_state_dict(payload["estimator"])
