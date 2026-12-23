"""Local verl entry point with a CPU preflight for the EmoSet GRPO recipe."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf


def prompt_contract(config: DictConfig | None = None) -> dict:
    """Bind resumable checkpoints to the current prompt and reward semantics."""
    from emotion_grpo.prepare_data import get_prompt

    draft_method = config is not None and config.get("algorithm", {}).get("adv_estimator") == "draft_grpo"
    prompt = get_prompt("draft" if draft_method else "grpo")

    contract = {
        "schema_version": 1,
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "reward": "single_boxed_correct_label_0_or_1_v1",
    }
    if draft_method:
        draft = config.draft_grpo
        contract.update({
            "schema_version": 2,
            "method": "draft_grpo_v1",
            "invalid_draft_policy": "all_suffix_preserve_sample_v1",
            "reward": "single_boxed_correct_label_0_or_1_v1",
            "warmup": {
                "steps_per_launch": draft.warmup_steps,
                "on_resume": draft.get("warmup_on_resume", False),
                "adv_estimator": "grpo",
                "reward": "strict_angles_correct_label_0_or_1_v1",
            },
            "draft_grpo": {key: draft[key] for key in (
                "num_drafts", "num_continuations_per_draft", "ema_beta", "shrink_min", "eps",
            )},
        })
        if draft.get("advantage_mode", "sae") == "grpo":
            contract["draft_grpo"]["advantage_mode"] = "grpo"
            contract["draft_grpo"]["norm_adv_by_std_in_grpo"] = True
    if config is not None and config.get("emor3_alignment", False):
        contract.update({
            "schema_version": 4 if draft_method else 3,
            "method": "draft_grpo_emor3_hparams_v1" if draft_method else "ordinary_grpo_emor3_hparams_v1",
            "alignment": emor3_alignment_summary(config),
        })
    if draft_method and config.draft_grpo.get("opsd_alpha", 0.0):
        contract["draft_grpo"]["analysis_opsd"] = {
            "method": "polarity_then_fine_v1",
            "alpha": config.draft_grpo.opsd_alpha,
        }
    return contract


def check_checkpoint_prompt(config: DictConfig) -> dict:
    """Reject old/unknown-prompt checkpoints before creating any GPU workers."""
    expected = prompt_contract(config)
    directory = Path(config.trainer.default_local_dir).expanduser().resolve()
    mode = config.trainer.resume_mode
    has_checkpoints = any(directory.glob("global_step_*"))
    if mode == "disable" and has_checkpoints:
        raise FileExistsError(
            f"Checkpoints already exist in {directory}; set trainer.resume_mode=auto to resume "
            "or choose a new trainer.experiment_name."
        )
    sources = [(directory, mode == "auto" and has_checkpoints)]
    if mode == "resume_path":
        value = config.trainer.get("resume_from_path")
        if not isinstance(value, str) or not value:
            raise ValueError("trainer.resume_from_path must identify a checkpoint step directory.")
        checkpoint = Path(value).expanduser().resolve()
        if not checkpoint.is_dir() or not checkpoint.name.startswith("global_step_"):
            raise ValueError(f"Expected an existing global_step_* checkpoint directory: {checkpoint}")
        sources.append((checkpoint.parent, True))
    for source, required in sources:
        path = source / "prompt_contract.json"
        if not path.is_file():
            if required:
                raise ValueError(
                    f"Cannot resume checkpoints without a prompt contract: {source}. "
                    "Use a new trainer.experiment_name to train with the current prompt."
                )
            continue
        saved = json.loads(path.read_text(encoding="utf-8"))
        comparable = saved
        # Resume warmup is a launch policy, not part of the saved estimator.
        # Old contracts omitted on_resume (and always warmed up); permit this
        # one policy to change while still checking every other contract field.
        if (expected["schema_version"] in (2, 4) and isinstance(saved, dict)
                and isinstance(saved.get("warmup"), dict)):
            comparable = {**saved, "warmup": {**saved["warmup"], "on_resume": expected["warmup"]["on_resume"]}}
        if comparable != expected:
            raise ValueError(
                f"Checkpoint prompt/reward contract does not match the current recipe: {path}. "
                "Use a new trainer.experiment_name."
            )
    if expected["schema_version"] in (2, 4):
        checkpoint = None
        if mode == "resume_path":
            checkpoint = Path(config.trainer.resume_from_path).expanduser().resolve()
        elif mode == "auto" and has_checkpoints:
            tracker = directory / "latest_checkpointed_iteration.txt"
            if not tracker.is_file():
                raise ValueError(f"Draft checkpoints exist without a latest checkpoint tracker: {directory}")
            try:
                step = int(tracker.read_text(encoding="utf-8").strip())
            except ValueError as error:
                raise ValueError(f"Invalid latest checkpoint tracker: {tracker}") from error
            if step < 0:
                raise ValueError(f"Invalid latest checkpoint step: {step}")
            checkpoint = directory / f"global_step_{step}"
        if checkpoint is not None:
            state_path = checkpoint / "draft_advantage_state.json"
            if not checkpoint.is_dir() or not state_path.is_file():
                raise ValueError(f"Cannot resume draft GRPO without EMA state: {state_path}")
    return expected


def rollout_execution_summary(config: DictConfig) -> dict:
    """Describe engine optimizations separately from the algorithm contract."""
    rollout = config.actor_rollout_ref.rollout
    engine = rollout.get("engine_kwargs", {}).get("vllm", {}) or {}
    compilation = engine.get("compilation_config", {}) or {}
    note = "disabled"
    if rollout.enable_prefix_caching:
        note = (
            "Only complete aligned blocks can be reused. The CPU audit of local Qwen3.5-2B found "
            "544-token blocks; confirm the engine's resolved block size. Short shared prefixes may have zero hits. Inspect "
            "continuation_cached_tokens in rollout JSONL; null means unavailable."
        )
        if config.get("internvl", False):
            note = "InternVL uses standard attention KV blocks."
    return {
        "enforce_eager": rollout.enforce_eager,
        "cudagraph_mode": "NONE" if rollout.enforce_eager else compilation.get("cudagraph_mode", "default"),
        "cudagraph_capture_sizes": list(compilation.get("cudagraph_capture_sizes", [])),
        "enable_prefix_caching": rollout.enable_prefix_caching,
        "mamba_cache_mode": engine.get("mamba_cache_mode", "none"),
        "prefix_cache_note": note,
    }


def emor3_alignment_summary(config: DictConfig) -> dict:
    """Record the reverse-alignment experiment without changing its task reward."""
    actor = config.actor_rollout_ref.actor
    rollout = config.actor_rollout_ref.rollout
    reference = config.actor_rollout_ref.ref
    method_description = (
        f"Draft prompt, {config.draft_grpo.num_drafts} x {config.draft_grpo.num_continuations_per_draft} "
        "branching and segmented advantages; "
        "strict-format correctness during warmup, then binary boxed correctness."
        if config.algorithm.adv_estimator == "draft_grpo" else
        "Ordinary GRPO prompt and binary correctness reward; no reflection generations or rewards."
    )
    return {
        "reference_recipe": "emo-r3/examples/qwen3_5_2b_emoset.yaml",
        "optimizer": OmegaConf.to_container(actor.optim, resolve=True),
        "actor_strategy": actor.strategy,
        "actor_mixed_precision": OmegaConf.to_container(actor.fsdp_config.mixed_precision, resolve=True),
        "reference_mixed_precision": OmegaConf.to_container(reference.fsdp_config.mixed_precision, resolve=True),
        "kl_loss_coef": actor.kl_loss_coef,
        "kl_loss_type": actor.kl_loss_type,
        "clip_ratio_low": actor.clip_ratio_low,
        "clip_ratio_high": actor.clip_ratio_high,
        "clip_ratio_c": actor.clip_ratio_c,
        "loss_agg_mode": actor.loss_agg_mode,
        "use_precomputed_old_log_probs": actor.use_rollout_log_probs,
        "images_per_step": config.data.train_batch_size,
        "responses_per_image": rollout.n,
        "micro_batch_size": actor.ppo_micro_batch_size_per_gpu,
        "validation_batch_size": config.data.val_batch_size,
        "validation_sampling": OmegaConf.to_container(rollout.val_kwargs, resolve=True),
        "rollout_execution": rollout_execution_summary(config),
        "implementation_differences": [
            method_description,
            "Draftout uses async rollout; EMO-R3 uses sync rollout.",
            "Draftout's FSDP reference uses CPUOffload; EMO-R3 manually offloads reference parameters.",
        ],
    }


def check_config(config: DictConfig) -> None:
    """Validate the actual verl configs before creating any Ray/GPU workers."""
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import omega_conf_to_dataclass, validate_config

    actor = config.actor_rollout_ref.actor
    rollout = config.actor_rollout_ref.rollout
    if rollout.enable_prefix_caching and not config.get("internvl", False):
        engine = rollout.get("engine_kwargs", {}).get("vllm", {}) or {}
        if engine.get("mamba_cache_mode") != "align":
            raise ValueError("Qwen3.5 prefix caching requires explicit mamba_cache_mode=align.")
        if not rollout.enable_chunked_prefill or engine.get("disable_chunked_mm_input", False):
            raise ValueError("Qwen3.5 align prefix caching requires chunked prefill and chunked MM input.")
    estimator = config.algorithm.adv_estimator
    if estimator not in ("grpo", "draft_grpo") or actor.policy_loss.loss_mode != "vanilla":
        raise ValueError("This entry point requires GRPO/draft GRPO advantages and vanilla clipped policy loss.")
    if estimator == "draft_grpo":
        from emotion_grpo.draft_shape import draft_group_size
        from emotion_grpo.draft_training import get_advantage_mode, get_opsd_alpha

        draft = config.get("draft_grpo")
        if draft is None:
            raise ValueError("Draft GRPO requires the draft_grpo configuration.")
        get_opsd_alpha(draft)
        mode = get_advantage_mode(draft)
        group_size = draft_group_size(
            draft.get("num_drafts"), draft.get("num_continuations_per_draft"), advantage_mode=mode
        )
        if rollout.n != group_size:
            raise ValueError(
                f"Draft GRPO requires rollout.n={group_size} for "
                f"{draft.num_drafts} drafts x {draft.num_continuations_per_draft} continuations."
            )
        if draft.get("warmup_steps") != 20:
            raise ValueError("Draft GRPO requires warmup_steps=20 for fresh-run warmup.")
        if not isinstance(draft.get("warmup_on_resume", False), bool):
            raise ValueError("Draft GRPO requires a boolean warmup_on_resume.")
        for key in ("ema_beta", "shrink_min", "eps"):
            value = draft.get(key)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Draft GRPO requires a finite {key}.")
        if not 0 <= draft.ema_beta < 1 or not 0 <= draft.shrink_min <= 1 or draft.eps <= 0:
            raise ValueError("Draft GRPO requires ema_beta in [0,1), shrink_min in [0,1], and eps > 0.")
        if config.algorithm.norm_adv_by_std_in_grpo != (mode == "grpo"):
            raise ValueError("Only the ordinary GRPO advantage controls use group standardization.")
        expected_manager = "emotion_grpo.draft_rollout.DraftAgentLoopManager"
        if rollout.agent.get("agent_loop_manager_class") != expected_manager:
            raise ValueError(f"Draft GRPO requires rollout.agent.agent_loop_manager_class={expected_manager}.")
        if rollout.name != "vllm" or rollout.mode != "async":
            raise ValueError("Draft GRPO uses the existing async vLLM rollout path.")
        if config.custom_reward_function.name != "compute_draft_score":
            raise ValueError("Draft GRPO requires custom_reward_function.name=compute_draft_score.")
    elif config.custom_reward_function.name != "compute_grpo_score":
        raise ValueError("Ordinary GRPO requires custom_reward_function.name=compute_grpo_score.")
    if rollout.n < 2 or not rollout.do_sample or rollout.temperature <= 0:
        raise ValueError("GRPO requires at least two sampled answers per image and temperature > 0.")
    aligned = config.get("emor3_alignment", False)
    use_reference_policy = need_reference_policy(config)
    if need_critic(config) or config.reward_model.enable:
        raise ValueError("These GRPO recipes require critic and reward model disabled.")
    if aligned:
        if not actor.use_kl_loss or actor.kl_loss_coef <= 0 or config.algorithm.use_kl_in_reward:
            raise ValueError("EMO-R3 parameter alignment requires positive actor KL loss without KL in rewards.")
        # Check the same socket limit that Ray enforces during Node creation.
        # This needs no Ray cluster or GPU, so --check catches launch-path errors.
        from ray._common.utils import get_ray_temp_dir
        from ray._private.utils import validate_socket_filepath

        temp_dir = config.ray_kwargs.ray_init.get("_temp_dir") or get_ray_temp_dir()
        socket_path = str(
            Path(temp_dir).absolute()
            / "session_2000-01-01_00-00-00_000000_2147483647"
            / "sockets" / "plasma_store"
        )
        try:
            validate_socket_filepath(socket_path)
        except OSError as error:
            raise ValueError(
                f"Ray temporary directory is too long for Unix sockets: {temp_dir}. "
                "Set RAY_TMPDIR to a shorter path such as /tmp/grpo_emor3."
            ) from error
    elif use_reference_policy:
        raise ValueError("This recipe uses correctness only, with KL, critic and reward model disabled.")
    if actor.entropy_coeff != 0:
        raise ValueError("This recipe uses no entropy bonus.")
    # Qwen3.5 needs separate batch rows for independent recurrent states.
    # Single-sample unpadding remains an option for smaller-memory devices.
    if (
        actor.use_dynamic_bsz
        or rollout.log_prob_use_dynamic_bsz
        or actor.ulysses_sequence_parallel_size != 1
        or actor.fsdp_config.ulysses_sequence_parallel_size != 1
    ):
        raise ValueError("This Qwen3.5 recipe requires fixed micro batches and SP=1.")
    actor_micro_batch = actor.ppo_micro_batch_size_per_gpu
    log_prob_micro_batch = rollout.log_prob_micro_batch_size_per_gpu
    if not actor_micro_batch or not log_prob_micro_batch or min(actor_micro_batch, log_prob_micro_batch) < 1:
        raise ValueError("Set positive per-GPU actor and log-prob micro batch sizes.")
    if config.actor_rollout_ref.model.use_remove_padding:
        if actor_micro_batch != 1 or log_prob_micro_batch != 1:
            raise ValueError("Qwen3.5 remove_padding=true requires micro batches=1 to avoid cross-sample packing.")
    elif min(actor_micro_batch, log_prob_micro_batch) < 2:
        # Transformers 5.5 only applies the recurrent padding mask for B > 1.
        raise ValueError("Padded Qwen3.5 forwards require micro batches >= 2; for batch 1 enable remove_padding.")
    if use_reference_policy:
        reference = config.actor_rollout_ref.ref
        ref_micro_batch = reference.log_prob_micro_batch_size_per_gpu
        if reference.log_prob_use_dynamic_bsz or not ref_micro_batch:
            raise ValueError("The Qwen3.5 reference requires a fixed positive per-GPU micro batch size.")
        expected_min = 1 if config.actor_rollout_ref.model.use_remove_padding else 2
        if ref_micro_batch < expected_min or (
            config.actor_rollout_ref.model.use_remove_padding and ref_micro_batch != 1
        ):
            raise ValueError("Reference micro batches must follow the same Qwen3.5 padding rules as the actor.")
    if rollout.max_model_len < config.data.max_prompt_length + config.data.max_response_length:
        raise ValueError("rollout.max_model_len must cover max_prompt_length + max_response_length.")
    if config.trainer.n_gpus_per_node < 1:
        raise ValueError("At least one GPU must be configured, including when checking the recipe on CPU.")
    if config.trainer.n_gpus_per_node % rollout.tensor_model_parallel_size:
        raise ValueError("The GPU count must be divisible by rollout tensor parallel size.")
    world_size = config.trainer.n_gpus_per_node * config.trainer.nnodes
    for name, size, micro_batch in (
        ("actor mini batch", actor.ppo_mini_batch_size * rollout.n, actor_micro_batch),
        ("log-prob batch", config.data.train_batch_size * rollout.n, log_prob_micro_batch),
    ):
        if size % (world_size * micro_batch):
            raise ValueError(
                f"{name} ({size} answers) must be divisible by GPU count ({world_size}) "
                f"* per-GPU micro batch ({micro_batch}); adjust the batch size or GPU count."
            )
    if use_reference_policy:
        if config.data.train_batch_size * rollout.n % (world_size * ref_micro_batch):
            raise ValueError("The reference micro batch size must divide the response batch across GPUs.")
    validate_config(config, use_reference_policy=use_reference_policy, use_critic=False)
    omega_conf_to_dataclass(rollout)


def check_data(config: DictConfig) -> dict:
    """Exercise real parquet loading, image processing, templates and rewards."""
    from emotion_eval.data import LABELS
    from emotion_grpo.prepare_data import DEFAULT_TRAIN_SIZE, get_prompt
    from verl.trainer.ppo.reward import get_custom_reward_fn
    from verl.utils import hf_processor, hf_tokenizer
    from verl.utils.dataset.rl_dataset import RLHFDataset

    model_path = Path(config.actor_rollout_ref.model.path).expanduser().resolve()
    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(f"Local model directory is missing config.json: {model_path}")
    model_config = json.loads((model_path / "config.json").read_text())
    internvl = config.get("internvl", False)
    expected_type = "internvl" if internvl else "qwen3_5"
    if model_config.get("model_type") != expected_type:
        raise ValueError(f"Expected {expected_type} weights at {model_path}.")
    tokenizer = hf_tokenizer(str(model_path), trust_remote_code=False)
    processor = hf_processor(str(model_path), trust_remote_code=False, use_fast=True)
    if internvl:
        from verl.utils.internvl import internvl_images, internvl_inputs, is_internvl

        if not is_internvl(processor) or model_config["vision_config"]["patch_size"] != [config.data.image_patch_size] * 2:
            raise ValueError("Expected the native InternVL processor and a matching image patch size.")
    elif processor is None or processor.image_processor.patch_size != config.data.image_patch_size:
        raise ValueError("The dataset image_patch_size must match the model's image processor.")
    reward_fn = get_custom_reward_fn(config)
    if reward_fn is None:
        raise ValueError("A correctness reward function must be configured.")

    draft_method = config.algorithm.adv_estimator == "draft_grpo"
    prompt_style = "draft" if draft_method else "grpo"
    result = {"model": str(model_path), "prompt_style": prompt_style, "splits": {}}
    if draft_method:
        result["method"] = "draft_grpo_v1"
        result["advantage_mode"] = config.draft_grpo.get("advantage_mode", "sae")
        result["layout"] = [config.draft_grpo.num_drafts, config.draft_grpo.num_continuations_per_draft]
        if config.draft_grpo.get("opsd_alpha", 0.0):
            result["analysis_opsd"] = prompt_contract(config)["draft_grpo"]["analysis_opsd"]
    expected_prompt = get_prompt(prompt_style).removeprefix("<image>\n")
    split_ids = {}
    for split, paths in (("train", config.data.train_files), ("val", config.data.val_files)):
        dataset = RLHFDataset(paths, tokenizer, config.data, processor)
        if split == "train" and len(dataset) != DEFAULT_TRAIN_SIZE:
            raise ValueError(f"Expected exactly {DEFAULT_TRAIN_SIZE:,} training examples; found {len(dataset)}.")
        if not len(dataset):
            raise ValueError(f"{split} is empty.")
        if split == "train" and len(dataset) % config.data.train_batch_size:
            raise ValueError(
                f"train_batch_size must divide {len(dataset):,} so verl's drop_last skips no training images."
            )
        seen_labels = set()
        ids = set()
        prompt_lengths = []
        # Read every row; process one real image for every class in each split.
        for index in range(len(dataset)):
            row = dataset[index]
            label = row["reward_model"]["ground_truth"]
            if label not in LABELS["emoset"]:
                raise ValueError(f"Unknown ground truth in {split}[{index}]: {label}")
            messages = row["raw_prompt"]
            text = "".join(
                part["text"] for message in messages for part in message["content"] if part["type"] == "text"
            ).strip()
            if text != expected_prompt:
                raise ValueError(
                    f"{split}[{index}] uses an outdated or different prompt; regenerate the GRPO parquet files."
                )
            images = [part for message in messages for part in message["content"] if part["type"] == "image"]
            if len(images) != 1:
                raise ValueError(f"{split}[{index}] must contain exactly one image.")
            image_path = Path(images[0]["image"]).resolve()
            if not image_path.is_file() or image_path in ids:
                raise ValueError(f"Missing or duplicate image in {split}: {image_path}")
            ids.add(image_path)
            if label in seen_labels:
                continue
            seen_labels.add(label)
            if internvl:
                pil_images, videos = internvl_images(messages), None
            else:
                pil_images, videos = asyncio.run(
                    dataset.process_vision_info(messages, image_patch_size=config.data.image_patch_size, config=config.data)
                )
            if videos:
                raise ValueError("EmoSet must contain images only.")
            rendered = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, **config.data.apply_chat_template_kwargs
            )
            if str(image_path) in rendered or image_path.name in rendered:
                raise ValueError("Image paths must not be exposed in the model's text prompt.")
            if internvl:
                inputs = internvl_inputs(processor, rendered, pil_images)
            else:
                inputs = processor(text=[rendered], images=pil_images, return_tensors="pt")
            length = inputs.input_ids.shape[-1]
            if length > config.data.max_prompt_length:
                raise ValueError(f"{split}[{index}] prompt length {length} exceeds max_prompt_length.")
            if not internvl:
                rope_kwargs = {"image_grid_thw": inputs.image_grid_thw}
                if "mm_token_type_ids" in inputs:
                    rope_kwargs["mm_token_type_ids"] = inputs.mm_token_type_ids
                processor.get_rope_index(
                    input_ids=inputs.input_ids, attention_mask=inputs.attention_mask, **rope_kwargs
                )
            prompt_lengths.append(length)
            plan = "Examine the facial expression and the surrounding scene."
            analysis = "The visible scene supports the selected emotion."
            correct_answer = f"<draft>{plan}</draft>\n{analysis}\n\\boxed{{{label}}}"
            wrong_label = next(candidate for candidate in LABELS["emoset"] if candidate != label)
            wrong_answer = f"<draft>{plan}</draft>\n{analysis}\n\\boxed{{{wrong_label}}}"
            old_draft_answer = f"<draft>{analysis}</draft>\\boxed{{{label}}}"
            plain_answer = f"{analysis}\n\\boxed{{{label}}}"
            reward_cases = [
                (correct_answer, 1.0, {}), (wrong_answer, 0.0, {}),
                (old_draft_answer, 1.0, {}), (label, 0.0, {}),
                (plain_answer, 1.0, {}), (f"\\boxed{{{label}}}", 1.0, {}),
                (correct_answer + f"\\boxed{{{label}}}", 0.0, {}),
            ]
            if draft_method:
                reward_cases.extend([
                    (correct_answer, 1.0, {"draft_grpo_warmup": True}),
                    (wrong_answer, 0.0, {"draft_grpo_warmup": True}),
                    (old_draft_answer, 0.0, {"draft_grpo_warmup": True}),
                    (plain_answer, 0.0, {"draft_grpo_warmup": True}),
                    (f"\\boxed{{{label}}}", 0.0, {"draft_grpo_warmup": True}),
                ])
            for answer, expected, reward_context in reward_cases:
                score = reward_fn(
                    data_source=row["data_source"], solution_str=answer, ground_truth=label,
                    extra_info=reward_context,
                )
                if draft_method:
                    if not isinstance(score, dict) or not {"score", "task_reward", "format_valid"} <= score.keys():
                        raise ValueError("Draft correctness reward must report score, task_reward, and format_valid.")
                    if any(score[key] not in (0.0, 1.0) for key in ("score", "task_reward", "format_valid")):
                        raise ValueError("Draft correctness and format diagnostics must be binary.")
                if isinstance(score, dict):
                    score = score["score"]
                if score != expected:
                    raise ValueError("Correctness reward contract failed.")
        split_ids[split] = ids
        result["splits"][split] = {
            "count": len(dataset),
            "processed_images": len(prompt_lengths),
            "max_checked_prompt_tokens": max(prompt_lengths),
        }
    if split_ids["train"] & split_ids["val"]:
        raise ValueError("Training and validation image paths overlap.")
    return result


@hydra.main(config_path="../verl/trainer/config", config_name="emoset_grpo", version_base=None)
def main(config: DictConfig) -> None:
    import torch

    check_config(config)
    contract = check_checkpoint_prompt(config)
    if not config.dry_run:
        expected = config.trainer.n_gpus_per_node
        if not torch.cuda.is_available() or torch.cuda.device_count() < expected:
            raise RuntimeError(
                f"Training needs {expected} visible CUDA GPUs; found {torch.cuda.device_count()}. "
                "Use scripts/run_emoset_grpo.sh --check for CPU validation."
            )
    result = check_data(config)
    result["rollout_execution"] = rollout_execution_summary(config)
    if config.get("emor3_alignment", False):
        result["emor3_alignment"] = emor3_alignment_summary(config)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if config.dry_run:
        print("CPU preflight passed. Model weights, GPU rollout and distributed training were not exercised.")
        return
    checkpoint_dir = Path(config.trainer.default_local_dir).expanduser().resolve()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    contract_path = checkpoint_dir / "prompt_contract.json"
    temporary = contract_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(contract, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(contract_path)
    OmegaConf.save(config, checkpoint_dir / "resolved_config.yaml", resolve=True)
    from verl.trainer.main_ppo import run_ppo

    run_ppo(config)


if __name__ == "__main__":
    main()
