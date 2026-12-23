"""Check the real Draft recipe against installed vLLM configuration on CPU.

Run with CUDA_VISIBLE_DEVICES='' and unittest discovery. Only local model
metadata is read: no engine, model weights, CUDA allocation, or graph capture
is created. Passing these checks does not replace a GPU graph-replay smoke test.
"""

import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from vllm.config import (
    CacheConfig,
    CompilationConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.config.attention import AttentionConfig
from vllm.model_executor.models.config import (
    HybridAttentionMambaModelConfig,
    Qwen3_5ForConditionalGenerationConfig,
)
from vllm.model_executor.models.registry import ModelRegistry
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec


PROJECT = Path(__file__).resolve().parents[1]


class DraftVllmConfigurationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with initialize_config_dir(
            config_dir=str(PROJECT / "verl/trainer/config"), version_base=None
        ):
            cls.recipe = compose(config_name="emoset_draft_grpo")
        cls.rollout = cls.recipe.actor_rollout_ref.rollout
        model_path = Path(cls.recipe.actor_rollout_ref.model.path)
        if not (model_path / "config.json").is_file():
            raise unittest.SkipTest(f"Local Qwen3.5 metadata required: {model_path}")
        cls.model = ModelConfig(
            model=str(model_path),
            dtype=cls.rollout.dtype,
            max_model_len=cls.rollout.max_model_len,
            enforce_eager=cls.rollout.enforce_eager,
        )
        cls.model_class, _ = ModelRegistry.resolve_model_cls(
            cls.model.architecture, model_config=cls.model
        )

    def make_config(self, *, block_size=None, mamba_block_size=None, **scheduler_overrides):
        rollout = self.rollout
        engine = OmegaConf.to_container(rollout.engine_kwargs.vllm, resolve=True)
        scheduler = {
            "is_encoder_decoder": self.model.is_encoder_decoder,
            "max_model_len": rollout.max_model_len,
            "max_num_batched_tokens": rollout.max_num_batched_tokens,
            "max_num_seqs": rollout.max_num_seqs,
            "enable_chunked_prefill": rollout.enable_chunked_prefill,
            "disable_chunked_mm_input": engine["disable_chunked_mm_input"],
            **scheduler_overrides,
        }
        config = SimpleNamespace(
            model_config=self.model,
            cache_config=CacheConfig(
                block_size=block_size,
                enable_prefix_caching=rollout.enable_prefix_caching,
                mamba_cache_mode=engine["mamba_cache_mode"],
                mamba_block_size=mamba_block_size,
            ),
            parallel_config=ParallelConfig(
                tensor_parallel_size=rollout.tensor_model_parallel_size
            ),
            scheduler_config=SchedulerConfig(**scheduler),
            attention_config=AttentionConfig(),
            compilation_config=CompilationConfig(**engine["compilation_config"]),
            speculative_config=None,
        )
        # Match VllmConfig.try_verify_and_update_config's order. Omitting the
        # Qwen-specific step incorrectly leaves SSM state in BF16 and reports
        # a 288-token block instead of the real FP32-state 544-token minimum.
        Qwen3_5ForConditionalGenerationConfig.verify_and_update_config(config)
        HybridAttentionMambaModelConfig.verify_and_update_config(config)
        VllmConfig.validate_block_size(config)
        VllmConfig.validate_mamba_block_size(config)
        return config

    def mamba_spec(self, config):
        return MambaSpec(
            block_size=config.cache_config.mamba_block_size,
            shapes=self.model_class.get_mamba_state_shape_from_config(config),
            dtypes=self.model_class.get_mamba_state_dtype_from_config(config),
            mamba_cache_mode=config.cache_config.mamba_cache_mode,
        )

    def test_recipe_supports_decode_graphs_and_aligned_prefix_cache(self):
        config = self.make_config()
        cache, compilation = config.cache_config, config.compilation_config
        self.assertFalse(self.model.enforce_eager)
        self.assertTrue(cache.enable_prefix_caching)
        self.assertEqual(cache.mamba_cache_mode, "align")
        self.assertEqual(cache.mamba_ssm_cache_dtype, "float32")
        self.assertEqual((cache.block_size, cache.mamba_block_size), (544, 544))
        self.assertEqual(int(compilation.mode), 0)
        self.assertEqual(str(compilation.cudagraph_mode), "FULL_DECODE_ONLY")
        self.assertEqual(str(compilation.cudagraph_mode.decode_mode()), "FULL")
        self.assertEqual(str(compilation.cudagraph_mode.mixed_mode()), "NONE")
        self.assertEqual(
            compilation.cudagraph_capture_sizes,
            list(self.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes),
        )
        self.assertEqual(max(compilation.cudagraph_capture_sizes), self.rollout.max_num_seqs)
        self.assertFalse(compilation.pass_config.fuse_allreduce_rms)
        spec = self.mamba_spec(config)
        self.assertEqual(
            GDNAttentionMetadataBuilder.get_cudagraph_support(config, spec),
            AttentionCGSupport.UNIFORM_BATCH,
        )
        attention = FullAttentionSpec(
            block_size=1,
            num_kv_heads=self.model.get_num_kv_heads(config.parallel_config),
            head_size=self.model.get_head_size(),
            dtype=self.model.dtype,
        )
        self.assertEqual(spec.page_size_bytes, 1085440)
        self.assertEqual(attention.page_size_bytes, 2048)
        self.assertEqual(cache.mamba_page_size_padded, 1114112)
        print("DRAFT_VLLM_CPU_CONFIG " + json.dumps({
            "train_batch_size": self.recipe.data.train_batch_size,
            "max_num_seqs": self.rollout.max_num_seqs,
            "max_num_batched_tokens": self.rollout.max_num_batched_tokens,
            "compilation_mode": int(compilation.mode),
            "cudagraph_mode": str(compilation.cudagraph_mode),
            "capture_sizes": compilation.cudagraph_capture_sizes,
            "prefix_caching": cache.enable_prefix_caching,
            "mamba_cache_mode": cache.mamba_cache_mode,
            "mamba_ssm_cache_dtype": cache.mamba_ssm_cache_dtype,
            "effective_block_size": cache.block_size,
            "mamba_raw_page_bytes": spec.page_size_bytes,
            "mamba_padded_page_bytes": cache.mamba_page_size_padded,
            "gpu_engine_initialized": False,
        }), flush=True)

    def test_explicit_small_blocks_do_not_bypass_hybrid_alignment(self):
        for requested in (16, 128, 256, 512):
            with self.subTest(requested=requested):
                config = self.make_config(block_size=requested, mamba_block_size=128)
                self.assertEqual(config.cache_config.block_size, 544)
                self.assertEqual(config.cache_config.mamba_block_size, 544)

    def test_short_common_prefix_has_no_reusable_full_mamba_block(self):
        config = self.make_config()
        spec = self.mamba_spec(config)
        hit = object()
        # Only cache storage is mocked; run the installed MambaManager's real
        # lookup. KVCacheManager reserves the last prompt token for logits, so
        # even a 544-token request has max_cache_hit_length=543.
        pool = Mock()
        pool.get_cached_block.return_value = (hit,)
        for prefix_length in (100, 400, 526, 543, 544):
            with self.subTest(prefix_length=prefix_length):
                blocks = MambaManager.find_longest_cache_hit(
                    block_hashes=[b"same-image-and-token-prefix"],
                    max_length=prefix_length - 1,
                    kv_cache_group_ids=[0],
                    block_pool=pool,
                    kv_cache_spec=spec,
                    use_eagle=False,
                    alignment_tokens=spec.block_size,
                )
                self.assertEqual(blocks, ([],))
                pool.get_cached_block.assert_not_called()
        blocks = MambaManager.find_longest_cache_hit(
            block_hashes=[b"same-image-and-token-prefix"],
            max_length=545 - 1,
            kv_cache_group_ids=[0],
            block_pool=pool,
            kv_cache_spec=spec,
            use_eagle=False,
            alignment_tokens=spec.block_size,
        )
        self.assertEqual(blocks, ([hit],))
        pool.get_cached_block.assert_called_once()

    def test_align_rejects_incompatible_chunking_and_token_budget(self):
        for overrides, message in (
            ({"enable_chunked_prefill": False}, "Chunked prefill is required"),
            ({"disable_chunked_mm_input": True}, "Chunked MM input is required"),
            ({"max_num_batched_tokens": 543}, "max_num_batched_tokens"),
        ):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(AssertionError, message):
                self.make_config(**overrides)


if __name__ == "__main__":
    unittest.main()
