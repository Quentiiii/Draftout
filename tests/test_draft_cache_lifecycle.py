"""CPU checks for weight-safe prefix reuse in the hybrid Draft rollout."""

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from PIL import Image
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.multimodal.hasher import MultiModalHasher
from vllm.platforms import current_platform
from vllm.utils.argparse_utils import FlexibleArgumentParser

from verl.workers.rollout.vllm_rollout import vllm_async_server as server_module
from verl.workers.rollout.vllm_rollout.utils import build_cli_args_from_config


class Config(SimpleNamespace):
    def get(self, key, default=None):
        return getattr(self, key, default)


class CacheLifecycleTest(unittest.IsolatedAsyncioTestCase):
    def make_server(self, enabled=True, node_rank=0, reset_result=True):
        events = []

        async def reset_prefix():
            events.append("prefix")
            return reset_result

        async def reset_encoder():
            events.append("encoder")

        async def wake_worker():
            events.append("update_weights")

        async def sleep_worker():
            events.append("offload")

        server = object.__new__(server_module.vLLMHttpServer)
        server.node_rank = node_rank
        server.rollout_mode = server_module.RolloutMode.HYBRID
        server.config = Config(enable_prefix_caching=enabled)
        server.engine = SimpleNamespace(
            reset_prefix_cache=AsyncMock(side_effect=reset_prefix),
            reset_encoder_cache=AsyncMock(side_effect=reset_encoder),
        )
        server.workers = [SimpleNamespace(
            wake_up=SimpleNamespace(remote=AsyncMock(side_effect=wake_worker)),
            sleep=SimpleNamespace(remote=AsyncMock(side_effect=sleep_worker)),
        )]
        return server, events

    async def test_invalidate_both_weight_dependent_caches_before_weight_update(self):
        server, events = self.make_server()
        await server.wake_up()
        self.assertEqual(events, ["prefix", "encoder", "update_weights"])

    async def test_invalidate_before_gpu_sleep_and_next_update(self):
        server, events = self.make_server()
        await server.sleep()
        await server.wake_up()
        self.assertEqual(events, ["prefix", "encoder", "offload", "prefix", "encoder", "update_weights"])

    async def test_failed_or_unconfirmed_reset_prevents_weight_update_and_sleep(self):
        for result in (False, None):
            for transition in ("wake_up", "sleep"):
                with self.subTest(result=result, transition=transition):
                    server, events = self.make_server(reset_result=result)
                    with self.assertRaisesRegex(RuntimeError, "prefix-cache reset"):
                        await getattr(server, transition)()
                    self.assertEqual(events, ["prefix"])

    async def test_encoder_reset_failure_prevents_weight_update_and_offload(self):
        for transition in ("wake_up", "sleep"):
            with self.subTest(transition=transition):
                server, events = self.make_server()
                server.engine.reset_encoder_cache.side_effect = RuntimeError("encoder failure")
                with self.assertRaisesRegex(RuntimeError, "encoder failure"):
                    await getattr(server, transition)()
                self.assertEqual(events, ["prefix"])

    async def test_missing_encoder_invalidation_api_is_not_silently_ignored(self):
        server, events = self.make_server()
        del server.engine.reset_encoder_cache
        with self.assertRaisesRegex(RuntimeError, "requires vLLM.reset_encoder_cache"):
            await server.wake_up()
        self.assertEqual(events, ["prefix"])

    async def test_non_head_worker_does_not_reset_shared_engine(self):
        server, events = self.make_server(node_rank=1)
        await server.wake_up()
        await server.sleep()
        self.assertEqual(events, ["update_weights", "offload"])

    async def test_prefix_disabled_retains_existing_lifecycle(self):
        server, events = self.make_server(enabled=False, reset_result=None)
        await server.wake_up()
        await server.sleep()
        self.assertEqual(events, ["update_weights", "prefix", "offload"])
        server.engine.reset_encoder_cache.assert_not_awaited()

    async def test_requests_keep_images_and_reusable_prefix_without_per_request_reset(self):
        server, events = self.make_server()
        server.config = Config(enable_prefix_caching=True, max_model_len=2048, response_length=1024,
                               enable_rollout_routing_replay=False)
        server.model_config = SimpleNamespace(processor=None, lora_rank=0)
        requests = []

        async def generate(**kwargs):
            requests.append(kwargs)
            yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=[10, 11], finish_reason="stop")])

        server.engine.generate = generate
        image = Image.new("RGB", (32, 32), "red")
        for request_id in ("first", "continuation"):
            await server.generate([1, 2, 3], {"temperature": 0.7}, request_id, image_data=[image])
        self.assertEqual(events, [])
        self.assertEqual(requests[0]["prompt"], requests[1]["prompt"])
        self.assertIs(requests[0]["prompt"]["multi_modal_data"]["image"][0], image)
        self.assertNotIn("cache_salt", requests[0]["prompt"])

    async def test_engine_cache_counts_preserve_zero_and_unknown(self):
        server, events = self.make_server()
        server.config = Config(enable_prefix_caching=True, max_model_len=2048, response_length=1024,
                               enable_rollout_routing_replay=False)
        server.model_config = SimpleNamespace(processor=None, lora_rank=0)
        missing = object()
        for value in (missing, None, 0, 544):
            with self.subTest(value=value):
                final = SimpleNamespace(outputs=[SimpleNamespace(token_ids=[10], finish_reason="stop")])
                if value is not missing:
                    final.num_cached_tokens = value

                async def generate(**kwargs):
                    yield final

                server.engine.generate = generate
                result = await server.generate([1, 2, 3], {"temperature": 0.7}, "cache-metric")
                expected = None if value is missing else value
                self.assertEqual(result.num_cached_tokens, expected)
                self.assertEqual(result.model_dump()["num_cached_tokens"], expected)
        self.assertEqual(events, [])

    def test_other_backends_can_omit_cache_count(self):
        result = server_module.TokenOutput(token_ids=[1], stop_reason="completed")
        self.assertIsNone(result.num_cached_tokens)


class PrefixHashAndGraphConfigTest(unittest.TestCase):
    def test_image_content_changes_multimodal_hash_but_equivalent_pixels_reuse_it(self):
        first = Image.new("RGB", (32, 32), "red")
        same = first.copy()
        other = Image.new("RGB", (32, 32), "blue")
        hashes = [MultiModalHasher.hash_kwargs(model_id="same-model", image=image)
                  for image in (first, same, other)]
        self.assertEqual(hashes[0], hashes[1])
        self.assertNotEqual(hashes[0], hashes[2])

    def test_graph_and_prefix_settings_survive_real_cli_parser(self):
        with patch.object(current_platform, "device_type", "cpu"):
            parser = AsyncEngineArgs.add_cli_args(FlexibleArgumentParser())
        settings = {
            "enforce_eager": False,
            "enable_prefix_caching": True,
            "compilation_config": {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY",
                                   "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32]},
        }
        args = AsyncEngineArgs.from_cli_args(parser.parse_args(build_cli_args_from_config(settings)))
        self.assertFalse(args.enforce_eager)
        self.assertTrue(args.enable_prefix_caching)
        compilation = args.compilation_config
        self.assertEqual(compilation.mode, 0)
        self.assertEqual(str(compilation.cudagraph_mode), "FULL_DECODE_ONLY")
        self.assertEqual(compilation.cudagraph_capture_sizes, [1, 2, 4, 8, 16, 32])


if __name__ == "__main__":
    unittest.main()
