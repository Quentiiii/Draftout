"""Exercise HF and vLLM multimodal preprocessing on CPU, without model weights."""

import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from omegaconf import OmegaConf
from PIL import Image
from vllm.config import ModelConfig
from vllm.multimodal import MULTIMODAL_REGISTRY

from emotion_grpo.prepare_data import get_prompt
from verl.experimental.agent_loop.agent_loop import AgentLoopWorker
from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop
from verl.utils import hf_processor
from verl.utils.internvl import INTERNVL_IMAGE_KWARGS, internvl_images, internvl_vllm_ids
from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer


class InternVLRolloutTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        models = Path(__file__).resolve().parents[2] / "model"
        paths = [models / f"InternVL3_5-2B{name}-HF" for name in ("-Instruct", "")]
        path = next((p for p in paths if (p / "tokenizer.json").is_file()), None)
        if path is None:
            raise unittest.SkipTest("Local InternVL3.5-2B processor metadata required")
        cls.processor = hf_processor(str(path), trust_remote_code=False)
        config = ModelConfig(
            model=str(path), dtype="bfloat16", max_model_len=3072,
            limit_mm_per_prompt={"image": 1, "video": 0}, mm_processor_kwargs=dict(INTERNVL_IMAGE_KWARGS),
        )
        cls.vllm = MULTIMODAL_REGISTRY.create_processor(config)

    async def test_image_and_continuation_match_between_vllm_and_actor(self):
        async def inline_executor(executor, fn, *args):
            return fn(*args)

        self.assertEqual(self.vllm.info.get_max_image_tokens(), 256)
        image = Image.linear_gradient("L").resize((937, 315))
        agent = object.__new__(SingleTurnAgentLoop)
        agent.loop = SimpleNamespace(run_in_executor=inline_executor)
        agent.processor = self.processor
        agent.apply_chat_template_kwargs = {}
        agent.validate = False
        agent.config = OmegaConf.create({"actor_rollout_ref": {"rollout": {"prompt_length": 1024}}, "data": {}})
        worker = object.__new__(AgentLoopWorker)
        worker.processor = self.processor
        for style in ("grpo", "draft"):
            messages = [{"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": get_prompt(style).removeprefix("<image>")},
            ]}]
            media = await agent.process_vision_info(messages)
            prompt = await agent.apply_chat_template(messages, images=media["images"])
            self.assertEqual(prompt.count(self.processor.image_token_id), 256)
            prefix = self.processor.tokenizer.encode("<draft>test</draft>\n") if style == "draft" else []
            ids = prompt + prefix
            output = SimpleNamespace(multi_modal_data=media)
            actor = worker._compute_multi_modal_inputs(output, torch.tensor([ids]))
            mask = torch.tensor([[0, 0] + [1] * len(ids)])
            pos = worker._compute_position_ids(None, mask, actor)
            self.assertEqual(pos.tolist(), [[0, 0] + list(range(len(ids)))])

            async def generate(prompt, sampling_params, ids=ids, actor=actor, **kwargs):
                self.assertEqual(sampling_params.max_tokens, 19)
                sampling_params.update_from_tokenizer(self.vllm.info.get_tokenizer())
                self.assertIn([self.processor.image_token_id], sampling_params.bad_words_token_ids)
                items = self.vllm.info.parse_mm_data(prompt["multi_modal_data"])
                result = self.vllm(prompt["prompt_token_ids"], items)
                self.assertEqual(result["prompt_token_ids"], ids)
                pixels = result["mm_kwargs"].get_data()["pixel_values"]
                self.assertEqual(tuple(pixels.shape), (1, 3, 448, 448))
                self.assertTrue(torch.equal(pixels, actor["pixel_values"].to(pixels.dtype)))
                yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1], finish_reason="stop")])

            server = object.__new__(vLLMHttpServer)
            server.config = OmegaConf.create({
                "max_model_len": len(ids) + 19, "response_length": 128, "enable_rollout_routing_replay": False,
            })
            server.model_config = SimpleNamespace(processor=self.processor, lora_rank=0)
            server.engine = SimpleNamespace(generate=generate)
            await server.generate(ids, {}, style, image_data=media["images"])

    def test_reject_truncated_or_missing_images(self):
        with self.assertRaises(ValueError):
            internvl_images([])
        with self.assertRaises(ValueError):
            internvl_vllm_ids([self.processor.image_token_id] * 256, self.processor)
