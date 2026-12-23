import json
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from emotion_eval.data import Sample
from emotion_eval.sampling import batch_seed
from emotion_eval.vllm_predictor import VLLMPredictor


class VLLMInferenceTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(
            prompt_style="grpo", do_sample=False, temperature=0.7,
            top_p=0.8, top_k=20, min_p=0.0, max_new_tokens=1024,
            presence_penalty=0.0, repetition_penalty=1.0, seed=42,
            min_pixels=65536, max_pixels=262144,
        )
        self.samples = [
            Sample("emotion6", "private-first", Path("/private/anger/first.jpg"), "Anger"),
            Sample("emotion6", "private-second", Path("/private/joy/second.jpg"), "Joy"),
        ]
        self.images = [Mock(name="first_pixels"), Mock(name="second_pixels")]
        self.fetch = Mock(side_effect=self.images)
        self.vllm_module = ModuleType("vllm")
        self.vllm_module.SamplingParams = Mock(side_effect=lambda **kw: SimpleNamespace(**kw))
        self.vision_module = ModuleType("qwen_vl_utils")
        self.vision_module.fetch_image = self.fetch
        modules = patch.dict(sys.modules, {
            "vllm": self.vllm_module, "qwen_vl_utils": self.vision_module,
        })
        modules.start()
        self.addCleanup(modules.stop)
        self.predictor = VLLMPredictor.__new__(VLLMPredictor)
        self.predictor.args = self.args
        self.predictor.processor = Mock()
        self.predictor.processor.apply_chat_template.side_effect = lambda messages, **kw: json.dumps(messages)
        self.predictor.llm = Mock()
        self.predictor.llm.generate.return_value = [
            SimpleNamespace(outputs=[SimpleNamespace(text="first answer", token_ids=[1, 2], finish_reason="stop")]),
            SimpleNamespace(outputs=[SimpleNamespace(text="second answer", token_ids=[3], finish_reason="length")]),
        ]

    def test_images_and_answers_keep_order_without_exposing_truth_or_paths(self):
        prompt = "Choose one emotion from the permitted vocabulary."
        outputs = self.predictor.predict(self.samples, prompt)
        self.assertEqual(outputs, ["first answer", "second answer"])
        messages = self.predictor.processor.apply_chat_template.call_args.args[0]
        self.assertEqual(messages[0]["content"], [
            {"type": "image"}, {"type": "text", "text": "\n" + prompt},
        ])
        self.assertEqual(self.predictor.processor.apply_chat_template.call_args.kwargs, {
            "tokenize": False, "add_generation_prompt": True, "enable_thinking": False,
        })
        requests = self.predictor.llm.generate.call_args.args[0]
        for index, request in enumerate(requests):
            self.assertEqual(set(request), {"prompt", "multi_modal_data"})
            self.assertEqual(request["multi_modal_data"], {"image": self.images[index]})
            self.assertNotIn(str(self.samples[index].image_path), request["prompt"])
            self.assertNotIn(self.samples[index].sample_id, request["prompt"])
            self.assertNotIn(self.samples[index].label, request["prompt"])
        for sample, call in zip(self.samples, self.fetch.call_args_list, strict=True):
            self.assertEqual(call.args, ({
                "image": str(sample.image_path), "min_pixels": 65536, "max_pixels": 262144,
            },))
            self.assertEqual(call.kwargs, {"image_patch_size": 16})
        self.assertEqual(self.predictor.last_generation_metadata, [
            {"generated_tokens": 2, "finish_reason": "stop"},
            {"generated_tokens": 1, "finish_reason": "length"},
        ])
        for image in self.images:
            image.close.assert_called_once_with()

    def test_greedy_evaluation_ignores_sampling_defaults_and_retains_token_budget(self):
        self.predictor.predict(self.samples, "Prompt")
        params = self.predictor.llm.generate.call_args.kwargs["sampling_params"]
        self.assertEqual((params.n, params.temperature, params.top_p, params.top_k, params.min_p),
                         (1, 0.0, 1.0, -1, 0.0))
        self.assertEqual(params.max_tokens, 1024)
        self.assertEqual((params.presence_penalty, params.repetition_penalty), (0.0, 1.0))

    def test_draft_grpo_keeps_training_newline_image_processing_and_thinking_mode(self):
        self.args.prompt_style = "draft_grpo"
        self.test_images_and_answers_keep_order_without_exposing_truth_or_paths()

    def test_emor3_keeps_training_newline_and_generates_one_greedy_answer_without_reflection(self):
        self.args.prompt_style = "emor3"
        self.test_images_and_answers_keep_order_without_exposing_truth_or_paths()
        self.predictor.llm.generate.assert_called_once()
        params = self.predictor.llm.generate.call_args.kwargs["sampling_params"]
        self.assertEqual((params.n, params.temperature, params.top_p, params.top_k, params.min_p),
                         (1, 0.0, 1.0, -1, 0.0))
        self.assertEqual((params.presence_penalty, params.repetition_penalty), (0.0, 1.0))

    def test_sampling_seed_is_derived_from_complete_input_batch(self):
        self.args.do_sample = True
        self.args.top_k = 0
        self.predictor.predict(self.samples, "Prompt")
        params = self.predictor.llm.generate.call_args.kwargs["sampling_params"]
        self.assertEqual(params.seed, batch_seed(42, self.samples))
        self.assertEqual((params.temperature, params.top_p, params.top_k), (0.7, 0.8, -1))

    def test_missing_answer_fails_instead_of_misaligning_scores_and_closes_images(self):
        self.predictor.llm.generate.return_value = self.predictor.llm.generate.return_value[:1]
        with self.assertRaisesRegex(RuntimeError, "exactly one answer per image"):
            self.predictor.predict(self.samples, "Prompt")
        for image in self.images:
            image.close.assert_called_once_with()

    def test_generation_error_closes_images(self):
        self.predictor.llm.generate.side_effect = RuntimeError("engine failed")
        with self.assertRaisesRegex(RuntimeError, "engine failed"):
            self.predictor.predict(self.samples, "Prompt")
        for image in self.images:
            image.close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
