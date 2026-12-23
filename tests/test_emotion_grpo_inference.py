"""CPU regressions for evaluating ordinary GRPO with its training contract."""

import io
import importlib.util
import json
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from emotion_eval.data import LABELS, Sample
from emotion_eval.infer import QwenPredictor, argument_parser, main
from emotion_eval.metrics import parse_boxed_prediction
from emotion_eval.prompts import EMOR3_PROMPT, EMOTION_ANALYSIS_DRAFT_PROMPT, GRPO_PROMPT
from emotion_grpo.reward import compute_grpo_score


class BoxedParserTests(unittest.TestCase):
    def test_dataset_specific_labels_and_free_reasoning_match_training_reward(self):
        for dataset, labels in LABELS.items():
            for label in labels:
                response = f"Consider the visible evidence.\n\\boxed {{ {label.upper()} }}\nFinal answer."
                with self.subTest(dataset=dataset, label=label):
                    self.assertEqual(parse_boxed_prediction(response, labels), label)
                    if dataset == "emoset":
                        self.assertEqual(compute_grpo_score(dataset, response, label), 1.0)
        self.assertIsNone(parse_boxed_prediction(r"\boxed{Joy}", LABELS["emoset"]))
        self.assertIsNone(parse_boxed_prediction(r"\boxed{Amusement}", LABELS["emotion6"]))

    def test_missing_malformed_multiple_and_ambiguous_answers_are_invalid(self):
        for response in (
            None, 42, "", "Awe", "The evidence supports Awe.", r"\boxed{Awe",
            r"\boxed{{Awe}}", r"\boxed{Awe or Fear}", r"\boxed{happy}",
            r"\boxed{Awe}\boxed{Awe}", r"\boxed{Awe}\boxed{Fear}",
            r"\boxed{Awe}\boxed{", r"\boxed{\boxed{Awe}",
        ):
            with self.subTest(response=response):
                self.assertIsNone(parse_boxed_prediction(response, LABELS["emoset"]))
                self.assertEqual(compute_grpo_score("emoset", response, "Awe"), 0.0)


class GRPOInferenceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / "results"
        self.samples = [
            Sample("emotion6", f"joy/{i}.jpg", self.root / f"joy/{i}.jpg", "Joy")
            for i in range(4)
        ]
        self.argv = [
            "--datasets", "emotion6", "--model", str(self.root), "--output-dir", str(self.output),
            "--prompt-style", "grpo", "--batch-size", "4", "--max-new-tokens", "1024",
            "--max-pixels", "262144",
        ]
        self.predictions = self.output / "emotion6/predictions.jsonl"

    def run_main(self, *extra):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return main([*self.argv, *extra])

    def test_plain_reasoning_uses_grpo_prompt_and_keeps_invalid_in_metrics(self):
        outputs = [
            r"A smiling face conveys positive emotion. \boxed{Joy}",
            r"\boxed { JOY } Explanation may follow the answer.",
            r"\boxed{Joy}\boxed{Fear}", r"The scene is threatening. \boxed{Fear}",
        ]
        with patch("emotion_eval.infer.load_emotion6", return_value=self.samples), \
                patch("emotion_eval.infer.QwenPredictor") as predictor:
            predictor.return_value.predict.return_value = outputs
            self.assertEqual(self.run_main(), 0)
        predictor.return_value.predict.assert_called_once_with(
            self.samples, prompt=GRPO_PROMPT.format(labels=", ".join(LABELS["emotion6"]))
        )
        records = [json.loads(line) for line in self.predictions.read_text().splitlines()]
        self.assertEqual([record["prediction"] for record in records], ["Joy", "Joy", None, "Fear"])
        self.assertEqual([record["raw_output"] for record in records], outputs)
        metrics = json.loads((self.output / "emotion6/metrics.json").read_text())
        self.assertEqual((metrics["num_samples"], metrics["num_invalid"]), (4, 1))
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertAlmostEqual(metrics["macro_f1"], (2 / 3) / 6)
        config = json.loads((self.output / "emotion6/config.json").read_text())
        self.assertEqual(config["prompt_style"], "grpo")
        self.assertEqual(config["response_format"], "reasoning_then_single_boxed_label")
        self.assertNotIn("backend", config)

    def test_partial_resume_reuses_boxed_parser_and_rejects_changed_style(self):
        with patch("emotion_eval.infer.load_emotion6", return_value=self.samples), \
                patch("emotion_eval.infer.QwenPredictor") as predictor:
            predictor.return_value.predict.return_value = [r"Reasoning. \boxed{Joy}"] * 4
            self.assertEqual(self.run_main(), 0)
            first_line = self.predictions.read_text().splitlines(keepends=True)[0]
            self.predictions.write_text(first_line)
            predictor.reset_mock()
            self.assertEqual(self.run_main("--resume"), 0)
            predictor.return_value.predict.assert_called_once()
            records = [json.loads(line) for line in self.predictions.read_text().splitlines()]
            self.assertEqual(len(records), 4)
            self.assertEqual(len({record["sample_id"] for record in records}), 4)
            self.assertEqual(self.predictions.read_text().splitlines(keepends=True)[0], first_line)
            predictor.reset_mock()
            self.assertEqual(self.run_main("--resume"), 0)
            predictor.assert_not_called()
            with self.assertRaisesRegex(ValueError, "prompt_style"):
                self.run_main("--resume", "--prompt-style", "draft")

    def test_vllm_backend_is_lazy_records_engine_and_prevents_cross_backend_resume(self):
        module = types.ModuleType("emotion_eval.vllm_predictor")
        module.VLLMPredictor = Mock()
        module.VLLMPredictor.return_value.predict.return_value = [r"Reasoning. \boxed{Joy}"] * 4
        module.VLLMPredictor.return_value.last_generation_metadata = [
            {"generated_tokens": 10 + index, "finish_reason": "length" if index == 3 else "stop"}
            for index in range(4)
        ]
        module.engine_settings = lambda args: {"max_model_len": 1024 + args.max_new_tokens}
        with patch.dict("sys.modules", {"emotion_eval.vllm_predictor": module}), \
                patch("emotion_eval.infer.load_emotion6", return_value=self.samples), \
                patch("emotion_eval.infer.QwenPredictor") as transformers_predictor:
            self.assertEqual(self.run_main("--backend", "vllm"), 0)
            transformers_predictor.assert_not_called()
            module.VLLMPredictor.assert_called_once()
            config = json.loads((self.output / "emotion6/config.json").read_text())
            self.assertEqual(config["backend"], "vllm")
            self.assertEqual(config["vllm_engine"], {"max_model_len": 2048})
            records = [json.loads(line) for line in self.predictions.read_text().splitlines()]
            self.assertEqual([record["generated_tokens"] for record in records], [10, 11, 12, 13])
            self.assertEqual([record["finish_reason"] for record in records], ["stop", "stop", "stop", "length"])
            self.assertTrue(all(record["correct"] for record in records))
            module.VLLMPredictor.reset_mock()
            self.assertEqual(self.run_main("--backend", "vllm", "--resume"), 0)
            module.VLLMPredictor.assert_not_called()
            with self.assertRaisesRegex(ValueError, "backend"):
                self.run_main("--resume")
            transformers_predictor.assert_not_called()

    def test_defaults_keep_existing_transformers_draft_behavior(self):
        args = argument_parser().parse_args([])
        self.assertEqual((args.backend, args.prompt_style), ("transformers", "draft"))


class DraftGRPOInferenceTests(unittest.TestCase):
    def setUp(self):
        GRPOInferenceTests.setUp(self)
        self.argv[self.argv.index("grpo")] = "draft_grpo"

    def run_main(self, *extra):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return main([*self.argv, *extra])

    def test_training_prompt_uses_boxed_reward_without_extra_format_penalty(self):
        outputs = [
            r"\boxed{Joy}",
            r"<draft>Faces and surroundings.</draft> A smile is visible. \boxed{Joy}",
            r"<draft>Unclosed outline. \boxed{Joy}",
            r"\boxed{Joy}\boxed{Fear}",
        ]
        with patch("emotion_eval.infer.load_emotion6", return_value=self.samples), \
                patch("emotion_eval.infer.QwenPredictor") as predictor:
            predictor.return_value.predict.return_value = outputs
            self.assertEqual(self.run_main(), 0)
        predictor.return_value.predict.assert_called_once_with(
            self.samples, prompt=EMOTION_ANALYSIS_DRAFT_PROMPT.format(labels=", ".join(LABELS["emotion6"]))
        )
        records = [json.loads(line) for line in self.predictions.read_text().splitlines()]
        self.assertEqual([row["prediction"] for row in records], ["Joy", "Joy", "Joy", None])
        self.assertIsNone(records[0]["draft"])
        self.assertIsNone(records[0]["analysis"])
        self.assertEqual(records[1]["draft"], "Faces and surroundings.")
        self.assertEqual(records[1]["analysis"], "A smile is visible.")
        metrics = json.loads((self.output / "emotion6/metrics.json").read_text())
        self.assertEqual((metrics["num_samples"], metrics["num_correct"], metrics["num_invalid"]), (4, 3, 1))
        self.assertEqual(metrics["accuracy"], 0.75)
        self.assertAlmostEqual(metrics["macro_f1"], (6 / 7) / 6)
        config = json.loads((self.output / "emotion6/config.json").read_text())
        self.assertEqual((config["format_version"], config["prompt_style"]), (6, "draft_grpo"))

    def test_resume_keeps_boxed_scoring_and_rejects_angles_or_ordinary_grpo(self):
        with patch("emotion_eval.infer.load_emotion6", return_value=self.samples), \
                patch("emotion_eval.infer.QwenPredictor") as predictor:
            predictor.return_value.predict.return_value = [r"\boxed{Joy}"] * 4
            self.assertEqual(self.run_main(), 0)
            first = self.predictions.read_text().splitlines(keepends=True)[0]
            self.predictions.write_text(first)
            predictor.reset_mock()
            self.assertEqual(self.run_main("--resume"), 0)
            predictor.return_value.predict.assert_called_once()
            predictor.reset_mock()
            self.assertEqual(self.run_main("--resume"), 0)
            predictor.assert_not_called()
            for style in ("angles", "grpo"):
                with self.subTest(style=style), self.assertRaisesRegex(ValueError, "prompt_style"):
                    self.run_main("--resume", "--prompt-style", style)

    def assert_transformers_input(self, prompt_template):
        import torch

        args = argument_parser().parse_args([*self.argv, "--device", "cpu"])
        predictor = QwenPredictor.__new__(QwenPredictor)
        predictor.args = args
        predictor.torch = torch
        predictor.generation_config = object()
        predictor.model = Mock(device=torch.device("cpu"))
        predictor.model.generate.return_value = torch.tensor([[1, 2, 3, 4]] * 4)
        inputs = {"input_ids": torch.tensor([[1, 2, 3]] * 4)}

        class CPUInputs(dict):
            def to(self, device):
                return self

        predictor.processor = Mock()
        predictor.processor.return_value = CPUInputs(inputs)
        predictor.processor.apply_chat_template.return_value = "Rendered prompt"
        predictor.processor.batch_decode.return_value = [r"\boxed{Joy}"] * 4
        vision = types.ModuleType("qwen_vl_utils")
        images = [Mock() for _ in self.samples]
        vision.fetch_image = Mock(side_effect=images)
        prompt = prompt_template.format(labels=", ".join(LABELS["emotion6"]))
        with patch.dict("sys.modules", {"qwen_vl_utils": vision}):
            self.assertEqual(predictor.predict(self.samples, prompt), [r"\boxed{Joy}"] * 4)
        self.assertEqual(predictor.processor.apply_chat_template.call_args.args[0], [{
            "role": "user", "content": [{"type": "image"}, {"type": "text", "text": "\n" + prompt}],
        }])
        self.assertFalse(predictor.processor.apply_chat_template.call_args.kwargs["enable_thinking"])
        for sample, image, call in zip(self.samples, images, vision.fetch_image.call_args_list, strict=True):
            self.assertEqual(call.args[0], {"image": str(sample.image_path), "min_pixels": 65536, "max_pixels": 262144})
            self.assertEqual(call.kwargs, {"image_patch_size": 16})
            image.close.assert_called_once_with()

    def test_transformers_input_matches_training_newline_and_patch16(self):
        self.assert_transformers_input(EMOTION_ANALYSIS_DRAFT_PROMPT)


class EMOR3InferenceTests(unittest.TestCase):
    def setUp(self):
        GRPOInferenceTests.setUp(self)
        self.argv[self.argv.index("grpo")] = "emor3"

    def run_main(self, *extra):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return main([*self.argv, *extra])

    def test_prompt_matches_actual_training_question_and_jinja_byte_for_byte(self):
        from jinja2 import Template
        from emotion_eval.abstract_data import ABSTRACT_LABELS

        training = Path(__file__).resolve().parents[2] / "emo-r3"
        prepare_path = training / "emor3/prepare_data.py"
        format_path = training / "examples/format_prompt/emor3.jinja"
        if not prepare_path.is_file() or not format_path.is_file():
            self.skipTest("This contract check requires the sibling emo-r3 training checkout")
        spec = importlib.util.spec_from_file_location("emor3_training_data", prepare_path)
        prepare = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prepare)
        self.assertEqual(prepare.LABELS, LABELS["emoset"])
        template = Template(format_path.read_text().strip())
        for dataset, labels in {**LABELS, "abstract": ABSTRACT_LABELS}.items():
            with self.subTest(dataset=dataset):
                question = prepare.QUESTION.replace(", ".join(prepare.LABELS), ", ".join(labels))
                expected = template.render(content=question)
                actual = "<image>\n" + EMOR3_PROMPT.format(labels=", ".join(labels))
                self.assertEqual(actual.encode(), expected.encode())
                self.assertFalse(actual.endswith("\n"))

    def test_each_dataset_uses_training_prompt_and_only_single_boxed_scoring(self):
        for dataset, labels in LABELS.items():
            with self.subTest(dataset=dataset):
                correct, wrong = labels[:2]
                samples = [Sample(dataset, f"sample_{i}", self.root / f"{i}.jpg", correct) for i in range(4)]
                outputs = [
                    rf"\boxed{{{correct}}}",
                    rf"<step1>Unclosed reasoning. \boxed{{{correct}}}",
                    ("<step1>Scene.</step1><step2>Feeling.</step2><step3>Valence.</step3> "
                     rf"\boxed{{{wrong}}}"),
                    rf"\boxed{{{correct}}}\boxed{{{wrong}}}",
                ]
                with patch(f"emotion_eval.infer.load_{dataset}", return_value=samples), \
                        patch("emotion_eval.infer.QwenPredictor") as predictor:
                    predictor.return_value.predict.return_value = outputs
                    self.assertEqual(self.run_main("--datasets", dataset), 0)
                predictor.return_value.predict.assert_called_once_with(
                    samples, prompt=EMOR3_PROMPT.format(labels=", ".join(labels)),
                )
                self.assertFalse(predictor.call_args.args[0].do_sample)
                directory = self.output / dataset
                records = [json.loads(line) for line in (directory / "predictions.jsonl").read_text().splitlines()]
                self.assertEqual([row["prediction"] for row in records], [correct, correct, wrong, None])
                self.assertEqual([row["raw_output"] for row in records], outputs)
                self.assertTrue(all(row["draft"] is None for row in records))
                metrics = json.loads((directory / "metrics.json").read_text())
                self.assertEqual((metrics["num_samples"], metrics["num_correct"], metrics["num_invalid"]), (4, 2, 1))
                self.assertEqual(metrics["accuracy"], 0.5)
                self.assertAlmostEqual(metrics["macro_f1"], (2 / 3) / len(labels))
                config = json.loads((directory / "config.json").read_text())
                self.assertEqual((config["format_version"], config["prompt_style"]), (7, "emor3"))
                self.assertEqual(config["response_format"], "emor3_steps_then_single_boxed_label")
                self.assertEqual(config["labels"], list(labels))
                self.assertFalse(config["do_sample"])

    def test_resume_keeps_boxed_parser_and_cannot_reuse_another_prompt_style(self):
        with patch("emotion_eval.infer.load_emotion6", return_value=self.samples), \
                patch("emotion_eval.infer.QwenPredictor") as predictor:
            predictor.return_value.predict.return_value = [r"\boxed{Joy}"] * 4
            self.assertEqual(self.run_main(), 0)
            first = self.predictions.read_text().splitlines(keepends=True)[0]
            self.predictions.write_text(first)
            predictor.reset_mock()
            self.assertEqual(self.run_main("--resume"), 0)
            predictor.return_value.predict.assert_called_once()
            self.assertEqual(self.predictions.read_text().splitlines(keepends=True)[0], first)
            predictor.reset_mock()
            self.assertEqual(self.run_main("--resume"), 0)
            predictor.assert_not_called()
            for style in ("draft", "angles", "grpo", "draft_grpo"):
                with self.subTest(style=style), self.assertRaisesRegex(ValueError, "prompt_style"):
                    self.run_main("--resume", "--prompt-style", style)
                predictor.assert_not_called()

    def test_transformers_input_matches_training_newline_and_patch16(self):
        DraftGRPOInferenceTests.assert_transformers_input(self, EMOR3_PROMPT)


if __name__ == "__main__":
    unittest.main()
