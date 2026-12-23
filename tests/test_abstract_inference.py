"""Offline regressions for full Abstract inference and vote-based scoring."""

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from emotion_eval.abstract_data import ABSTRACT_LABELS, ANNOTATION_LABELS, load_abstract
from emotion_eval.abstract_infer import annotation_record, main, read_saved, score_records
from emotion_eval.prompts import EMOR3_PROMPT, EMOTION_ANALYSIS_DRAFT_PROMPT, GRPO_PROMPT


HEADER = ['', 'Amusement', 'Anger', 'Awe', 'Content', 'Disgust', 'Excitement', 'Fear', 'Sad']
ANGER = (0, 6, 0, 0, 0, 0, 0, 0)
ANGER_AWE_TIE = (0, 4, 4, 0, 0, 0, 0, 0)
FEAR = (0, 0, 0, 0, 0, 0, 6, 0)


class AbstractInferenceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.data = self.root / 'data'
        self.data.mkdir()
        self.output = self.root / 'results'
        self.csv_path = self.data / 'ABSTRACT_groundTruth.csv'
        self.write_data([ANGER, ANGER_AWE_TIE, FEAR])
        self.argv = ['--model', str(self.root), '--data-root', str(self.data),
                     '--output-dir', str(self.output), '--batch-size', '128']

    def write_data(self, vote_rows):
        for path in self.data.glob('*.jpg'):
            path.unlink()
        with self.csv_path.open('w', newline='') as handle:
            writer = csv.writer(handle, quotechar="'", quoting=csv.QUOTE_ALL, lineterminator='\r')
            writer.writerow(HEADER)
            for index, votes in enumerate(vote_rows):
                name = f'painting_{index:03}.jpg'
                writer.writerow([name, *votes])
                (self.data / name).write_bytes(b'Image content; model is mocked in this CPU test.')

    def run_main(self, *extra):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return main([*self.argv, *extra])

    def predictor(self, outputs):
        model = Mock()

        def predict(batch, prompt):
            model.last_generation_metadata = [
                {'generated_tokens': 8, 'finish_reason': 'stop'} for _ in batch
            ]
            return [outputs[int(sample.sample_id.removeprefix('painting_').removesuffix('.jpg'))]
                    for sample in batch]

        model.predict.side_effect = predict
        return model

    @property
    def predictions(self):
        return self.output / 'abstract/predictions.jsonl'

    def records(self):
        return [json.loads(line) for line in self.predictions.read_text().splitlines()]

    def metrics(self):
        return json.loads((self.output / 'abstract/metrics.json').read_text())

    def test_unique_max_keeps_all_280_predictions_and_counts_invalid_answers(self):
        self.write_data([ANGER] * 229 + [ANGER_AWE_TIE] * 51)
        outputs = [r'Reasoning. \boxed{Anger}'] * 228 + ['No boxed answer'] + [r'\boxed{Awe}'] * 51
        model = self.predictor(outputs)
        with patch('emotion_eval.abstract_infer.VLLMPredictor', return_value=model):
            self.assertEqual(self.run_main('--tie-policy', 'unique-max'), 0)
        records = self.records()
        metrics = self.metrics()
        self.assertEqual(len(records), 280)
        self.assertEqual(len({row['sample_id'] for row in records}), 280)
        self.assertEqual(metrics['num_images_inferred'], 280)
        self.assertEqual((metrics['num_unique_max_samples'], metrics['num_tied_max_samples']), (229, 51))
        self.assertEqual((metrics['num_samples'], metrics['num_correct'], metrics['num_invalid']), (229, 228, 1))
        self.assertEqual(metrics['accuracy'], 228 / 229)
        self.assertAlmostEqual(metrics['macro_f1'], (456 / 457) / len(ABSTRACT_LABELS))
        self.assertEqual(metrics['all_images_tie_aware']['num_samples'], 280)
        self.assertEqual(metrics['all_images_tie_aware']['num_correct'], 279)
        self.assertEqual(metrics['all_images_tie_aware']['accuracy'], 279 / 280)
        self.assertEqual(metrics['all_images_tie_aware']['num_invalid'], 1)
        self.assertTrue(all(row['label'] is None for row in records[229:]))
        self.assertTrue(all(row['ground_truth_candidates'] == ['Anger', 'Awe'] for row in records[229:]))
        expected_prompt = GRPO_PROMPT.format(labels=', '.join(ABSTRACT_LABELS))
        for call in model.predict.call_args_list:
            self.assertEqual(call.args[1], expected_prompt)
            for sample in call.args[0]:
                self.assertNotIn(sample.sample_id, call.args[1])
                self.assertNotIn(str(sample.image_path), call.args[1])
        self.assertEqual(json.loads((self.output / 'summary.json').read_text()), {'abstract': metrics})

    def test_first_column_uses_csv_order_and_rescore_preserves_all_predictions(self):
        # CSV: Anger precedes Awe. Prompt label order puts Awe before Anger.
        self.assertLess(ANNOTATION_LABELS.index('Anger'), ANNOTATION_LABELS.index('Awe'))
        self.assertGreater(ABSTRACT_LABELS.index('Anger'), ABSTRACT_LABELS.index('Awe'))
        model = self.predictor([r'\boxed{Anger}', r'\boxed{Awe}', 'Invalid'])
        with patch('emotion_eval.abstract_infer.VLLMPredictor', return_value=model):
            self.assertEqual(self.run_main('--tie-policy', 'unique-max'), 0)
        self.assertEqual(self.metrics()['accuracy'], 0.5)
        before = self.predictions.read_bytes()
        with patch('emotion_eval.abstract_infer.VLLMPredictor') as constructor:
            self.assertEqual(self.run_main('--resume', '--tie-policy', 'first-column'), 0)
            constructor.assert_not_called()
        self.assertEqual(self.predictions.read_bytes(), before)
        metrics = self.metrics()
        self.assertEqual(metrics['tie_policy'], 'first-column')
        self.assertEqual((metrics['num_samples'], metrics['num_correct'], metrics['num_invalid']), (3, 1, 1))
        self.assertEqual(metrics['accuracy'], 1 / 3)
        self.assertEqual(metrics['per_class']['Anger']['support'], 2)
        self.assertEqual(metrics['per_class']['Awe']['support'], 0)
        self.assertEqual(metrics['all_images_tie_aware']['accuracy'], 2 / 3)
        scored = [json.loads(line) for line in
                  (self.output / 'abstract/scored_predictions.jsonl').read_text().splitlines()]
        self.assertEqual(len(scored), 3)
        self.assertEqual(scored[1]['label'], 'Anger')
        self.assertIsNone(scored[1]['unique_max_label'])
        self.assertFalse(scored[1]['correct'])
        self.assertEqual([row['raw_output'] for row in scored], [row['raw_output'] for row in self.records()])

    def test_tie_aware_counts_any_tied_maximum_but_not_other_labels_or_invalid(self):
        sample = load_abstract(self.data)[1]
        records = [dict(annotation_record(sample), prediction=value)
                   for value in ('Anger', 'Awe', 'Fear', None)]
        metrics = score_records(records, 'first-column')
        self.assertEqual(metrics['num_samples'], 4)
        self.assertEqual(metrics['accuracy'], 0.25)
        self.assertEqual(metrics['num_invalid'], 1)
        self.assertEqual(metrics['all_images_tie_aware']['num_correct'], 2)
        self.assertEqual(metrics['all_images_tie_aware']['accuracy'], 0.5)
        self.assertEqual(metrics['all_images_tie_aware']['num_invalid'], 1)

    def test_draft_grpo_preserves_boxed_scoring_tie_policy_and_resume(self):
        # Deliberately omit the draft/analysis structure on valid boxed answers.
        model = self.predictor([r'\boxed{Anger}', r'\boxed{Anger}', r'\boxed{Fear}\boxed{Anger}'])
        with patch('emotion_eval.abstract_infer.VLLMPredictor', return_value=model) as constructor:
            self.assertEqual(self.run_main('--prompt-style', 'draft_grpo', '--tie-policy', 'first-column'), 0)
            self.assertEqual(constructor.call_args.args[0].prompt_style, 'draft_grpo')
        expected = EMOTION_ANALYSIS_DRAFT_PROMPT.format(labels=', '.join(ABSTRACT_LABELS))
        self.assertEqual(model.predict.call_args.args[1], expected)
        self.assertEqual([row['prediction'] for row in self.records()], ['Anger', 'Anger', None])
        metrics = self.metrics()
        self.assertEqual((metrics['num_samples'], metrics['num_correct'], metrics['num_invalid']), (3, 2, 1))
        config = json.loads((self.output / 'abstract/config.json').read_text())
        self.assertEqual((config['format_version'], config['prompt_style'], config['prompt']), (2, 'draft_grpo', expected))
        before = self.predictions.read_bytes()
        with patch('emotion_eval.abstract_infer.VLLMPredictor') as constructor:
            self.assertEqual(self.run_main('--resume', '--prompt-style', 'draft_grpo', '--tie-policy', 'first-column'), 0)
            constructor.assert_not_called()
            with self.assertRaisesRegex(ValueError, 'Cannot resume'):
                self.run_main('--resume', '--prompt-style', 'grpo', '--tie-policy', 'first-column')
        self.assertEqual(self.predictions.read_bytes(), before)

    def test_emor3_uses_training_prompt_greedy_boxed_scoring_and_first_column_resume(self):
        # Missing or unclosed step tags do not invalidate a legal boxed label.
        model = self.predictor([
            r'\boxed{Anger}', r'<step1>Unclosed step. \boxed{Anger}', r'\boxed{Fear}\boxed{Anger}',
        ])
        with patch('emotion_eval.abstract_infer.VLLMPredictor', return_value=model) as constructor:
            self.assertEqual(self.run_main('--prompt-style', 'emor3', '--tie-policy', 'first-column'), 0)
            args = constructor.call_args.args[0]
            self.assertEqual(args.prompt_style, 'emor3')
            self.assertFalse(args.do_sample)
            self.assertEqual(args.dtype, 'bfloat16')
        expected = EMOR3_PROMPT.format(labels=', '.join(ABSTRACT_LABELS))
        self.assertEqual(model.predict.call_count, 1)
        self.assertEqual(model.predict.call_args.args[1], expected)
        self.assertEqual([row['prediction'] for row in self.records()], ['Anger', 'Anger', None])
        metrics = self.metrics()
        self.assertEqual((metrics['num_samples'], metrics['num_correct'], metrics['num_invalid']), (3, 2, 1))
        self.assertEqual(metrics['tie_policy'], 'first-column')
        self.assertEqual(metrics['accuracy'], 2 / 3)
        self.assertAlmostEqual(metrics['macro_f1'], 1 / len(ABSTRACT_LABELS))
        config = json.loads((self.output / 'abstract/config.json').read_text())
        self.assertEqual((config['format_version'], config['prompt_style'], config['prompt']), (3, 'emor3', expected))
        first = self.predictions.read_text().splitlines(keepends=True)[0]
        self.predictions.write_text(first)
        model.reset_mock()
        with patch('emotion_eval.abstract_infer.VLLMPredictor', return_value=model):
            self.assertEqual(self.run_main('--resume', '--prompt-style', 'emor3', '--tie-policy', 'first-column'), 0)
        self.assertEqual(model.predict.call_count, 1)
        self.assertEqual(len(self.records()), 3)
        self.assertEqual(self.predictions.read_text().splitlines(keepends=True)[0], first)
        before = self.predictions.read_bytes()
        with patch('emotion_eval.abstract_infer.VLLMPredictor') as constructor:
            self.assertEqual(self.run_main('--resume', '--prompt-style', 'emor3', '--tie-policy', 'first-column'), 0)
            for style in ('grpo', 'draft_grpo'):
                with self.subTest(style=style), self.assertRaisesRegex(ValueError, 'Cannot resume'):
                    self.run_main('--resume', '--prompt-style', style, '--tie-policy', 'first-column')
            constructor.assert_not_called()
        self.assertEqual(self.predictions.read_bytes(), before)
        with patch('emotion_eval.abstract_infer.VLLMPredictor', return_value=model):
            self.assertEqual(self.run_main('--output-dir', str(self.root / 'grpo'), '--tie-policy', 'first-column'), 0)
        grpo_config = json.loads((self.root / 'grpo/abstract/config.json').read_text())
        changes = {'format_version', 'prompt_style', 'prompt'}
        self.assertEqual({key: value for key, value in config.items() if key not in changes},
                         {key: value for key, value in grpo_config.items() if key not in changes})

    def test_resume_rejects_changed_source_votes_or_image_content(self):
        model = self.predictor([r'\boxed{Anger}', r'\boxed{Awe}', 'Invalid'])
        with patch('emotion_eval.abstract_infer.VLLMPredictor', return_value=model):
            self.assertEqual(self.run_main(), 0)
        self.write_data([(0, 7, 0, 0, 0, 0, 0, 0), ANGER_AWE_TIE, FEAR])
        with patch('emotion_eval.abstract_infer.VLLMPredictor') as constructor:
            with self.assertRaisesRegex(ValueError, 'Cannot resume'):
                self.run_main('--resume')
            constructor.assert_not_called()
        self.write_data([ANGER, ANGER_AWE_TIE, FEAR])
        (self.data / 'painting_000.jpg').write_bytes(b'Different image bytes')
        with patch('emotion_eval.abstract_infer.VLLMPredictor') as constructor:
            with self.assertRaisesRegex(ValueError, 'Cannot resume'):
                self.run_main('--resume')
            constructor.assert_not_called()

    def test_resume_rejects_changed_saved_annotations_predictions_and_missing_prediction(self):
        samples = load_abstract(self.data)
        base = dict(annotation_record(samples[0]), raw_output=r'\boxed{Anger}', prediction='Anger', correct=True)
        path = self.root / 'saved.jsonl'
        mutations = [
            {**base, 'votes': {**base['votes'], 'Anger': 7}},
            {**base, 'ground_truth_candidates': ['Awe']},
            {**base, 'label': 'Awe'},
            {**base, 'image_path': str(self.root / 'different.jpg')},
            {**base, 'prediction': 'Awe'},
            {**base, 'raw_output': r'\boxed{Fear}'},
        ]
        missing = {**base, 'raw_output': 'Invalid answer', 'correct': False}
        missing.pop('prediction')
        mutations.append(missing)
        for changed in mutations:
            with self.subTest(changed=changed):
                path.write_text(json.dumps(changed) + '\n')
                with self.assertRaises(ValueError):
                    read_saved(path, samples)
        path.write_text(json.dumps({**base, 'correct': False}) + '\n')
        self.assertTrue(read_saved(path, samples)[0]['correct'])

    def test_incomplete_final_record_recovers_without_losing_valid_prediction(self):
        samples = load_abstract(self.data)
        row = dict(annotation_record(samples[0]), raw_output=r'\boxed{Anger}', prediction='Anger', correct=True)
        path = self.root / 'partial.jsonl'
        valid = json.dumps(row) + '\n'
        path.write_text(valid + '{"sample_id":')
        self.assertEqual(read_saved(path, samples), [row])
        self.assertEqual(path.read_text(), valid)


if __name__ == '__main__':
    unittest.main()
