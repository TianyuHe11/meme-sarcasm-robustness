"""Verify deterministic noise, nested severities, and unsafe head rejection."""
import copy
import json
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from evaluate_text_robustness import validate_text_head
from src.evaluation.text_perturbations import fingerprint, perturb_text


class TextPerturbationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = json.loads((ROOT/'configs/robustness/text_v1_proposed.json').read_text())

    def test_sample_order_does_not_change_noise(self):
        source = {'a': 'This is a very long synthetic caption with 0123456789!',
                  'b': 'Another synthetic caption with several different words.'}
        for op in ['char_delete', 'char_substitute', 'word_delete']:
            condition = {'operation': op, 'rate': .2}
            forward = {sid: perturb_text(text, sid, condition, self.protocol) for sid, text in source.items()}
            reverse = {sid: perturb_text(source[sid], sid, condition, self.protocol) for sid in reversed(source)}
            self.assertEqual(forward, reverse)

    def test_selected_positions_are_nested_and_actual_changes_match(self):
        text = 'This is a long caption for deterministic noise checks with 0123456789.'
        for op in ['char_delete', 'char_substitute', 'word_delete']:
            previous = set()
            for rate in [.05, .1, .2, .3]:
                changed, info = perturb_text(text, 'synthetic', {'operation': op, 'rate': rate}, self.protocol)
                selected = set(info['selected_original_positions'])
                self.assertTrue(previous.issubset(selected))
                self.assertEqual(len(selected), int(rate*info['eligible_units']))
                if op == 'char_substitute':
                    self.assertEqual(len(changed), len(text))
                    self.assertEqual(sum(a != b for a, b in zip(text, changed)), len(selected))
                if op == 'word_delete':
                    self.assertEqual(len(re.findall(r'\S+', changed)), len(re.findall(r'\S+', text))-len(selected))
                previous = selected

    def test_short_unicode_blank_and_sentinel_inputs(self):
        for operation in ['char_delete', 'char_substitute', 'word_delete']:
            condition = {'operation': operation, 'rate': .2}
            self.assertEqual(perturb_text('[NO_TEXT]', 'a', condition, self.protocol)[0], '[NO_TEXT]')
            self.assertEqual(perturb_text('x', 'a', condition, self.protocol)[0], 'x')
            self.assertEqual(perturb_text(' ', 'a', condition, self.protocol)[0], '[NO_TEXT]')
        for operation in ['char_delete', 'char_substitute']:
            result, _ = perturb_text('Hello, 世界 123!', 'a', {'operation': operation, 'rate': .2}, self.protocol)
            self.assertIn(', 世界 ', result)
            self.assertTrue(result.endswith('!'))

    def test_fingerprint_and_invalid_rate(self):
        self.assertEqual(fingerprint(self.protocol), fingerprint(dict(reversed(list(self.protocol.items())))))
        changed = {**self.protocol, 'perturbation_seed': 43}
        self.assertNotEqual(fingerprint(self.protocol), fingerprint(changed))
        for value in [-.1, 1.1, float('nan')]:
            with self.assertRaises(ValueError):
                perturb_text('caption', 'a', {'operation': 'char_delete', 'rate': value}, self.protocol)

    def test_text_head_rejects_other_modality_and_training_mismatch(self):
        fusion = {'text_model_id': 'synthetic', 'text_revision': 'revision', 'text_feature': 'first_token',
            'text_max_length': 128, 'loss': 'weighted_cross_entropy', 'optimizer': 'adamw', 'lr': .001,
            'weight_decay': .0001, 'batch_size': 16, 'epochs': 30}
        cfg = {**fusion, 'seed': 42, 'model_name': 'distilbert_frozen_mlp_text_only', 'modalities': ['text'],
            'normalize_embeddings': True, 'threshold': .5,
            'fusion': {'input_dim': 768, 'hidden_dim': 512, 'dropout': .2, 'num_classes': 2}}
        checkpoint = {'config': cfg, 'modalities': ['text'], 'val_macro_f1': .48}
        validate_text_head(checkpoint, fusion, 42)
        for key, value in [('modalities', ['image']), ('seed', 43), ('lr', .0001)]:
            bad = copy.deepcopy(checkpoint)
            bad['config'][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_text_head(bad, fusion, 42)


if __name__ == '__main__':
    unittest.main()
