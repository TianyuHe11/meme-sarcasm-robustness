"""Guard against accidentally comparing different heads or training settings."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from evaluate_image_mlp_control import check_control_config
from analyze_image_mlp_control import bootstrap_f1


class ImageMlpControlTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {'seed': 42, 'model_name': 'clip_frozen_mlp_image_only',
            'modalities': ['image'], 'threshold': 0.5, 'normalize_embeddings': True,
            'clip_model_id': 'openai/clip-vit-base-patch32', 'clip_revision': '3d74acf',
            'image_feature': 'pooler_output',
            'fusion': {'input_dim': 768, 'hidden_dim': 512, 'dropout': .2, 'num_classes': 2},
            'loss': 'weighted_cross_entropy', 'optimizer': 'adamw', 'lr': .001,
            'weight_decay': .0001, 'batch_size': 16, 'epochs': 30}
        self.ckpt = {'config': self.cfg, 'modalities': ['image'], 'val_macro_f1': .55}
        self.fusion = copy.deepcopy(self.cfg)
        self.fusion.update(model_name='distilbert_clip_frozen', modalities=['text', 'image'])
        self.fusion['fusion']['input_dim'] = 1536

    def test_compatible_control_and_mismatched_checkpoint(self):
        check_control_config(self.ckpt, 42, self.fusion)
        for key, value in [('modalities', ['text', 'image']), ('seed', 43),
                           ('threshold', .4), ('normalize_embeddings', False),
                           ('clip_revision', 'different_revision')]:
            ckpt = copy.deepcopy(self.ckpt)
            ckpt['config'][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_control_config(ckpt, 42, self.fusion)

    def test_training_difference_or_nan_is_rejected(self):
        fusion = copy.deepcopy(self.fusion)
        fusion['lr'] = .0001
        with self.assertRaisesRegex(ValueError, 'setting differs'):
            check_control_config(self.ckpt, 42, fusion)
        for value in [float('nan'), float('inf')]:
            ckpt = copy.deepcopy(self.ckpt)
            ckpt['val_macro_f1'] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                check_control_config(ckpt, 42, self.fusion)

    def test_bootstrap_averages_per_seed_macro_f1(self):
        import numpy as np
        y = np.array([0, 0, 1, 1])
        pred = np.array([[0, 0, 1, 1], [1, 1, 1, 1], [0, 0, 1, 1]])
        indices = np.array([[0, 1, 2, 3], [0, 1, 2, 3]])
        # Perfect, constant-positive (Macro-F1 = 1/3), perfect.
        np.testing.assert_allclose(bootstrap_f1(y, pred, indices), [7/9, 7/9])


if __name__ == '__main__':
    unittest.main()
