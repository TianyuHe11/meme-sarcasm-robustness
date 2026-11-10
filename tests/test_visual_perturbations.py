"""Synthetic tests only: no encoder downloads, training, or dataset inference.

Run from the repository root (MEMOTION_DATA_DIR is not needed for this file):
    python -m unittest tests.test_visual_perturbations -v
"""
import math
from types import SimpleNamespace
import unittest

from PIL import Image
import torch

from src.image.visual_perturbations import (
    CONDITIONS, apply_condition, normalize_pixels, prepare_pixels,
)


class VisualPerturbationTests(unittest.TestCase):
    def setUp(self):
        self.pixels = torch.full((3, 3, 224, 224), 0.123, dtype=torch.float32)
        self.ids = ['validation_000001', 'validation_000002', 'validation_000003']
        self.conditions = {condition['name']: condition for condition in CONDITIONS}

    def test_clean_keeps_values_and_does_not_alias_source(self):
        output, rows = apply_condition(self.pixels, self.ids, self.conditions['clean'])
        self.assertTrue(torch.equal(output, self.pixels))
        self.assertNotEqual(output.data_ptr(), self.pixels.data_ptr())
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]['input_width'], 224)
        self.assertEqual(rows[0]['sample_id'], self.ids[0])

    def test_prepare_retains_exact_processor_clean_and_geometry(self):
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).reshape(1, 3, 1, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).reshape(1, 3, 1, 1)
        source = torch.linspace(0, 1, 3*224*224).reshape(1, 3, 224, 224)
        expected = (source - mean) / std

        class Processor:
            image_processor = SimpleNamespace(image_mean=mean.flatten().tolist(), image_std=std.flatten().tolist())
            def __call__(self, images, return_tensors):
                self.assertions = (len(images), return_tensors)
                return {'pixel_values': expected}

        processor = Processor()
        clean, rgb, actual_mean, actual_std = prepare_pixels(processor, [Image.new('RGB', (600, 300))])
        self.assertTrue(torch.equal(clean, expected))
        # Inverting float32 normalization costs at most one float32 epsilon;
        # the clean tensor above is still bit-for-bit identical.
        self.assertTrue(torch.allclose(rgb, source, atol=torch.finfo(torch.float32).eps, rtol=0))
        self.assertEqual(processor.assertions, (1, 'pt'))
        self.assertTrue(torch.allclose(normalize_pixels(rgb, actual_mean, actual_std), expected, atol=5e-7, rtol=0))

    def test_occlusion_has_exact_target_area_and_valid_bounds(self):
        before = self.pixels.clone()
        for name in ['occlusion_10', 'occlusion_25', 'occlusion_40']:
            condition = self.conditions[name]
            output, rows = apply_condition(self.pixels, self.ids, condition)
            expected = round(condition['severity'] * 224 * 224)
            changed = (output != self.pixels).any(dim=1).sum(dim=(1, 2))
            self.assertEqual(changed.tolist(), [expected] * 3)
            for row in rows:
                self.assertEqual(row['masked_pixels'], expected)
                self.assertEqual(row['full_rows'] * row['width'] + row['partial_row_pixels'], expected)
                self.assertLessEqual(row['left'] + row['width'], 224)
                self.assertLessEqual(row['top'] + row['height'], 224)
                self.assertGreaterEqual(min(row['left'], row['top']), 0)
                self.assertAlmostEqual(row['actual_fraction'], expected / (224*224))
        self.assertTrue(torch.equal(before, self.pixels))

    def test_occlusion_is_independent_of_batch_order_and_global_rng(self):
        condition = self.conditions['occlusion_25']
        first, first_rows = apply_condition(self.pixels, self.ids, condition, 2026)
        torch.manual_seed(1234567)
        reversed_pixels, reversed_rows = apply_condition(self.pixels.flip(0), self.ids[::-1], condition, 2026)
        self.assertTrue(torch.equal(first, reversed_pixels.flip(0)))
        self.assertEqual(first_rows, reversed_rows[::-1])
        single, single_rows = apply_condition(self.pixels[1:2], self.ids[1:2], condition, 2026)
        self.assertTrue(torch.equal(first[1:2], single))
        self.assertEqual(first_rows[1], single_rows[0])
        changed, _ = apply_condition(self.pixels, self.ids, condition, 2027)
        self.assertFalse(torch.equal(first, changed))

    def test_gray_is_fixed_rgb_and_not_normalized_zero_input(self):
        output, rows = apply_condition(self.pixels, self.ids, self.conditions['gray'])
        self.assertTrue(torch.equal(output, torch.full_like(output, 128/255)))
        mean = torch.tensor([.48145466, .4578275, .40821073]).reshape(1,3,1,1)
        std = torch.tensor([.26862954, .26130258, .27577711]).reshape(1,3,1,1)
        normalized = normalize_pixels(output, mean, std)
        self.assertGreater(float(normalized.abs().max()), .1)
        self.assertTrue(all(row['missing_input_proxy'] and not row['feature_zeroing'] for row in rows))
        self.assertTrue(torch.equal(self.pixels, torch.full_like(self.pixels, .123)))

    def test_blur_reduces_high_frequency_and_preserves_constants(self):
        y, x = torch.meshgrid(torch.arange(224), torch.arange(224), indexing='ij')
        checker = ((y + x) % 2).float()[None, None].expand(1,3,224,224).clone()
        for name in ['blur_sigma1', 'blur_sigma2', 'blur_sigma4']:
            condition = self.conditions[name]
            blurred, rows = apply_condition(checker, ['checker'], condition)
            self.assertLess(float(blurred.std()), float(checker.std()) / 10)
            expected_kernel = 2 * math.ceil(3 * condition['severity']) + 1
            self.assertEqual(rows[0]['kernel_size'], expected_kernel)
            self.assertEqual(rows[0]['padding'], 'reflect')
            constant, _ = apply_condition(self.pixels, self.ids, condition)
            self.assertTrue(torch.allclose(constant, self.pixels, atol=1e-6, rtol=0))
        self.assertTrue(torch.equal(checker[0,0], ((y+x)%2).float()))

    def test_rejects_ambiguous_or_invalid_inputs(self):
        with self.assertRaises(ValueError):
            apply_condition(self.pixels, self.ids[:1], self.conditions['clean'])
        with self.assertRaises(ValueError):
            apply_condition(self.pixels, ['same'] * 3, self.conditions['clean'])
        with self.assertRaises(ValueError):
            apply_condition(self.pixels + 2, self.ids, self.conditions['clean'])
        with self.assertRaises(ValueError):
            apply_condition(self.pixels, self.ids, {'name':'bad','perturbation':'occlusion','severity':0})
        with self.assertRaises(ValueError):
            apply_condition(self.pixels, self.ids, {'name':'bad','perturbation':'gaussian_blur','severity':float('nan')})
        with self.assertRaises(ValueError):
            prepare_pixels(None, [Image.new('L', (224,224))])


if __name__ == '__main__':
    unittest.main()
