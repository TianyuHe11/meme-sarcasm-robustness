"""Asset guards use temporary synthetic files; no models or datasets are modified."""
import hashlib
from pathlib import Path
import tempfile
import unittest

from scripts.evaluate_visual_handoff import verify_file, verify_reference


class VisualHandoffGuardTests(unittest.TestCase):
    def test_exact_hash_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'synthetic.bin'
            path.write_bytes(b'synthetic fixture')
            expected = hashlib.sha256(b'synthetic fixture').hexdigest()
            self.assertEqual(verify_file(path, expected), expected)
            self.assertEqual(path.read_bytes(), b'synthetic fixture')

    def test_changed_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'synthetic.bin'
            path.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
                verify_file(path, hashlib.sha256(b'original').hexdigest())

    def test_invalid_expected_hash_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Invalid expected'):
            verify_file(Path('not-opened'), 'invalid')

    def test_reference_matches_saved_checkpoint(self):
        checkpoint = {'config': {'model_name': 'synthetic_model'}, 'val_macro_f1': 0.53363727}
        reference = {'model_name': 'synthetic_model', 'seed': 42, 'split': 'validation',
                     'threshold': 0.5, 'macro_f1': 0.533637}
        verify_reference(reference, checkpoint, 42)
        for key, bad in [('seed', 43), ('split', 'test'), ('threshold', 0.4),
                         ('macro_f1', 0.55), ('macro_f1', float('nan')),
                         ('macro_f1', float('inf')), ('model_name', 'different')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_reference({**reference, key: bad}, checkpoint, 42)


if __name__ == '__main__':
    unittest.main()
