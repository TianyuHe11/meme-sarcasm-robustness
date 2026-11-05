"""Prevent corrupt archives and accidental overwriting of dataset/reference paths."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.reproduce_multimodal_handoff import check_destination, verify_handoff


class HandoffEntryTests(unittest.TestCase):
    def test_corrupt_or_escaping_member_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            required = ['repo/scripts/evaluate_visual_handoff.py', 'repo/scripts/evaluate_text_robustness.py',
                'assets/image_visual_handoff/bundle_manifest.json', 'assets/distilbert/model.safetensors',
                'repo/data/processed/features/distilbert_first_token/validation.pt']
            expected = hashlib.sha256(b'fixture').hexdigest()
            for relative in required:
                path = root/relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'fixture')
            state = {'schema_version': 1, 'contains_full_dataset': False, 'code_revision': 'fixture',
                     'files_sha256': {p: expected for p in required}}
            (root/'MANIFEST.json').write_text(json.dumps(state))
            verify_handoff(root)
            (root/required[0]).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
                verify_handoff(root)
            (root/required[0]).write_bytes(b'fixture')
            state['files_sha256']['../outside'] = expected
            (root/'MANIFEST.json').write_text(json.dumps(state))
            with self.assertRaisesRegex(ValueError, 'Unsafe/missing'):
                verify_handoff(root)

    def test_existing_and_input_destinations_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            handoff, data = root/'handoff', root/'data'
            handoff.mkdir()
            data.mkdir()
            for output in [handoff, data, handoff/'new', data/'new']:
                with self.subTest(output=output), self.assertRaises(ValueError):
                    check_destination(output, handoff, data)
            check_destination(root/'fresh', handoff, data)


if __name__ == '__main__':
    unittest.main()
