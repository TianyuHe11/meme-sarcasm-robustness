"""Regression tests for scientific failure modes, not training-performance tests."""
import tempfile
import gzip
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .common import REVIEW, CONDITIONS, aligned, bootstrap_scores, canonical_inputs, f1, read_csv, sha, verify


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        self.raw=read_csv(REVIEW/'inputs/canonical.csv')
        first=self.raw[(self.raw.perturbation=='char_delete') & (self.raw.rate==.05)]
        self.metadata=first[['sample_id','true_label','original_text']].rename(columns={'true_label':'sarcasm_binary','original_text':'text_input'})

    def parse(self,frame):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'canonical.csv'
            frame.to_csv(path,index=False)
            return canonical_inputs(path,self.metadata)

    def test_reordering_preserves_exact_strings(self):
        expected=self.parse(self.raw)
        actual=self.parse(self.raw.sample(frac=1,random_state=17))
        self.assertEqual(expected[0],actual[0])
        self.assertEqual(expected[2],actual[2])
        self.assertEqual(set(actual[2]),set(CONDITIONS))

    def test_missing_or_duplicate_sample_rejected(self):
        with self.assertRaises(ValueError):
            self.parse(self.raw.iloc[:-1])
        bad=self.raw.copy()
        bad.loc[1,'sample_id']=bad.loc[0,'sample_id']
        with self.assertRaises(ValueError):
            self.parse(bad)

    def test_label_and_original_text_mismatch_rejected(self):
        for column,value in [('true_label',1-int(self.raw.loc[0,'true_label'])),('original_text','changed')]:
            bad=self.raw.copy();bad.loc[0,column]=value
            with self.assertRaises(ValueError):
                self.parse(bad)

    def test_wrong_noise_seed_rejected(self):
        bad=self.raw.copy();bad.loc[0,'perturb_seed']=42
        with self.assertRaises(ValueError):
            self.parse(bad)

    def test_missing_text_cannot_silently_change_protocol(self):
        self.metadata.loc[self.metadata.index[0],'text_input']=' '
        with self.assertRaises(ValueError):
            self.parse(self.raw)

    def test_unchanged_word_deletion_counts(self):
        _,_,texts=self.parse(self.raw)
        self.assertEqual([sum(a==b for a,b in zip(texts['clean'],texts[f'word_delete_{r}pct'])) for r in (5,10,20)],[256,53,9])

    def test_metric_matches_independent_library_including_degenerate_resamples(self):
        rng=np.random.default_rng(42)
        for n in (1,2,10,699):
            for _ in range(10):
                y=rng.integers(0,2,n);p=rng.integers(0,2,n)
                self.assertAlmostEqual(float(f1(y,p)),f1_score(y,p,average='macro',labels=[0,1],zero_division=0),places=14)

    def test_paired_identical_models_have_zero_delta(self):
        y=np.array([0,0,1,1]);pred=np.array([[0,1,1,1],[0,0,0,1]])
        indices=np.random.default_rng(1).integers(0,4,(100,4))
        result=bootstrap_scores(y,pred,indices)
        self.assertTrue(np.array_equal(result-bootstrap_scores(y,pred,indices),np.zeros(100)))
        for i,ix in enumerate(indices):
            expected=np.mean([f1_score(y[ix],p[ix],average='macro',labels=[0,1],zero_division=0) for p in pred])
            self.assertAlmostEqual(result[i],expected,places=14)

    def test_modified_input_hash_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'evidence';path.write_bytes(b'original')
            digest=sha(path);path.write_bytes(b'edited')
            with self.assertRaises(ValueError):
                verify(path,digest)

    def test_compressed_evidence_preserves_original_bytes_and_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'prediction.csv'
            payload=b'sample_id,true_label\nvalidation_000000,0\n'
            path.write_bytes(payload);digest=sha(path)
            Path(str(path)+'.gz').write_bytes(gzip.compress(payload,mtime=0));path.unlink()
            verify(path,digest)
            self.assertEqual(read_csv(path).sample_id.tolist(),['validation_000000'])
            Path(str(path)+'.gz').write_bytes(gzip.compress(payload+b'edited',mtime=0))
            with self.assertRaises(ValueError):
                verify(path,digest)


if __name__=='__main__':
    unittest.main()
