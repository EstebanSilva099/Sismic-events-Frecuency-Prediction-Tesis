"""Datos sinteticos; estas pruebas no abren el test sismologico."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd
import torch
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from inferencia import ROOT, residual_prediction, validate_joint
from control import same_snapshot, claim_test, verify_saved_jobs
from comun import sha256, relative
from informes_finales import paired_test


class FinalTests(unittest.TestCase):
    def test_freeze_rejects_any_change(self):
        value = {'model': 'abc', 'config': {'lr': .001}}
        same_snapshot(value, {'model': 'abc', 'config': {'lr': .001}})
        with self.assertRaises(ValueError):
            same_snapshot(value, {'model': 'abc', 'config': {'lr': .002}})

    def test_exclusive_test_claim(self):
        (ROOT/'tmp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as d:
            p = Path(d)/'marker.json'
            claim = {'run': 'one', 'freeze_sha256': 'abc', 'test': {'start': '2019'}}
            claim_test(p, claim)
            first = p.read_bytes()
            claim_test(p, claim)
            self.assertEqual(first, p.read_bytes())
            with self.assertRaises(ValueError):
                claim_test(p, {**claim, 'freeze_sha256': 'xyz'})

    def test_epoch_zero_keeps_base_exactly(self):
        base = np.array([[1., 3., 8.], [.2, 1., 7.]], np.float32)
        result = residual_prediction({'best_epoch': 0}, None, None, base, 128)
        np.testing.assert_array_equal(result, base)
        self.assertIsNot(result, base)

    def test_invalid_joint_forecasts_rejected(self):
        validate_joint(np.array([[1., 3., 5.]]), 1)
        for v in [np.array([[1., .5, 2.]]), np.array([[1., 2., np.nan]]), np.array([[0., 1., 2.]])]:
            with self.assertRaises(ValueError):
                validate_joint(v, 1)

    def test_resume_detects_tampered_predictions(self):
        (ROOT/'tmp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as d:
            folder = Path(d)
            (folder/'congelado.json').write_text('{}')
            p = folder/'prediction.csv'; p.write_text('a,b\n1,2\n')
            jobs = [{'seed': 1, 'model': 'm', 'file': relative(p), 'sha256': sha256(p),
                     'freeze_sha256': sha256(folder/'congelado.json')}]
            (folder/'trabajos.json').write_text(json.dumps(jobs))
            verify_saved_jobs(folder, {'seeds': [1], 'models': ['m']})
            p.write_text('a,b\n1,9\n')
            with self.assertRaises(ValueError):
                verify_saved_jobs(folder, {'seeds': [1], 'models': ['m']})

    def test_seed_replicates_do_not_inflate_bootstrap_dates(self):
        rows = []
        for seed in [1, 2, 3]:
            for i in range(15):
                for model, predicted in [('a', 2.+i%2), ('b', 4.)]:
                    rows.append({'seed': seed, 'window_id': str(i), 'end_exclusive_utc': f'2019-03-{16+i:02d}T00:01:00Z',
                        'model': model, 'horizon_hours': 24, 'observed': 1., 'predicted': predicted})
        frame = pd.DataFrame(rows)
        cfg = {'block_days': 3, 'repetitions': 100, 'seed': 77}
        a = paired_test(frame, 'a', 'b', 24, cfg)
        b = paired_test(frame[frame.seed == 1], 'a', 'b', 24, cfg)
        self.assertEqual(a, b)
        self.assertEqual(a['origins'], 15)
        frame.loc[(frame.model == 'b') & (frame.seed == 1), 'observed'] = 2.
        with self.assertRaises(ValueError):
            paired_test(frame, 'a', 'b', 24, cfg)


if __name__ == '__main__':
    unittest.main()
