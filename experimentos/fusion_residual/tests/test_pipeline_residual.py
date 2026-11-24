"""Fixture sintetica: verifica seleccion de epoca cero, guardado y recarga."""
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[1]
PROJECT = HERE.parents[1]
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(PROJECT/'ampliacion/src'))
sys.path.insert(0,str(HERE.parent/'transformer_contextual'))
from experimento_residual import fit,load_producer_cache
from experimento import digest
from comun import read_json,write_json,sha256
import torch

class SyntheticPipelineTests(unittest.TestCase):
    def test_cache_uses_producer_runtime_and_rejects_tampering_and_other_ids(self):
        tmp_root = (PROJECT.parent/'tmp').resolve()
        tmp_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp_root,prefix='cache_synthetic_') as temporary:
            folder = Path(temporary).resolve()
            self.assertTrue(folder.is_relative_to(tmp_root))
            path = folder/'features.npy'
            values = np.ones((2,64),np.float32)
            np.save(path,values)
            ids = np.array([7,9])
            producer = {'environment':{'device':'cuda','torch':'PRODUCER_VERSION_NOT_CURRENT'},'code':{'synthetic.py':'abc'}}
            identity = {'ids':ids.tolist(),'source':'FROZEN_ENCODER','seed':3,'model':{'dim':64},
                'window_hash':'SYNTHETIC','device':'cuda','torch':'PRODUCER_VERSION_NOT_CURRENT','code':producer['code']}
            write_json(path.with_suffix('.json'),{'signature':digest(identity),'sha256':sha256(path)})
            np.testing.assert_array_equal(load_producer_cache(path,ids,3,'FROZEN_ENCODER',{'dim':64},producer,'SYNTHETIC'),values)
            with self.assertRaisesRegex(ValueError,'Identidad'):
                load_producer_cache(path,[7,10],3,'FROZEN_ENCODER',{'dim':64},producer,'SYNTHETIC')
            np.save(path,values*2)
            with self.assertRaisesRegex(ValueError,'Contenido'):
                load_producer_cache(path,ids,3,'FROZEN_ENCODER',{'dim':64},producer,'SYNTHETIC')

    def test_no_signal_gain_keeps_epoch_zero_and_reloads(self):
        cfg = {'hidden':8,'dropout':0.,'threads':1,'learning_rate':.0001,
            'weight_decay':.01,'epochs':2,'patience':1,'batch_size':4,
            'regularization':.1,'gradient_clip':1.,'min_delta':.00001}
        rng = np.random.default_rng(3)
        context = rng.normal(size=(12,24,8)).astype(np.float32)
        context[...,7] = 1
        embedding = np.zeros((12,64),np.float32)
        base = np.tile(np.array([1.,6.,24.],np.float32),(12,1))
        tmp_root = (PROJECT.parent/'tmp').resolve()
        tmp_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp_root,prefix='residual_synthetic_') as temporary:
            folder = Path(temporary).resolve()
            self.assertTrue(folder.is_relative_to(tmp_root))
            prediction,epoch,score0,score,_ = fit('residual_ssl',context,embedding,base,base.copy(),8,
                cfg,3,folder,'SYNTHETIC_TEST_ONLY',False)
            self.assertEqual(epoch,0)
            self.assertEqual(score0,0.)
            self.assertEqual(score,0.)
            np.testing.assert_array_equal(prediction,base[8:])
            saved = torch.load(folder/'pronostico.pt',map_location='cpu',weights_only=True)
            self.assertFalse(saved['uses_learned_correction'])

if __name__=='__main__': unittest.main()
