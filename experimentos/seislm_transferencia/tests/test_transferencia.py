"""Propiedades causales, preprocesamiento y reanudacion con datos sinteticos."""
from pathlib import Path
import sys,tempfile,unittest
from unittest.mock import patch
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import entorno
import numpy as np
import torch
from datos_transfer import prepare_halves,sequence_history,TrainScaler
from modelo_transfer import TransferCountModel
from experimento_transfer import fit,FeatureBatches
from extraccion import encoded_grid


class TransferTests(unittest.TestCase):
    def test_feature_cache_rejects_corrupted_content(self):
        class Store:
            metadata={'window_table_sha256':'synthetic_only'}
            def batch(self,ids):
                raw=np.zeros((len(ids),3,2400),np.float32)
                raw[:,0]=np.sin(np.arange(2400)*.1)
                return raw
        class Encoder:
            pass
        def fake_encode(model,x):
            return x.mean(-1)[:,:,None].expand(len(x),3,240)
        (entorno.ROOT/'tmp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=entorno.ROOT/'tmp') as d:
            cache=Path(d);cfg={'device':'cpu','encoding_batch_size':8}
            with patch('extraccion.encoder',return_value=Encoder()),patch('extraccion.encode',side_effect=fake_encode):
                values,key=encoded_grid(Store(),np.arange(5),'random',12,cfg,cache)
                self.assertEqual(values.shape,(5,480))
                again,key2=encoded_grid(Store(),np.arange(5),'random',12,cfg,cache)
                np.testing.assert_array_equal(values,again);self.assertEqual(key,key2)
                (cache/key/'embeddings.npy').write_bytes(b'synthetic corruption')
                with self.assertRaises(ValueError):encoded_grid(Store(),np.arange(5),'random',12,cfg,cache)

    def test_component_order_offset_invariance_and_half_isolation(self):
        raw=np.zeros((1,3,2400),np.float64)
        raw[0,0]=np.sin(np.arange(2400)*.13)
        actual=prepare_halves(raw)
        self.assertEqual(actual.shape,(2,3,3000));self.assertEqual(actual.dtype,np.float32)
        np.testing.assert_array_equal(actual[:,:2],0.)
        self.assertGreater(actual[:,2].std(),.9)
        shifted=raw+np.array([100000.,-200000.,50000.])[None,:,None]
        np.testing.assert_allclose(prepare_halves(shifted),actual,rtol=1e-4,atol=1e-5)
        changed=raw.copy();changed[:,:,1200:]=100*np.cos(np.arange(1200)*.07)
        np.testing.assert_array_equal(prepare_halves(changed)[0],actual[0])
        np.testing.assert_allclose(actual.mean(-1),0.,atol=1e-6)

    def test_future_features_do_not_change_observed_history(self):
        step=5*60*10**9;times=np.arange(20,dtype=np.int64)*step
        features=np.arange(20*480,dtype=np.float32).reshape(20,480)
        origin=times[12:13]
        a=sequence_history(times,features,origin,60)
        changed=features.copy();changed[13:]=-99999
        np.testing.assert_array_equal(sequence_history(times,changed,origin,60),a)
        keep=np.arange(20)!=8
        missing=sequence_history(times[keep],features[keep],origin,60)
        self.assertEqual(missing[0,7,-1],0)
        np.testing.assert_array_equal(missing[0,7,:480],0.)
        with self.assertRaises(ValueError):sequence_history(times[:12],features[:12],origin,60)

    def test_scaler_is_train_only_and_missing_values_neutral(self):
        rng=np.random.default_rng(2)
        x=np.concatenate([rng.normal(size=(8,3,480)),np.ones((8,3,1))],axis=-1).astype(np.float32)
        scaler=TrainScaler().fit(x[:4]);before=scaler.to_dict()
        x[4:,:,:480]+=1000
        changed=scaler.transform(x)
        self.assertEqual(before,scaler.to_dict())
        x[5,1,480]=0
        np.testing.assert_array_equal(scaler.transform(x)[5,1],0.)
        self.assertLessEqual(np.abs(changed[...,:480]).max(),5.)

    def test_positive_monotone_mean_initialization_and_padding_invariance(self):
        cfg={'dim':32,'history_minutes':60,'layers':2,'heads':4,'feedforward':64,'dropout':0.}
        torch.manual_seed(7);model=TransferCountModel(cfg,[1.,4.,12.]).eval()
        x=torch.randn(2,12,481);x[...,480]=1;x[:,3,480]=0
        np.testing.assert_allclose(model(x).detach().numpy(),[[1,4,12]]*2,rtol=1e-6)
        torch.nn.init.normal_(model.head[-1].weight,std=.1)
        p=model(x).detach()
        self.assertTrue((p>0).all() and (p.diff(dim=1)>=0).all())
        changed=x.clone();changed[:,3,:480]=9999
        torch.testing.assert_close(model(changed),p,rtol=1e-5,atol=1e-5)

    def test_lazy_batches_match_causal_eager_features(self):
        step=5*60*10**9;times=np.arange(20,dtype=np.int64)*step
        features=np.random.default_rng(11).normal(size=(20,480)).astype(np.float32)
        scaler=TrainScaler().fit(np.concatenate([features[:8],np.ones((8,1),np.float32)],axis=1)[:,None])
        origins=times[12:15]
        expected=scaler.transform(sequence_history(times,features,origins,60))
        lazy=FeatureBatches(features,times,origins,60,scaler,torch.device('cpu'))
        np.testing.assert_allclose(lazy.batch(torch.arange(3)).numpy(),expected,rtol=1e-6,atol=1e-6)

    def test_interrupted_training_resumes_same_parameters_and_optimizer(self):
        rng=np.random.default_rng(3);n=30
        features=rng.normal(size=(n,480)).astype(np.float32)
        times=np.arange(n,dtype=np.int64)*5*60*10**9
        labels=np.stack([np.arange(n)%3+1,np.arange(n)%5+3,np.arange(n)%7+10],axis=1).astype(np.float32)
        cand={'id':'synthetic','history_minutes':0,'dim':32,'layers':0,'heads':4,'feedforward':64,'dropout':.2}
        cfg={'device':'cpu','threads':1,'batch_size':8,'learning_rate':.001,'weight_decay':.05,
             'regularization':.05,'gradient_clip':1.,'epochs':2,'patience':5,'min_delta':1e-5}
        (entorno.ROOT/'tmp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=entorno.ROOT/'tmp') as tmp:
            a,b=Path(tmp)/'a',Path(tmp)/'b'
            fit(features,times,times,labels,24,cand,cfg,88,a,'same',False)
            original=torch.save;stopped=False
            def interrupt(value,path,*args,**kwargs):
                nonlocal stopped
                original(value,path,*args,**kwargs)
                if Path(path).name=='ultimo.pt' and not stopped:
                    stopped=True;raise RuntimeError('Synthetic interruption after epoch checkpoint')
            with patch('experimento_transfer.torch.save',side_effect=interrupt):
                with self.assertRaises(RuntimeError):fit(features,times,times,labels,24,cand,cfg,88,b,'same',False)
            fit(features,times,times,labels,24,cand,cfg,88,b,'same',True)
            left=torch.load(a/'ultimo.pt',weights_only=True);right=torch.load(b/'ultimo.pt',weights_only=True)
            for key in left['state_dict']:torch.testing.assert_close(left['state_dict'][key],right['state_dict'][key],rtol=0,atol=0)
            self.assertEqual(left['best_epoch'],right['best_epoch']);self.assertEqual(left['epoch'],right['epoch'])
            for key,items in left['optimizer']['state'].items():
                for field,value in items.items():torch.testing.assert_close(value,right['optimizer']['state'][key][field],rtol=0,atol=0)


if __name__=='__main__':unittest.main()
