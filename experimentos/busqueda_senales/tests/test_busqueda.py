"""Fixtures sinteticas: causalidad, objetivos, SSL y reanudacion."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parents[1]
PROJECT=HERE.parents[1]
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(PROJECT/'ampliacion/src'))
sys.path.insert(0,str(HERE.parent/'transformer_contextual'))
from datos_historia import hourly_history,HistoryScaler
from datos_contexto import ns
from modelo_historia import WaveHistoryModel,count_loss,estimate_dispersion
import busqueda
from comun import write_json

def windows():
    df=pd.DataFrame({'end_exclusive_utc':pd.date_range('2020-01-01',periods=180,freq='min',tz='UTC')+pd.Timedelta(minutes=1)})
    for m in ['std','peak_abs']:
        for c in ['BHE','BHN','BHZ']: df[f'{m}_{c}']=np.arange(180)+1.
    df['n_1h']=0
    return df

class SearchTests(unittest.TestCase):
    def setUp(self): torch.set_num_threads(1)

    def test_history_uses_past_and_current_completed_window_only(self):
        df=windows()
        times=ns(pd.date_range('2020-01-01',periods=36,freq='5min',tz='UTC')+pd.Timedelta(minutes=1))
        features=np.repeat(np.arange(36)[:,None],64,axis=1).astype(float)
        origin=ns(['2020-01-01T02:01Z'])
        expected=hourly_history(df,times,features,origin,1)
        np.testing.assert_allclose(expected[0,0,:64],np.arange(13,25).mean())
        np.testing.assert_allclose(expected[0,0,64:128],np.arange(13,25).std(),rtol=1e-6)
        self.assertEqual(expected[0,0,134],1.)
        self.assertEqual(expected[0,0,135],1.)
        changed=features.copy();changed[times>origin[0]]=1e9
        future=ns(df.end_exclusive_utc)>origin[0]
        df.loc[future,[c for c in df if c.startswith('std_') or c.startswith('peak_abs_')]]=1e9
        df['n_1h']=999999
        np.testing.assert_array_equal(expected,hourly_history(df,times,changed,origin,1))

    def test_missing_history_and_training_only_scaling(self):
        rng=np.random.default_rng(4)
        train=rng.normal(size=(8,24,136)).astype(np.float32);train[...,134:]=1
        current=rng.normal(size=(8,64)).astype(np.float32)
        scaler=HistoryScaler().fit(train,current)
        original=scaler.to_dict()
        missing=np.zeros((2,24,136),np.float32)
        x,_=scaler.transform(missing,np.ones((2,64),np.float32)*1e9)
        np.testing.assert_array_equal(x,np.zeros_like(x))
        scaler.transform(np.ones((2,24,136),np.float32)*1e9,np.zeros((2,64),np.float32))
        self.assertEqual(original,scaler.to_dict())

    def test_nb_loss_matches_independent_distribution_and_has_finite_gradient(self):
        mu=torch.tensor([[.8,5.,20.],[1.,8.,30.]],dtype=torch.float64,requires_grad=True)
        y=torch.tensor([[0.,3.,18.],[2.,9.,40.]],dtype=torch.float64)
        means=torch.tensor([1.,6.,24.],dtype=torch.float64)
        alpha=torch.tensor([.5,.2,.1],dtype=torch.float64)
        actual=count_loss(mu,y,means,'negative_binomial',alpha)
        reference=(-torch.distributions.NegativeBinomial(total_count=1/alpha,logits=(mu*alpha).log()).log_prob(y)/means).mean()
        torch.testing.assert_close(actual,reference,rtol=1e-10,atol=1e-10)
        actual.backward();self.assertTrue(torch.isfinite(mu.grad).all())
        self.assertTrue(torch.isfinite(estimate_dispersion(y)).all())

    def test_initial_mean_monotonicity_and_ssl_does_not_train_count_head(self):
        cfg={'hours':6,'dim':8,'heads':2,'layers':1,'feedforward':16,'dropout':0.}
        model=WaveHistoryModel(cfg,[1.,6.,24.])
        x=torch.randn(4,6,136);x[...,134:]=1
        current=torch.randn(4,64)
        expected=torch.tensor([[1.,6.,24.]]).expand(4,-1)
        torch.testing.assert_close(model(x,current),expected)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
        loss,_=model.ssl_loss(x)
        loss.backward();optimizer.step()
        torch.testing.assert_close(model(x,current),expected)
        self.assertTrue(any(p.grad is not None for p in model.blocks.parameters()))
        x[...,134:]=0
        with self.assertRaisesRegex(ValueError,'dos tokens'): model.ssl_loss(x)
        with torch.no_grad(): model.head[-1].bias.copy_(torch.tensor([-100.,0.,100.]))
        p=model(x,current)
        self.assertTrue((p>0).all() and (torch.diff(p,dim=1)>0).all())

    def test_resume_reproduces_optimizer_and_parameters(self):
        rng=np.random.default_rng(7)
        x=rng.normal(size=(16,24,136)).astype(np.float32);x[...,134:]=1
        current=rng.normal(size=(16,64)).astype(np.float32)
        y=np.cumsum(rng.poisson([1.,5.,18.],size=(16,3)),axis=1).astype(np.float32)
        candidate={'hours':6,'dim':8,'heads':2,'layers':1,'feedforward':16,'dropout':.2,'loss':'poisson','learning_rate':.001}
        cfg={'threads':1,'epochs':2,'patience':10,'batch_size':4,'weight_decay':.01,'gradient_clip':1.,'delta_penalty':.01,'min_delta':1e-6}
        temp=(PROJECT.parent/'tmp').resolve();temp.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp,prefix='wave_search_synthetic_') as name:
            root=Path(name).resolve();self.assertTrue(root.is_relative_to(temp))
            direct=root/'direct';resumed=root/'resumed'
            a=busqueda.fit(x,current,y,12,candidate,'wave_ssl',cfg,direct,3,torch.device('cpu'),'SYNTHETIC',False)
            def stop_after_first(path,value):
                write_json(path,value)
                if Path(path).name=='historia.json' and len(value)==1: raise KeyboardInterrupt()
            with patch.object(busqueda,'write_json',stop_after_first):
                with self.assertRaises(KeyboardInterrupt):
                    busqueda.fit(x,current,y,12,candidate,'wave_ssl',cfg,resumed,3,torch.device('cpu'),'SYNTHETIC',False)
            b=busqueda.fit(x,current,y,12,candidate,'wave_ssl',cfg,resumed,3,torch.device('cpu'),'SYNTHETIC',True)
            np.testing.assert_array_equal(a[0],b[0])
            da=torch.load(direct/'ultimo.pt',weights_only=True)['model']
            rb=torch.load(resumed/'ultimo.pt',weights_only=True)['model']
            for key in da: torch.testing.assert_close(da[key],rb[key],rtol=0,atol=0)

    def test_optimal_constant_target_retains_epoch_zero(self):
        rng=np.random.default_rng(8)
        x=rng.normal(size=(12,24,136)).astype(np.float32);x[...,134:]=1
        current=np.zeros((12,64),np.float32)
        y=np.tile(np.array([1.,6.,24.],np.float32),(12,1))
        candidate={'hours':6,'dim':8,'heads':2,'layers':1,'feedforward':16,'dropout':0.,'loss':'poisson','learning_rate':.001}
        cfg={'threads':1,'epochs':2,'patience':1,'batch_size':4,'weight_decay':.01,'gradient_clip':1.,'delta_penalty':.01,'min_delta':1e-6}
        temp=(PROJECT.parent/'tmp').resolve();temp.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp,prefix='wave_constant_synthetic_') as name:
            folder=Path(name).resolve();self.assertTrue(folder.is_relative_to(temp))
            p,score,epoch,*_=busqueda.fit(x,current,y,8,candidate,'random',cfg,folder,2,torch.device('cpu'),'SYNTHETIC',False)
            self.assertEqual(epoch,0);self.assertEqual(score,0)
            np.testing.assert_array_equal(p,y[8:])

if __name__=='__main__': unittest.main()
