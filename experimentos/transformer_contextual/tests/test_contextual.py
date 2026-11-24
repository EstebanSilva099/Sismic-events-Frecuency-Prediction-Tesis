import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE.parents[1]/'ampliacion/src'))
from datos_contexto import causal_context, TrainScaler, ns, HOUR
from modelo_contextual import ContextCountModel, balanced_poisson

def windows():
    times = pd.date_range('2020-01-01',periods=180,freq='min',tz='UTC')+pd.Timedelta(minutes=1)
    frame = pd.DataFrame({'end_exclusive_utc':times})
    for metric in ['std','peak_abs']:
        for channel in ['BHE','BHN','BHZ']:
            frame[f'{metric}_{channel}'] = np.arange(180)+1.
    return frame

class ContextTests(unittest.TestCase):
    def test_future_samples_and_future_events_cannot_change_context(self):
        w = windows()
        events = pd.DataFrame({'origin_utc':pd.to_datetime(['2020-01-01T00:30Z','2020-01-01T01:00Z','2020-01-01T02:00Z'])})
        t = ns(['2020-01-01T01:00Z'])
        expected = causal_context(w,events,t,2)
        self.assertAlmostEqual(float(expected[0,-1,0]),np.log(2),places=6)
        changed = w.copy()
        changed.loc[ns(changed.end_exclusive_utc)>t[0],changed.columns[1:]] = 1e9
        events.loc[ns(events.origin_utc)>=t[0],'origin_utc'] = pd.Timestamp('2030-01-01',tz='UTC')
        np.testing.assert_array_equal(expected,causal_context(changed,events,t,2))
        self.assertAlmostEqual(expected[0,-1,7],1.)

    def test_current_complete_window_is_observed_but_next_is_not(self):
        w = windows()
        t = ns(['2020-01-01T01:00Z'])
        ev = pd.DataFrame({'origin_utc':pd.to_datetime([],utc=True)})
        context = causal_context(w,ev,t,1)
        self.assertAlmostEqual(context[0,0,1],np.log1p(np.arange(60)+1).mean(),places=6)
        self.assertEqual(context[0,0,7],1.)

    def test_missing_signal_context_is_marked_and_neutralized(self):
        w = windows().iloc[:0]
        ev = pd.DataFrame({'origin_utc':pd.to_datetime([],utc=True)})
        c = causal_context(w,ev,ns(['2020-01-01T01:00Z']),1)
        self.assertEqual(c[0,0,7],0)
        scaler = TrainScaler().fit(np.ones((4,1,8),np.float32),np.ones((4,64),np.float32))
        x,_ = scaler.transform(c,np.zeros((1,64),np.float32))
        np.testing.assert_array_equal(x[0,0,1:7],np.zeros(6))

    def test_scaler_never_fits_heldout_inputs(self):
        r = np.random.default_rng(5)
        train = r.normal(size=(8,24,8)).astype(np.float32)
        train[...,7] = 1
        emb = r.normal(size=(8,64)).astype(np.float32)
        scaler = TrainScaler().fit(train,emb)
        before = scaler.to_dict()
        scaler.transform(np.full((3,24,8),1e9),np.full((3,64),1e9))
        self.assertEqual(before,scaler.to_dict())

    def test_outputs_monotone_positive_and_initialized_to_train_means(self):
        cfg = {'dim':8,'heads':2,'layers':1,'feedforward':16,'dropout':0.,'history_hours':24}
        for kind in ['catalog_mlp','catalog_transformer','waveform_ssl','fusion_random','fusion_ssl']:
            model = ContextCountModel(cfg,kind,[1.,6.,24.]).eval()
            x,e = torch.randn(4,24,8),torch.randn(4,64)
            with torch.no_grad(): p = model(x,e)
            torch.testing.assert_close(p,torch.tensor([[1.,6.,24.]]).expand(4,-1))
            loss = balanced_poisson(model(x,e),torch.tensor([[0.,4.,35.]]).expand(4,-1),torch.tensor([1.,6.,24.]))
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            for parameter in model.parameters():
                if parameter.grad is not None: self.assertTrue(torch.isfinite(parameter.grad).all())
            with torch.no_grad(): model.head[-1].bias.copy_(torch.tensor([-100.,0.,100.]))
            p = model(x,e)
            self.assertTrue((p>0).all() and (torch.diff(p,dim=1)>=0).all())

    def test_catalog_controls_do_not_receive_waveform_information(self):
        cfg = {'dim':8,'heads':2,'layers':1,'feedforward':16,'dropout':0.,'history_hours':24}
        for kind in ['catalog_mlp','catalog_transformer']:
            model = ContextCountModel(cfg,kind,[1.,6.,24.]).eval()
            torch.nn.init.normal_(model.head[-1].weight)
            x,e = torch.randn(4,24,8),torch.randn(4,64)
            p = model(x,e)
            other = x.clone()
            other[...,1:] = 1e6
            torch.testing.assert_close(p,model(other,e*1e6))

    def test_waveform_only_does_not_receive_catalog_counts(self):
        cfg = {'dim':8,'heads':2,'layers':1,'feedforward':16,'dropout':0.,'history_hours':24}
        model = ContextCountModel(cfg,'waveform_ssl',[1.,6.,24.]).eval()
        torch.nn.init.normal_(model.head[-1].weight)
        x,e = torch.randn(4,24,8),torch.randn(4,64)
        other = x.clone()
        other[...,0] = 1e6
        torch.testing.assert_close(model(x,e),model(other,e))

if __name__=='__main__': unittest.main()
