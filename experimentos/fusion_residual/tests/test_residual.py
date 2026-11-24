import sys
import unittest
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from modelo_residual import ResidualCountModel

class ResidualTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.context,self.embedding = torch.randn(6,24,8),torch.randn(6,64)
        self.base = torch.tensor([[.5,3.,20.]]).expand(6,-1)

    def test_initial_output_exactly_preserves_base(self):
        for kind in ['residual_catalog','residual_amplitude','residual_random','residual_ssl']:
            model = ResidualCountModel(kind).eval()
            prediction,delta = model(self.context,self.embedding,self.base)
            torch.testing.assert_close(prediction,self.base)
            torch.testing.assert_close(delta,torch.zeros_like(delta))

    def test_extreme_corrections_remain_positive_monotonic_and_bounded(self):
        model = ResidualCountModel('residual_ssl').eval()
        with torch.no_grad():
            model.gate.fill_(100)
            model.network[-1].bias.copy_(torch.tensor([-100.,0.,100.]))
        p,delta = model(self.context,self.embedding,self.base)
        self.assertTrue((p>0).all() and (p.diff(dim=1)>0).all())
        increments = torch.diff(p,dim=1,prepend=p.new_zeros((6,1)))
        original = torch.diff(self.base,dim=1,prepend=p.new_zeros((6,1)))
        self.assertTrue(((increments/original)>=.49999).all() and ((increments/original)<=2.00001).all())

    def test_catalog_control_ignores_both_signal_inputs(self):
        model = ResidualCountModel('residual_catalog').eval()
        torch.nn.init.normal_(model.network[-1].weight)
        a,_ = model(self.context,self.embedding,self.base)
        b,_ = model(self.context*100,self.embedding*100,self.base)
        torch.testing.assert_close(a,b)

    def test_amplitude_control_ignores_embedding(self):
        model = ResidualCountModel('residual_amplitude').eval()
        torch.nn.init.normal_(model.network[-1].weight)
        a,_ = model(self.context,self.embedding,self.base)
        b,_ = model(self.context,self.embedding*100,self.base)
        torch.testing.assert_close(a,b)

if __name__=='__main__': unittest.main()
