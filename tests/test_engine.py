import unittest

import torch

from boost5070 import boost


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA GPU")
class BoostTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.m = torch.nn.Sequential(torch.nn.Linear(64, 128), torch.nn.GELU(), torch.nn.Linear(128, 10)).eval()

    def check(self, **kw):
        b = boost(self.m, precision="fp16", **kw)
        for shape in ((8, 64), (8, 64), (3, 64)):  # repeat input shape, then change it (graph re-capture)
            x = torch.randn(shape)
            ref = self.m(x)
            got = b(x).float().cpu()
            self.assertLess(((got - ref).norm() / ref.norm()).item(), 1e-2)

    def test_eager(self):
        self.check(graphs=False)

    def test_graphs(self):
        self.check(graphs=True)


if __name__ == "__main__":
    unittest.main()
