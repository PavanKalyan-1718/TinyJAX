import math
import unittest
from tinyjax import Value,grad
class GradientTests(unittest.TestCase):
    def test_finite_differences(self):
        for i in range(-50,51):
            x=i/20;h=1e-6
            expected=(math.tanh((x+h)**2+2*(x+h))-math.tanh((x-h)**2+2*(x-h)))/(2*h)
            self.assertAlmostEqual(grad(lambda v:(v*v+2*v).tanh(),x),expected,places=6)
    def test_shared_and_repeat_backward(self):
        x=Value(3);y=x*x+x;y.backward();self.assertEqual(x.grad,7);y.backward();self.assertEqual(x.grad,7)
