import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
import fap_generation_enhancer as fap

class TestSettings(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(fap.DEFAULT, 1.15)
        self.assertEqual(fap._value(float("nan")), 1.15)
        self.assertEqual(fap._value(-1), 0)
        self.assertEqual(fap._value(9), 2)

    def test_rows(self):
        self.assertEqual(fap._positive_rows([0, 1], 4), [0, 1])
        self.assertEqual(fap._positive_rows([1, 0], 2), [1])
        self.assertEqual(fap._positive_rows([1], 3), [])
        self.assertIsNone(fap._positive_rows(None, 2))
        self.assertIsNone(fap._positive_rows([0, 1], 3))

    def test_tensors(self):
        import torch
        torch.manual_seed(123)
        x = torch.randn(2, 8, 16)
        y = fap.enhance_features(x, 1.15, 1.15, [0])
        self.assertTrue(torch.equal(x[1], y[1]))
        self.assertFalse(torch.equal(x[0], y[0]))
        self.assertTrue(torch.allclose(x[0].mean(0), y[0].mean(0), atol=1e-6))
        self.assertTrue(torch.isfinite(y).all())
        self.assertIs(fap.enhance_features(x, 0, 1.15, [0]), x)
        self.assertFalse(torch.equal(y, fap.enhance_features(x, 1.15, 0, [0])))
        self.assertIs(fap.enhance_features(x, 1.15, 1.15, []), x)
        self.assertEqual(fap.enhance_features(x.unsqueeze(-1), 1.15, 1.15, [0]).shape, x.unsqueeze(-1).shape)

if __name__ == "__main__":
    unittest.main()
