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

    def test_strong_features(self):
        import torch
        torch.manual_seed(123)
        for label, shape in (("Krea 2", (2, 8, 12, 16)),
                             ("MOSS Image", (2, 8, 16)),
                             ("Qwen 2.1", (2, 8, 16))):
            x = torch.randn(shape)
            y = fap.enhance_input_features(x, 1.15, 1.15, [0], label)
            soft = fap.enhance_features(x, 1.15, 1.15, [0])
            self.assertTrue(torch.equal(x[1], y[1]))
            self.assertFalse(torch.equal(x[0], y[0]))
            self.assertGreater((y-x).norm().item(), (soft-x).norm().item())
            self.assertTrue(torch.isfinite(y).all())
            self.assertLessEqual((y[0]-x[0]).norm().item(), 1.251*x[0].norm().item())
            self.assertIs(fap.enhance_input_features(x, 0, 1.15, [0], label), x)
            self.assertIs(fap.enhance_input_features(x, 1.15, 1.15, [], label), x)
            self.assertFalse(torch.equal(y, fap.enhance_input_features(x, 1.15, 0, [0], label)))

    def test_wrapper_modes_and_cleanup(self):
        import torch
        from types import SimpleNamespace
        from unittest.mock import patch
        class FakeUnet:
            def __init__(self, module, options=None):
                self.module = module
                self.model_options = dict(options or {})
            def clone(self):
                return FakeUnet(self.module, self.model_options)
            def get_model_object(self, name):
                return self.module
            def set_model_unet_function_wrapper(self, wrapper):
                self.model_options["model_function_wrapper"] = wrapper
        layer = torch.nn.Linear(16, 16, bias=False)
        x = torch.randn(2, 8, 16)
        base = layer(x)
        old = lambda fn, payload: fn(payload["input"], payload["timestep"], **payload["c"])
        p = SimpleNamespace(sd_model=SimpleNamespace(forge_objects=SimpleNamespace(
            unet=FakeUnet(layer, {"model_function_wrapper": old}))),
            extra_generation_params={})
        with patch.dict(sys.modules, {"backend.args": SimpleNamespace(dynamic_args=SimpleNamespace())}), patch.object(fap, "_target", return_value=(layer, "MOSS Image")):
            for mode in ("Soft", "Strong"):
                fap.configure(p, True, 1.15, 1.15, mode)
                wrapper = p.sd_model.forge_objects.unet.model_options["model_function_wrapper"]
                out = wrapper(lambda x,t: layer(x), {"input":x,"timestep":0,"c":{},"cond_or_uncond":[0,1]})
                self.assertTrue(torch.equal(out[1], base[1]))
                self.assertFalse(torch.equal(out[0], base[0]))
                self.assertEqual(p.extra_generation_params["FAP Enhancement Mode"], mode)
                self.assertFalse(layer._forward_pre_hooks)
                self.assertFalse(layer._forward_hooks)
                with self.assertRaises(RuntimeError):
                    def fail(x,t):
                        layer(x)
                        raise RuntimeError("test")
                    wrapper(fail, {"input":x,"timestep":0,"c":{},"cond_or_uncond":[0,1]})
                self.assertFalse(layer._forward_pre_hooks)
                self.assertFalse(layer._forward_hooks)
                fap.detach(p)
                self.assertIs(p.sd_model.forge_objects.unet.model_options["model_function_wrapper"], old)

if __name__ == "__main__":
    unittest.main()
