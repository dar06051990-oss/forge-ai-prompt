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

    def test_krea_tap_mixing(self):
        import torch
        torch.manual_seed(123)
        x = torch.randn(2, 8, 16, 12)
        y = fap.reweight_krea_taps(x, 1.15, [0])
        self.assertTrue(torch.equal(x[1], y[1]))
        self.assertFalse(torch.equal(x[0], y[0]))
        self.assertIs(fap.reweight_krea_taps(x, 0, [0]), x)
        ref = torch.randn(2, 8, 16)
        merged = fap.blend_krea_projection(ref, ref * 100, [0])
        self.assertTrue(torch.equal(merged[1], ref[1]))
        self.assertLessEqual((merged[0]-ref[0]).norm().item(), 2.001*ref[0].norm().item())

    def test_krea_dual_projection(self):
        import torch
        from types import SimpleNamespace
        from unittest.mock import patch
        class Fusion(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.projector = torch.nn.Linear(12, 1, bias=False)
                self.calls = 0
            def forward(self, x):
                self.calls += 1
                y = torch.nn.functional.normalize(x, dim=-1)
                return self.projector(y.transpose(-2,-1)).squeeze(-1)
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
        m = Fusion()
        x = torch.randn(2, 8, 12, 16)
        base = m(x)
        p = SimpleNamespace(sd_model=SimpleNamespace(forge_objects=SimpleNamespace(
            unet=FakeUnet(m))), extra_generation_params={})
        with patch.dict(sys.modules, {"backend.args": SimpleNamespace(dynamic_args=SimpleNamespace())}), patch.object(fap, "_target", return_value=(m, "Krea 2")):
            fap.configure(p, True, 1.15, 1.15, "Strong")
            wrapper = p.sd_model.forge_objects.unet.model_options["model_function_wrapper"]
            result = wrapper(lambda x,t: m(x), {"input":x,"timestep":0,"c":{},"cond_or_uncond":[0,1]})
            self.assertEqual(m.calls, 3)
            self.assertTrue(torch.equal(result[1], base[1]))
            self.assertFalse(torch.equal(result[0], base[0]))
            self.assertFalse(m._forward_hooks)
            self.assertFalse(m.projector._forward_pre_hooks)
            fap.detach(p)
            for mode in ("Adaptive", "Advanced"):
                weights = [1.0]*12
                weights[8] = 3.0
                fap.configure(p, True, 1.15, 1.15, mode, True, weights)
                wrapper = p.sd_model.forge_objects.unet.model_options["model_function_wrapper"]
                result = wrapper(lambda x,t: m(x), {"input":x,"timestep":0,"c":{},"cond_or_uncond":[0,1]})
                self.assertTrue(torch.equal(result[1], base[1]))
                self.assertFalse(torch.equal(result[0], base[0]))
                self.assertAlmostEqual(result[0].norm().item(), base[0].norm().item(), places=4)
                self.assertFalse(m._forward_hooks)
                self.assertFalse(m.projector._forward_pre_hooks)
                self.assertEqual(p.extra_generation_params["FAP Enhancement Mode"], mode)
                fap.detach(p)

    def test_adaptive_and_manual_taps(self):
        import torch
        torch.manual_seed(456)
        x = torch.randn(2, 8, 16, 12)
        y = fap.adaptive_taps(x, 1.15, 1.15, [0])
        self.assertTrue(torch.equal(x[1], y[1]))
        self.assertFalse(torch.equal(x[0], y[0]))
        self.assertAlmostEqual(x[0].norm().item(), y[0].norm().item(), places=4)
        self.assertIs(fap.adaptive_taps(x, 1, 0, [0], [1]*12), x)
        weights = [1.0]*12
        weights[3] = 0.0
        weights[8] = 2.0
        z = fap.adaptive_taps(x, 1, 0, [0], weights, False)
        self.assertTrue(torch.equal(z[0,...,3], torch.zeros_like(z[0,...,3])))
        self.assertTrue(torch.equal(z[0,...,8], x[0,...,8]*2))
        self.assertTrue(torch.equal(z[0,...,5], x[0,...,5]))
        self.assertTrue(torch.equal(z[1], x[1]))
        ref = torch.randn(2, 8, 16)
        merged = fap.blend_adaptive_projection(ref, ref*2+1, [0])
        self.assertAlmostEqual(ref[0].norm().item(), merged[0].norm().item(), places=4)
        self.assertTrue(torch.equal(ref[1], merged[1]))
        self.assertEqual(len(fap.strong_profile()), 12)
        self.assertEqual(fap._layer_weights([float("nan")]*12), (1.0,)*12)
        short = x[..., :11]
        self.assertIs(fap.adaptive_taps(short, 1, 0, [0]), short)

    def test_moss_value_scaling(self):
        import torch
        torch.manual_seed(42)
        x = torch.randn(2, 7, 12)
        text = torch.randn(2, 3, 4)
        gain = fap.moss_token_gains(text, 1.15, 1.15, [0])
        for fused in (False, True):
            y = fap.moss_scale_values(x, 4, 3, [0], gain, fused)
            self.assertTrue(torch.equal(x[1], y[1]))
            self.assertTrue(torch.equal(x[:, :4], y[:, :4]))
            start = 8 if fused else 0
            self.assertTrue(torch.equal(x[:, :, :start], y[:, :, :start]))
            self.assertFalse(torch.equal(x[0,4:,start:], y[0,4:,start:]))
            self.assertTrue(torch.allclose(y[0,4:,start:], x[0,4:,start:] * gain[0]))
        self.assertIs(fap.moss_scale_values(x, 5, 3, [0], gain), x)
        self.assertIsNone(fap.moss_token_gains(text, 0, 1.15, [0]))
        self.assertFalse(torch.equal(gain, fap.moss_token_gains(text, 1.15, 0, [0])))

    def test_moss_native_hooks(self):
        import torch
        from types import SimpleNamespace
        from unittest.mock import patch
        class Block(torch.nn.Module):
            def __init__(self, fused):
                super().__init__()
                self.fused_qkv = fused
                self.proj = torch.nn.ModuleDict({
                    "qkv" if fused else "v": torch.nn.Linear(4, 12 if fused else 4, bias=False)
                })
            def forward(self, x):
                y = self.proj["qkv" if self.fused_qkv else "v"](x)
                return y[..., -4:]
        class Moss(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.text_embedder = torch.nn.Linear(4, 4)
                self.video_embedder = torch.nn.Linear(4, 4)
                self.layers = torch.nn.ModuleList([Block(False), Block(True)])
            def forward(self, x, t, context):
                txt = self.text_embedder(context)
                img = self.video_embedder(x.flatten(2).transpose(1,2))
                z = torch.cat([img,txt], dim=1)
                for layer in self.layers:
                    z = layer(z)
                return z
        model = Moss()
        x = torch.randn(2,4,2,2)
        context = torch.randn(2,3,4)
        payload = {"input":x, "timestep":0, "c":{"context":context}, "cond_or_uncond":[0,1]}
        base = model(x,0,context)
        active, skipped = [], []
        dynamic = SimpleNamespace(ref_latents=[], is_referencing=False)
        def run():
            return fap.run_moss_attention(model, model, payload, None, 1.15,1.15, active.append, skipped.append)
        with patch.dict(sys.modules, {"backend.args": SimpleNamespace(dynamic_args=dynamic)}):
            y = run()
            self.assertEqual(active, [2,2])
            self.assertFalse(skipped)
            self.assertTrue(torch.equal(y[1], base[1]))
            self.assertTrue(torch.equal(y[:, :4], base[:, :4]))
            self.assertFalse(torch.equal(y[0,4:], base[0,4:]))
            self.assertTrue(torch.equal(model(x,0,context), base))
            def fail(*args, **kwargs):
                model(*args, **kwargs)
                raise RuntimeError("test")
            with self.assertRaises(RuntimeError):
                fap.run_moss_attention(model, fail, payload, None,1.15,1.15,active.append,skipped.append)
            for module in model.modules():
                self.assertFalse(module._forward_hooks)
            dynamic.ref_latents = [x]
            self.assertTrue(torch.equal(run(), base))
            self.assertTrue(skipped)

if __name__ == "__main__":
    unittest.main()
