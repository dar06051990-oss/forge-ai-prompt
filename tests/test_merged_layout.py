"""Offline smoke tests for the unified Forge panel, no model/runtime startup."""
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
import fap_preset_store as presets

class FakeGradio:
    def __init__(self):
        self.stack, self.items, self.events = [], [], []
        self.module = types.ModuleType("gradio")
        for kind in ("Row", "Column", "Accordion", "Tabs", "Tab", "Group", "HTML",
                     "Button", "State", "Slider", "Checkbox", "Textbox", "Image",
                     "Markdown", "Radio", "Dropdown"):
            setattr(self.module, kind, self.factory(kind))
        self.module.Request = type("Request", (), {})
        self.module.update = lambda **kw: kw

    def factory(self, kind):
        ui = self
        class Item:
            def __init__(self, *args, **kw):
                self.kind, self.args, self.kw = kind, args, kw
                self.parent = ui.stack[-1] if ui.stack else None
                ui.items.append(self)
            def __enter__(self):
                ui.stack.append(self)
                return self
            def __exit__(self, *args):
                ui.stack.pop()
            def __getattr__(self, name):
                if name not in ("click", "change", "then", "input", "select"):
                    raise AttributeError(name)
                def call(*args, **kw):
                    ui.events.append((self, name, args, kw))
                    return self
                return call
        return Item

def load_panel(img2img):
    ui = FakeGradio()
    modules = types.ModuleType("modules")
    modules.scripts = types.SimpleNamespace(Script=object, AlwaysVisible=True)
    modules.shared = types.SimpleNamespace(opts=types.SimpleNamespace(data={}))
    modules.script_callbacks = types.SimpleNamespace(on_ui_settings=lambda fn: None,
                                                      on_app_started=lambda fn: None,
                                                      on_after_component=lambda fn: None)
    mocks = {name: types.ModuleType(name) for name in
             ("runtime_install", "fap_worker_client", "fap_generation_enhancer")}
    with patch.dict(sys.modules, {"gradio": ui.module, "modules": modules, **mocks}):
        sys.modules.pop("fap_tagger", None)
        sys.modules.pop("fap_json_builder", None)
        spec = importlib.util.spec_from_file_location("test_merged_fap", ROOT / "scripts" / "forge_ai_prompt.py")
        panel = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(panel)
        panel._read_config = lambda: {}
        panel._scan_models = lambda folder: []
        return panel.Script().ui(img2img), ui

class MergedUITests(unittest.TestCase):
    def test_sections_and_settings(self):
        for img2img in (False, True):
            result, ui = load_panel(img2img)
            name = lambda x: x.args[0] if x.args else None
            root = next(x for x in ui.items if (x.kw.get("elem_id") or "").startswith("fap_panel_"))
            self.assertEqual(root.kind, "Accordion")
            self.assertEqual(name(root), "AI Prompt")
            self.assertIsNone(root.parent)
            sections = [x for x in ui.items if x.kind == "Accordion" and x.parent is root]
            self.assertEqual(list(map(name, sections)),
                             ["AI Prompt", "LLM Promt", "Tagger Prompt", "Image Generation Enhancement", "JSON Builder Plus"])
            self.assertTrue(all(x.parent is sections[0].parent and x.kw["open"] is False for x in sections))
            self.assertFalse(any(x.kind in ("Tabs", "Tab") for x in ui.items))
            gen = next(x for x in ui.items if x.kind == "Accordion" and name(x) == "Generation settings")
            self.assertIs(gen.parent, sections[0])
            self.assertEqual(len(result), 27)
            self.assertEqual([x.kw["label"] for x in result[:5]], ["Enable Generation Enhancement",
              "Enhancement Strength", "Object Focus", "Enhancement Mode", "Preserve Conditioning RMS"])
            self.assertEqual([x.kw["label"] for x in result[5:17]], [f"Tap {i:02d}" for i in range(1,13)])
            self.assertEqual([x.kw["label"] for x in result[17:]], [
                "Parallel guidance (eta)", "Guidance norm limit (0 = off)", "Momentum",
                "Layers to skip (zero-based)", "SLG scale (Standard only)", "Start fraction",
                "End fraction", "Reinjection weight", "Subject phrases", "Maximum refinement steps"])
            self.assertEqual(result[3].kw["choices"], ["Soft", "Strong", "Adaptive", "Advanced",
                             "APG", "Simple SLG", "Standard SLG", "Prompt Reinjection", "Attend-and-Excite"])
            for label in ("WD14", "CL v2.01a", "Past", "Generate Tags", "Generate Text"):
                self.assertTrue(any(x.kind == "Button" and name(x) == label for x in ui.items))
            self.assertTrue(all(x.kw.get("elem_id", "").endswith("i2i" if img2img else "t2i")
                                for x in ui.items if (x.kw.get("elem_id") or "").startswith("fap_panel_")))
            for button_name in ("Generate Text", "Generate Tags"):
                button = next(x for x in ui.items if x.kind == "Button" and name(x) == button_name)
                self.assertTrue(any(x is button and event == "click" for x, event, _, _ in ui.events))

    def test_presets(self):
        new_names = {"ANIMA", "MiniMax H3", "FLUX.1", "FLUX.2 Klein", "SDXL", "Pony",
                     "Illustrious", "NoobAI", "Z-Image", "Qwen Image Edit"}
        old_names = {"Comfy - FLUX.3 Klein (adapted)", "Comfy - Krea 2 (adapted)",
                     "Comfy - MOSS Image (adapted)", "Comfy - Qwen Image 2.1 (adapted)",
                     "Enhance prompt", "Image to prompt"}
        self.assertTrue((new_names | old_names) <= set(presets.list_names()))
        self.assertEqual(len({presets.load(n) for n in new_names}), len(new_names))
        self.assertTrue(all(len(presets.load(n)) > 200 for n in new_names))

if __name__ == "__main__":
    unittest.main()
