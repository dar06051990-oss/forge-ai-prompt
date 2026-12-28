"""Structural/callback tests without launching Forge or a GPU worker."""
import importlib.util
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
import fap_preset_store as store


class Component:
    all = []
    def __init__(self, *args, **kwargs):
        self.args, self.kwargs, self.events = args, kwargs, []
        self.all.append(self)
    def __enter__(self):
        return self
    def __exit__(self, *_):
        pass
    def click(self, fn=None, **kwargs):
        event = types.SimpleNamespace(fn=fn, kwargs=kwargs, followups=[])
        def then(fn, **kw):
            event.followups.append((fn, kw))
        event.then = then
        self.events.append(("click", event))
        return event
    change = click
    expand = click


def module(name, **kwargs):
    obj = types.ModuleType(name)
    obj.__dict__.update(kwargs)
    return obj


class UITest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.builtin = self.root / "presets"
        self.builtin.mkdir()
        (self.builtin / "Enhance prompt.txt").write_text("original", encoding="utf-8")
        self.gr = module("gradio", Request=object, update=lambda **kw: kw, Info=lambda *_: None, Warning=lambda *_: None)
        for key in ("Accordion", "Row", "Column", "Radio", "Dropdown", "Button", "State", "HTML", "Group", "Markdown", "Textbox", "Image", "Checkbox", "Slider"):
            setattr(self.gr, key, type(key, (Component,), {}))
        self.settings = {}
        self.options = types.SimpleNamespace(data={}, add_option=lambda k, opt: self.settings.__setitem__(k, opt))
        shared = module("modules.shared", opts=self.options, OptionInfo=lambda *args, **kw: (args, kw))
        callbacks = module("modules.script_callbacks", on_app_started=lambda *_: None,
                           on_after_component=lambda *_: None, on_ui_settings=lambda *_: None)
        scripts = module("modules.scripts", Script=object, AlwaysVisible=True)
        modules = module("modules", shared=shared, script_callbacks=callbacks, scripts=scripts)
        imports = {
            "gradio": self.gr, "modules": modules, "modules.shared": shared,
            "modules.script_callbacks": callbacks, "modules.scripts": scripts,
            "modules.call_queue": module("modules.call_queue", queue_lock=threading.Lock()),
            "runtime_install": module("runtime_install"),
            "fap_worker_client": module("fap_worker_client"),
            "fap_generation_enhancer": module("fap_generation_enhancer"),
            "fap_clipboard": module("fap_clipboard", native_image=lambda *_: None),
            "fap_tagger": module("fap_tagger", build_tagger_ui=lambda *_: None),
            "fap_json_builder": module("fap_json_builder", build=lambda *_: None),
            "fap_encoder_catalog": module("fap_encoder_catalog", resolve_encoder=lambda *_: None),
            "fap_resolution_transfer": module("fap_resolution_transfer", after_component=lambda *_: None),
        }
        self.mocks = patch.dict(sys.modules, imports)
        self.mocks.start()
        self.store_patch = patch.multiple(store, BUILTIN=self.builtin, USER=self.root/"user_presets",
                                         DELETED=self.root/"user_presets"/"_deleted.json")
        self.store_patch.start()
        spec = importlib.util.spec_from_file_location("fap_ui_under_test", ROOT/"scripts"/"forge_ai_prompt.py")
        self.ui = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.ui)
        self.ui.STATE = self.root / "settings.json"
        Component.all.clear()

    def tearDown(self):
        self.store_patch.stop()
        self.mocks.stop()
        self.temp.cleanup()

    def test_ui_both_tabs_and_panels(self):
        for img2img in [False, True]:
            # Build the whole Script including its legacy enhancement controls.
            self.ui.Script().ui(img2img)
        ids = [c.kwargs["elem_id"] for c in Component.all if c.kwargs.get("elem_id")]
        self.assertEqual(len(ids), len(set(ids)))
        for suffix in ("t2i", "i2i", "llm_t2i", "llm_i2i"):
            self.assertIn("fap_preset_editor_" + suffix, ids)
            self.assertIn("fap_output_" + suffix, ids)
        self.assertIn("fap_clip_type_t2i", ids)
        self.assertNotIn("fap_clip_type_llm_t2i", ids)
        hooks = [e for c in Component.all for _,e in c.events if e.fn in
                 (self.ui._editor_save, self.ui._editor_delete, self.ui._editor_duplicate)]
        self.assertEqual(len(hooks), 12)
        self.assertTrue(all(len(e.followups) == 1 for e in hooks))
        self.ui._llm_settings()
        self.assertIn("fap_llm_connection_test", self.settings)
        self.assertIs(self.settings["fap_llm_unsloth_auto_unload"][0][0], True)
        unload_buttons = [c for c in Component.all if (c.kwargs.get("elem_id") or "").startswith("fap_llm_unload_")]
        self.assertEqual(len(unload_buttons), 2)
        self.assertTrue(all(c.args[0] == "⏏︎" and c.kwargs["min_width"] == 40 for c in unload_buttons))
        self.assertTrue(all("fap-llm-unload-icon" in c.kwargs["elem_classes"] for c in unload_buttons))
        self.assertTrue(all("fap-llm-unload-hidden" in c.kwargs["elem_classes"] for c in unload_buttons))
        self.assertTrue(all(c.events[0][1].fn is self.ui._llm_manual_unload for c in unload_buttons))
        self.assertEqual(self.settings["fap_llm_api_key"][0][3]["type"], "password")

    def test_shared_preset_and_saved_model(self):
        self.ui._editor_save("New preset", "custom instructions", None)
        self.assertEqual(self.ui._load_preset("New preset"), "custom instructions")
        self.ui._save_config("Z:/models", "encoder.safetensors", "moss_image")
        conn = self.ui._llm_connection()
        self.ui._llm_save_model("qwen-vl", conn.identity)
        self.assertEqual(self.ui._read_config()["encoder_name"], "encoder.safetensors")
        self.assertEqual(self.ui._read_config()["llm_model_choices"][conn.identity], "qwen-vl")
        with patch.object(self.ui.fap_llm_api, "discover_models", return_value=(["other", "qwen-vl"], "catalog")):
            result, identity = self.ui._llm_refresh(None)
        self.assertEqual((result["value"], identity), ("qwen-vl", conn.identity))
        self.ui._editor_delete("New preset", "")
        self.assertNotIn("New preset", store.list_names())

    def test_auto_unload_only_unsloth_and_preserve_result_on_failure(self):
        self.options.data.update(fap_llm_provider="Unsloth", fap_llm_release_forge=False)
        conn = self.ui._llm_connection()
        args = ("qwen-vl", conn.identity, "test", "Enhance prompt",
                None, 512, .7, 64, .95, False, "Enhance text", False)
        with patch.object(self.ui.fap_llm_api, "generate", return_value="result"), \
             patch.object(self.ui.fap_llm_api, "unload_model", side_effect=RuntimeError("HTTP 403")) as unload:
            self.assertEqual(self.ui._llm_generate(*args), "result")
            unload.assert_called_once_with(conn, "qwen-vl")
            self.options.data["fap_llm_unsloth_auto_unload"] = False
            self.assertEqual(self.ui._llm_generate(*args), "result")
            self.assertEqual(unload.call_count, 1)
            self.options.data["fap_llm_provider"] = "LM Studio"
            self.options.data["fap_llm_unsloth_auto_unload"] = True
            lm = self.ui._llm_connection()
            self.assertEqual(self.ui._llm_generate(args[0], lm.identity, *args[2:]), "result")
            self.assertEqual(unload.call_count, 1)

    def test_manual_unload_guard_and_setting_visibility(self):
        self.options.data["fap_llm_provider"] = "Unsloth"
        conn = self.ui._llm_connection()
        self.assertFalse(self.ui._llm_show_manual_unload())
        with patch.object(self.ui.fap_llm_api, "unload_model", return_value="qwen-vl") as unload:
            self.ui._llm_manual_unload("qwen-vl", conn.identity)
            unload.assert_not_called()
            self.options.data["fap_llm_unsloth_auto_unload"] = False
            self.assertTrue(self.ui._llm_show_manual_unload())
            self.ui._llm_manual_unload("qwen-vl", "old-server")
            unload.assert_not_called()
            self.ui._llm_manual_unload("qwen-vl", conn.identity)
            unload.assert_called_once_with(conn, "qwen-vl")
            self.options.data["fap_llm_provider"] = "LM Studio"
            self.assertFalse(self.ui._llm_show_manual_unload())

    def test_manual_id_after_catalog_failure(self):
        conn = self.ui._llm_connection()
        with patch.object(self.ui.fap_llm_api, "discover_models", side_effect=RuntimeError("test failure")):
            result, identity = self.ui._llm_refresh(None)
        self.assertEqual(identity, conn.identity)
        self.assertEqual(result["choices"], [])
        self.options.data["fap_llm_release_forge"] = False
        with patch.object(self.ui.fap_llm_api, "generate", return_value="result") as generate:
            result = self.ui._llm_generate("manual-model", identity, "test", "Enhance prompt",
                                          None, 512, .7, 64, .95, False, "Enhance text", False)
            self.assertEqual(result, "result")
            self.assertEqual(generate.call_args.args[1], "manual-model")

    def test_generation_reads_updated_preset_and_does_not_run_on_stale_server(self):
        conn = self.ui._llm_connection()
        self.options.data["fap_llm_release_forge"] = False
        self.ui._editor_save("Enhance prompt", "updated", "Enhance prompt")
        with patch.object(self.ui.fap_llm_api, "generate", return_value="result") as generate:
            result = self.ui._llm_generate("llm", conn.identity, "test", "Enhance prompt",
                                          None, 512, .7, 64, .95, False, "Enhance text", False)
            self.assertEqual(result, "result")
            self.assertEqual(generate.call_args.args[3], "updated")
            self.options.data["fap_llm_provider"] = "Unsloth"
            self.assertEqual(self.ui._llm_generate("llm", conn.identity, "test", "Enhance prompt",
                                                 None, 512, .7, 64, .95, False, "Enhance text", False), {})
            self.assertEqual(generate.call_count, 1)


if __name__ == "__main__":
    unittest.main()
