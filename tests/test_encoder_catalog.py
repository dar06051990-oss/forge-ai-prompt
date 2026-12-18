import ast
import sys
import types
import tempfile
import threading
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch, Mock
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"backend"))
import fap_encoder_catalog as cat


class EncoderCatalogTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)/"models"/"text_encoder"
        self.root.mkdir(parents=True)
        self.sub=self.root/"text encoder"
        self.sub.mkdir()
        self.file=self.sub/"qwen3-vl-4b-heretic.safetensors"
        self.file.write_bytes(b"stub")
    def tearDown(self):
        self.temp.cleanup()

    def test_existing_nested_file_with_windows_separators(self):
        for name in ("text encoder/qwen3-vl-4b-heretic.safetensors",
                     r"text encoder\qwen3-vl-4b-heretic.safetensors"):
            root,n,file=cat.resolve_encoder(self.root,name)
            self.assertEqual(root,self.root.resolve())
            self.assertEqual(n,"text encoder/qwen3-vl-4b-heretic.safetensors")
            self.assertEqual(file,self.file)
        self.assertIn(n,cat.scan(self.root))
        self.assertEqual(cat.retain_selection(cat.scan(self.root),name),n)

    def test_missing_and_traversal_rejected(self):
        for bad in ("../oops.safetensors",r"C:\models\x.safetensors","/tmp/x.safetensors",
                    r"..\x.safetensors","file.onnx","x.safetensors:stream"):
            with self.assertRaises(ValueError): cat.resolve_encoder(self.root,bad)
        with self.assertRaisesRegex(FileNotFoundError,"Selected encoder does not exist"):
            cat.resolve_encoder(self.root,"missing.safetensors")

    def test_junction_like_symlink_folder_and_cycle(self):
        store=Path(self.temp.name)/"shared"
        store.mkdir()
        (store/"vision.safetensors").write_bytes(b"stub")
        try:
            (self.root/"shared").symlink_to(store,target_is_directory=True)
            (store/"loop").symlink_to(self.root,target_is_directory=True)
        except OSError:
            self.skipTest("symlinks not available")
        names=cat.scan(self.root)
        self.assertIn("shared/vision.safetensors",names)
        self.assertLess(len(names),5)
        root,n,file=cat.resolve_encoder(self.root,"shared/vision.safetensors")
        self.assertEqual(file.parent,self.root/"shared")
        self.assertEqual(file.resolve(),store/"vision.safetensors")

    def test_actual_generation_gate_does_not_depend_on_list(self):
        # Execute the real function in isolation with a mocked local worker:
        # a valid selected model must load even if the cached scanner is empty.
        script=Path(__file__).resolve().parents[1]/"scripts"/"forge_ai_prompt.py"
        tree=ast.parse(script.read_text(encoding="utf-8"))
        func=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="_generate")
        module=ast.Module(body=[func],type_ignores=[])
        ast.fix_missing_locations(module)
        worker=Mock(return_value={"ok":True,"text":"caption"})
        queue=types.ModuleType("modules.call_queue"); queue.queue_lock=threading.RLock()
        g={"Path":Path,"tempfile":tempfile,"subprocess":subprocess,
           "runtime_install":types.SimpleNamespace(ready=lambda:True,CORE="private-core"),
           "resolve_encoder":cat.resolve_encoder,"LOCK":threading.RLock(),
           "_run_worker_console":worker,"_release_forge_models_for_text":lambda:None,
           "_scan_models":Mock(side_effect=AssertionError("Must not use stale scan"))}
        exec(compile(module,str(script),"exec"),g)
        with patch.dict(sys.modules,{"modules.call_queue":queue}):
            result=g["_generate"](str(self.root),self.file.relative_to(self.root).as_posix(),"moss_image","describe","system",
                Image.new("RGB",(8,8)),32,.2,32,.9,False,"JSON layout",True,raise_errors=True)
            self.assertEqual(result,"caption")
            p=worker.call_args.args[0]
            self.assertEqual(p["encoder_file"],str(self.file))
            self.assertTrue(p["vision_mode"])
            with self.assertRaisesRegex(FileNotFoundError,"Selected encoder does not exist"):
                g["_generate"](str(self.root),"missing.safetensors","moss_image","describe","system",None,32,.2,32,.9,False,
                               "Enhance text",True,raise_errors=True)
            # Other AI Prompt callers retain the old return-empty-on-error behavior.
            self.assertEqual(g["_generate"](str(self.root),"missing.safetensors","moss_image","describe","system",None,32,.2,32,.9,False),"")
if __name__=="__main__":
    unittest.main()
