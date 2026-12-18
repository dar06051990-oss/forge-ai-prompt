"""Validate Gradio callback wiring without requiring Forge's installed Gradio."""
import sys
import types
import tempfile
import json
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"backend"))

class Component:
    all=[]
    def __init__(self,*args,**kwargs):
        self.label=kwargs.get("label",args[0] if args else "")
        self.kwargs=kwargs
        self.events={}
        Component.all.append(self)
    def __enter__(self): return self
    def __exit__(self,*args): return False
    def change(self,fn,**kwargs): self.events["change"]=(fn,kwargs)
    def click(self,fn,**kwargs): self.events["click"]=(fn,kwargs)


class UIWiringTests(unittest.TestCase):
    def test_build_and_callbacks(self):
        fake=types.ModuleType("gradio")
        for name in ("Accordion","Row","Column","Image","Button","Textbox","Dropdown","Checkbox","Slider","HTML"):
            setattr(fake,name,Component)
        fake.Request=object
        fake.update=lambda **kw:kw
        tagger=types.ModuleType("fap_tagger")
        tagger.MODERN_MODELS={"pixai_v1":{"label":"PixAI v1"}}
        with patch.dict(sys.modules,{"gradio":fake,"fap_tagger":tagger}):
            import fap_json_builder as ui
            import fap_region_analysis as r
            Component.all=[]
            calls=[]
            def generate(*args,**kwargs):
                calls.append(args)
                return '{"caption":"Blue blade."}'
            with tempfile.TemporaryDirectory() as d:
                root=Path(d)/"encoders"; root.mkdir()
                (root/"vision.safetensors").write_bytes(b"stub")
                ui.build("t2i","txt2img_prompt",generate,types.SimpleNamespace(value=str(root)),["vision.safetensors"],"vision.safetensors",["moss_image"],"moss_image",
                         lambda a,b:(None,None,None),"()=>[]",Path(d)/"settings.json")
                def btn(name):
                    return next(x.events["click"] for x in Component.all if x.label==name)
                for name in ("Detect Objects","Tag Selected","Tag All","Tag Scene","Describe Selected","Describe All","Describe Scene","From Prompt"):
                    fn,opts=btn(name)
                    self.assertIn("fapJBRequest",opts["_js"])
                    self.assertEqual(len(opts["outputs"]),3)
                    self.assertFalse(opts["queue"])
                im=Image.new("RGB",(200,100),"blue")
                req=json.dumps({"ref":r.image_fingerprint(im),"selected":"x","revision":"r","caption":"","scene_tags":"",
                     "items":[{"id":"x","name":"sword","type":"object","bbox":[100,200,600,700],"caption":"sword","tags":""}]})
                fn,_=btn("Detect Objects")
                with patch.object(r,"detection_layout",return_value=([{"type":"object","name":"sword","caption":"sword","bbox":[0,0,500,500]}],"Detected")) as detector:
                    raw,completion,status=fn(req,im,r.filters.DEFAULT,.4,"sword",True,False,False,True,True,True,.38)
                self.assertEqual(json.loads(completion)["kind"],"detect")
                self.assertEqual(calls,[])
                self.assertEqual(detector.call_args.args[2],.4)
                fn,_=btn("Tag Selected")
                with patch.object(r.filters,"tag_batch",return_value=[["blue"]]):
                    raw,completion,status=fn(req,im,"wd_eva_v3",.4,True)
                self.assertEqual(json.loads(completion)["updates"][0]["tags"],"blue")
                self.assertEqual(calls,[])
                fn,_=btn("Describe Selected")
                raw,completion,status=fn(req,im,"vision.safetensors","moss_image",False,"")
                self.assertEqual(json.loads(completion)["updates"][0]["caption"],"Blue blade.")
                self.assertEqual(calls[0][5].size,(100,50))
                self.assertEqual(calls[0][0],str(root.resolve()))
                self.assertEqual(calls[0][1],"vision.safetensors")
                # Refresh preserves a valid selection and discovers new files.
                refresh,_=btn("Refresh")
                (root/"new.safetensors").write_bytes(b"stub")
                value,msg=refresh("vision.safetensors")
                self.assertEqual(value["value"],"vision.safetensors")
                self.assertIn("new.safetensors",value["choices"])
                self.assertIn("Found 2",msg)
                # The Gradio State folder no longer travels through snapshot JS.
                _,opts=btn("Describe Selected")
                self.assertEqual(len(opts["inputs"]),6)
                # Scene preview and request share image identity.
                image=next(x for x in Component.all if x.label=="Reference")
                make_preview=image.events["change"][0]
                self.assertEqual(json.loads(make_preview(im))["ref"],r.image_fingerprint(im))

if __name__=="__main__":
    unittest.main()
