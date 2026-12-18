import importlib
import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"backend"))
import fap_object_filter as f


class PrecisionTests(unittest.TestCase):
    def test_tile_coordinates_portrait_and_landscape(self):
        for size in [(1920,1080),(1080,1920),(1024,1024)]:
            w,h=size
            for win in f.tiles(w,h):
                x,y,x2,y2=win
                candidate=f.normalize_detection([10,20,110,120],"tattoo",.75,win,size,True)
                self.assertEqual(candidate["bbox"],[
                    round((x+10)*1000/w),round((y+20)*1000/h),
                    round((x+110)*1000/w),round((y+120)*1000/h)])
                crop=f.crop_box(Image.new("RGB",size),candidate["bbox"],0)
                self.assertTrue(abs(crop.width-100)<=3 and abs(crop.height-100)<=3)
        self.assertIsNone(f.normalize_detection([0,5,50,80],"hair",.5,(300,0,800,400),(800,400),True))
        self.assertIsNotNone(f.normalize_detection([0,5,50,80],"hair",.5,(0,0,500,400),(800,400),True))
        self.assertIsNone(f.normalize_detection([20,20,20,80],"hair",.5,(0,0,500,400),(800,400)))
        self.assertIsNone(f.normalize_detection([float("nan"),20,60,80],"hair",.5,(0,0,500,400),(800,400)))

    def test_nms_and_nested_parts(self):
        boxes=[
            {"label":"person","bbox":[100,40,800,990],"score":.9},
            {"label":"anime character","bbox":[105,45,803,995],"score":.8},
            {"label":"face","bbox":[300,80,480,250],"score":.9},
            {"label":"face","bbox":[305,85,481,252],"score":.65,"specialist":True},
            {"label":"hair","bbox":[250,50,550,300],"score":.7},
            {"label":"face","bbox":[600,70,710,190],"score":.7},
            {"label":"weapon","bbox":[810,40,920,990],"score":.9},
            {"label":"sword","bbox":[811,41,919,991],"score":.7},
        ]
        out=f.suppress(boxes)
        self.assertEqual(len(out),5)
        self.assertEqual(sum(f.family(x["label"])=="person" for x in out),1)
        self.assertEqual(len([x for x in out if x["label"]=="face"]),2)
        self.assertTrue(any(x.get("specialist") for x in out))
        self.assertIn("hair",[x["label"] for x in out])
        self.assertIn("sword",[x["label"] for x in out])

    def test_phrase_validation(self):
        self.assertEqual(f.resolved_label("anime character",["person","anime character"]), "anime character")
        self.assertIsNone(f.resolved_label("hair sword",["hair","sword"]))
        self.assertIsNone(f.resolved_label("something invented",["hair","sword"]))
        self.assertEqual(f.resolved_label("sword",["blue sword"]), "blue sword")
        self.assertIn("sword",f.DETAIL)
        # Sword is already a built-in detail query; no need to repeat it.
        self.assertIn("camera",f.candidate_terms("looking at viewer, camera, black jacket"))
        self.assertIn("magic orb",f.candidate_terms([], "magic orb, guitar"))

    def test_layout_does_not_copy_global_attributes_to_crops(self):
        boxes=[{"label":"person","score":.9,"bbox":[0,0,480,1000]},
               {"label":"person","score":.8,"bbox":[510,0,1000,1000]},
               {"label":"hair","score":.7,"bbox":[0,0,480,300]},
               {"label":"sign","score":.7,"bbox":[500,0,900,300]}]
        out=json.loads(f.make_layout(boxes,["blue hair","red hair","tattoo"],
                                       [["1boy","red hair","tattoo"],["1girl","blue hair"],["red hair","red tips","tattoo"],["letters"]]))
        self.assertIn("red hair",out["items"][0]["caption"])
        self.assertNotIn("blue hair",out["items"][0]["caption"])
        self.assertNotIn("tattoo",out["items"][1]["caption"])
        self.assertIn("blue hair",out["items"][1]["caption"])
        self.assertNotIn("tattoo",out["items"][2]["caption"])
        self.assertEqual(out["items"][3]["type"],"object")
        for item,b in zip(out["items"],boxes): self.assertEqual(item["bbox"],b["bbox"])

    def test_multi_pass_pipeline_with_mocked_models(self):
        image=Image.new("RGB",(1000,600))
        image.paste("red",(0,0,480,600))
        image.paste("blue",(520,0,1000,600))
        boxes=[{"label":"person","bbox":[0,0,440,1000],"score":.9},
               {"label":"person","bbox":[560,0,1000,1000],"score":.8}]
        calls=[]
        def tagger(images,key,th,release):
            calls.append(len(images))
            if len(images)==1: return [["red hair","blue hair","tattoo"]]
            return [["red hair"] if im.getpixel((im.width//2,im.height//2))[0]>0 else ["blue hair"] for im in images]
        with patch.object(f,"tag_batch",side_effect=tagger),patch.object(f,"detect",return_value=(boxes,["face_yolov8n.pt"],[])):
            raw,status=f.analyze(image,f.DEFAULT,True,"wd_eva_v3",.35,"")
        self.assertEqual(calls,[1,2])
        result=json.loads(raw)
        self.assertIn("red hair",result["items"][0]["caption"])
        self.assertIn("blue hair",result["items"][1]["caption"])
        self.assertIn("face_yolov8n.pt",status)
        with patch.object(f,"tag_batch",side_effect=AssertionError("tagger disabled")),patch.object(f,"detect",return_value=(boxes,[],[])):
            raw,status=f.analyze(image,f.DEFAULT,False,"wd_eva_v3",.35,"")
        self.assertEqual(len(json.loads(raw)["items"]),2)
        with patch.object(f,"detect",return_value=([],[],[])):
            with self.assertRaisesRegex(RuntimeError,"no supported objects"):
                f.analyze(image,f.DEFAULT,False,"wd_eva_v3",.35,"")

    def test_nested_character_and_weapon_fragments_from_report(self):
        def norm_yxyx(b):
            y1,x1,y2,x2=b
            return [round((x1+960)*1000/1920),round((y1+540)*1000/1080),
                    round((x2+960)*1000/1920),round((y2+540)*1000/1080)]
        boxes=[
            {"label":"person","bbox":norm_yxyx([-503,-451,532,954]),"score":.72,"specialist":True},
            {"label":"anime character","bbox":norm_yxyx([-504,-232,100,810]),"score":.70},
            {"label":"face","bbox":norm_yxyx([-368,-184,-56,127]),"score":.83,"specialist":True},
            {"label":"sword","bbox":norm_yxyx([-251,-810,127,-19]),"score":.78},
            {"label":"sword","bbox":norm_yxyx([-255,-812,338,240]),"score":.65},
            {"label":"sword","bbox":norm_yxyx([-5,-228,536,737]),"score":.48},
        ]
        merged=f.suppress(boxes)
        self.assertEqual(sum(f.family(x["label"])=="person" for x in merged),1)
        self.assertEqual(sum(f.family(x["label"])=="sword" for x in merged),2)
        with patch.object(f,"blade_color",side_effect=lambda image,b:"blue" if b[0]<200 else None):
            filtered,tags,removed=f.verify_regions(Image.new("RGB",(1920,1080)),merged,
                ["1girl","solo","holding sword","blue fire"],[["glowing sword"] if x["label"]=="sword" else [] for x in merged],True)
        self.assertEqual(sum(x["label"]=="sword" for x in filtered),1)
        self.assertIn("sword fragment",removed)
        # Truly distinct overlapping people have separate face anchors.
        distinct=[
            {"label":"person","bbox":[100,40,640,950],"score":.8},
            {"label":"person","bbox":[350,40,900,950],"score":.8},
            {"label":"face","bbox":[180,90,300,220],"score":.9},
            {"label":"face","bbox":[700,90,840,220],"score":.9},
        ]
        self.assertEqual(sum(x["label"]=="person" for x in f.suppress(distinct)),2)

    def test_reject_unsupported_accessories_and_keep_garment(self):
        names=["person","face","eye","shoe","bag","bracelet","ring","necklace","dress","kimono","scabbard"]
        boxes=[{"label":n,"bbox":[100,100,800,900],"score":.36} for n in names]
        boxes[1]["bbox"]=[200,200,400,400]
        boxes[2]["bbox"]=[250,250,280,280]
        tags=[["1girl"],["yellow eyes"],["yellow eyes"]]+[[]]*6+[["kimono","blue kimono"],["sheath"]]
        global_tags=["1girl","solo","blue kimono","black kimono","floral print","holding sheath"]
        filtered,tags,removed=f.verify_regions(Image.new("RGB",(1000,1000)),boxes,global_tags,tags,True)
        self.assertEqual({x["label"] for x in filtered},{"person","face","kimono","scabbard"})
        self.assertIn("shoe",removed)
        self.assertIn("eye",removed)
        self.assertIn("kimono",f.query_terms(global_tags,""))
        self.assertIn("scabbard",f.query_terms(global_tags,""))
        out=json.loads(f.make_layout(filtered,global_tags,tags))
        char=next(x for x in out["items"] if x["type"]=="character")
        self.assertIn("blue and black kimono",char["caption"])
        self.assertIn("blue and black kimono",out["caption"])

    def test_bright_blue_sword_on_red_background(self):
        from PIL import ImageDraw
        image=Image.new("RGB",(800,500),(20,10,10))
        draw=ImageDraw.Draw(image)
        draw.ellipse((300,0,800,400),fill=(255,20,20))
        draw.line((25,100,775,420),fill=(20,125,255),width=17)
        draw.line((25,100,775,420),fill=(190,235,255),width=4)
        obj={"label":"sword","bbox":[0,0,1000,1000],"score":.8}
        self.assertEqual(f.blade_color(image,obj["bbox"]),"blue")
        self.assertIsNone(f.blade_color(Image.new("RGB",(800,500),"red"),obj["bbox"]))
        boxes,tags,_=f.verify_regions(image,[obj],["holding sword","blue fire"],[["glowing sword"]],True)
        layout=json.loads(f.make_layout(boxes,["holding sword","blue fire"],tags))
        self.assertIn("blue glowing blade",layout["items"][0]["caption"])
        self.assertIn("blue glowing blade",layout["caption"])

    def test_postprocess_api_versions(self):
        class Tensor:
            def __init__(self,x): self.x=x
            def detach(self): return self
            def cpu(self): return self
            def tolist(self): return self.x
        def result():
            return [{"boxes":Tensor([[1,2,3,4]]),"scores":Tensor([.8]),"text_labels":["person"],"labels":[0]}]
        class Older:
            def post_process_grounded_object_detection(self,outputs,input_ids,box_threshold,text_threshold,target_sizes):
                assert box_threshold==.32 and target_sizes==[(600,1000)]
                return result()
        class Newer:
            def post_process_grounded_object_detection(self,outputs,input_ids=None,threshold=.25,text_threshold=.25,target_sizes=None):
                assert threshold==.32 and target_sizes==[(600,1000)]
                return result()
        for p in (Older(),Newer()):
            self.assertEqual(list(f.postprocess(p,None,{"input_ids":None},(1000,600),.32)),[([1,2,3,4],"person",.8)])


if __name__=="__main__":
    unittest.main()
