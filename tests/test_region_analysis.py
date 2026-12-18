import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch, Mock
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"backend"))
import fap_region_analysis as r


class RegionAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.im=Image.new("RGB",(200,100),"black")
        self.im.paste("red",(0,0,100,100))
        self.im.paste("blue",(100,0,200,100))
        self.raw={"ref":r.image_fingerprint(self.im),"revision":"r1","selected":"right",
                  "caption":"original scene","scene_tags":"scene tags","items":[
                      {"id":"left","name":"left object","type":"object","bbox":[0,0,500,1000],"caption":"red object","tags":"red"},
                      {"id":"right","name":"right object","type":"object","bbox":[500,0,1000,1000],"caption":"blue object","tags":"blue"}]}
        self.req=r.read_request(json.dumps(self.raw),self.im)

    def test_reference_identity_and_coordinates(self):
        with self.assertRaisesRegex(ValueError,"Reference preview changed"):
            r.read_request(json.dumps(self.raw),Image.new("RGB",self.im.size,"white"))
        self.raw["items"][0]["bbox"]=[0,0,1100,1000]
        with self.assertRaisesRegex(ValueError,"Invalid region coordinates"):
            r.read_request(json.dumps(self.raw),self.im)

    def test_detect_only_dino(self):
        dino=Mock(return_value=[{"label":"sword","bbox":[10,20,900,930],"score":.8}])
        with patch.object(r.filters,"detect_dino",dino),patch.object(r.filters,"detect_specialists",side_effect=AssertionError("ADetailer started")),patch.object(r.filters,"tag_batch",side_effect=AssertionError("Tagger started")):
            boxes,status=r.detection_layout(self.im,r.filters.DEFAULT,.46,"sword, hair",False,False,[],.35)
        self.assertEqual(len(boxes),1)
        self.assertEqual(boxes[0]["bbox"],[10,20,900,930])
        self.assertEqual(boxes[0]["caption"],"sword")
        self.assertEqual(dino.call_args.args[2:5],(["sword","hair"],.46,False))

    def test_adetailer_only_selected_filters(self):
        with patch.object(r.filters,"detect_dino",side_effect=AssertionError("DINO started")),patch.object(r.filters,"detect_specialists",return_value=([{"label":"face","bbox":[0,0,400,400],"score":.9}],"face",[])) as ad:
            boxes,_=r.detection_layout(self.im,"Disabled",.4,"",True,True,["face"],.42)
        self.assertEqual(ad.call_args.args[1:],(["face"],.42))
        self.assertEqual(boxes[0]["name"],"face")

    def test_tag_selected_uses_only_exact_crop(self):
        def tags(images,key,th,release):
            self.assertEqual(len(images),1)
            self.assertEqual(images[0].size,(100,100))
            self.assertEqual(images[0].getpixel((0,0)),(0,0,255))
            return [["blue","glowing sword"]]
        with patch.object(r.filters,"tag_batch",side_effect=tags):
            result=r.run_tags(self.req,self.im,"wd_eva_v3",.5,"selected",True)
        self.assertEqual(result["kind"],"captions")
        self.assertEqual(result["updates"][0]["region"]["id"],"right")
        self.assertIn("glowing sword",result["updates"][0]["caption"])
        self.assertEqual(self.req["items"],r.read_request(json.dumps(self.raw),self.im)["items"])

    def test_tag_all_and_scene_separate(self):
        def tags(images,key,th,release):
            self.assertEqual([x.size for x in images],[(100,100),(100,100)])
            return [["red"],["blue"]]
        with patch.object(r.filters,"tag_batch",side_effect=tags) as tag:
            result=r.run_tags(self.req,self.im,"wd_eva_v3",.5,"all",False)
        self.assertEqual(tag.call_count,1)
        self.assertEqual([x["tags"] for x in result["updates"]],["red","blue"])
        self.assertTrue(all("caption" not in x for x in result["updates"]))
        with patch.object(r.filters,"tag_batch",return_value=[["red","blue"]]) as tag:
            result=r.run_tags(self.req,self.im,"wd_eva_v3",.5,"scene",True)
        self.assertEqual(tag.call_args.args[0][0].size,self.im.size)
        self.assertEqual(result["kind"],"scene")
        self.assertEqual(result["update"]["caption"],"red, blue")

    def test_qwen_uses_exact_crop_without_running_tagger(self):
        def worker(root,model,loader,prompt,system,image,*args):
            self.assertEqual(image.size,(100,100))
            self.assertEqual(image.getpixel((1,1)),(0,0,255))
            self.assertIn("right object",prompt)
            self.assertIn("Optional tags from this exact image/crop: blue",prompt)
            self.assertNotIn("scene tags",prompt)
            self.assertEqual(args[-2],"JSON layout")
            return '{"caption":"A bright blue object."}'
        with patch.object(r.filters,"tag_batch",side_effect=AssertionError("Tagger started")):
            result=r.run_qwen(self.req,self.im,worker,"root","model","moss_image","selected",True)
        self.assertEqual(result["updates"][0]["caption"],"A bright blue object.")
        self.assertNotIn("tags",result["updates"][0])

    def test_qwen_all_partial_failure_and_scene(self):
        worker=Mock(side_effect=['{"caption":"Red item"}',""])
        result=r.run_qwen(self.req,self.im,worker,"root","model","moss_image","all",False)
        self.assertEqual(len(result["updates"]),1)
        self.assertIn("1/2",result["status"])
        self.assertNotIn("Optional tags",worker.call_args_list[0].args[3])
        self.assertEqual(worker.call_args_list[0].args[5].getpixel((0,0)),(255,0,0))
        scene=Mock(return_value='{"caption":"Red left, blue right."}')
        result=r.run_qwen(self.req,self.im,scene,"root","model","moss_image","scene",True)
        self.assertEqual(scene.call_args.args[5].size,self.im.size)
        self.assertEqual(result["update"]["caption"],"Red left, blue right.")

    def test_caption_parser(self):
        self.assertEqual(r.parse_caption('```json\n{"caption":"blue blade"}\n```'),"blue blade")
        with self.assertRaises(ValueError): r.parse_caption('{"items":[]}')
        with self.assertRaises(ValueError): r.parse_caption("")

if __name__=="__main__":
    unittest.main()
