import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
import fap_resolution_transfer as transfer


class Component:
    def __init__(self, elem_id='', minimum=64, maximum=4096, step=8):
        self.elem_id, self.minimum, self.maximum, self.step = elem_id, minimum, maximum, step
        self.events = []

    def click(self, fn, **kw):
        self.events.append((fn, kw))


class NativeTransferTests(unittest.TestCase):
    def setUp(self):
        transfer._pending.clear()
        fake = types.SimpleNamespace(update=lambda: {'__type__': 'update'})
        self.gr = patch.dict(sys.modules, {'gradio': fake})
        self.gr.start()

    def tearDown(self):
        self.gr.stop()
        transfer._pending.clear()

    def setup_context(self, tab, late=False):
        prompt, width, height = (Component(tab + '_' + k) for k in ('prompt','width','height'))
        root = types.SimpleNamespace(blocks={0: prompt, 1: width} if late else {0: prompt, 1: width, 2: height})
        button, request, receipt = Component(), Component(), Component()
        key = 'fap_json_i2i' if tab == 'img2img' else 'fap_json_t2i'
        with patch.object(transfer, '_context', return_value=root):
            transfer.register(key, tab+'_prompt', button, request, receipt)
            if late:
                self.assertFalse(button.events)
                root.blocks[2] = height
                transfer.after_component(height)
        self.assertEqual(len(button.events), 1)
        fn, opts = button.events[0]
        self.assertEqual(opts['inputs'], [request, width, height])
        self.assertEqual(opts['outputs'], [prompt, width, height, receipt])
        self.assertIn('fapJBTransfer', opts['_js'])
        self.assertFalse(opts['queue'])
        return fn, width, height

    def test_native_updates(self):
        for tab in ('txt2img', 'img2img'):
            fn, w, h = self.setup_context(tab, late=tab=='img2img')
            request = {'id':'a','mode':'prompt','width':1920,'height':1080,'summary':{'canvas':'single','caption':'scene'},
                       'items':[{'type':'object','caption':'sword','bbox':[250,250,750,750]},
                                {'type':'text','caption':'label','text':'hello','bbox':[0,0,100,100]}]}
            prompt, width, height, receipt = fn(json.dumps(request), 512, 512)
            self.assertEqual((width,height),(1920,1080))
            self.assertEqual(json.loads(prompt)['items'][0]['bbox'],[-270,-480,270,480])
            self.assertEqual(json.loads(prompt)['items'][1]['text'],'hello')
            self.assertEqual(json.loads(receipt)['width'],width)
            self.assertTrue(json.loads(receipt)['ok'])
            # Respect native constraints and recompute coordinates for the exact applied size.
            request.update(width=1299, height=901)
            prompt, width, height, receipt = fn(json.dumps(request), 512, 512)
            self.assertEqual((width,height),(1296,904))
            self.assertEqual(json.loads(prompt)['items'][0]['bbox'],[-226,-324,226,324])
            self.assertTrue(json.loads(receipt)['adjusted'])
            # Standalone size send leaves existing prompt alone.
            request['mode']='send'
            prompt, width, height, receipt = fn(json.dumps(request), 512, 512)
            self.assertEqual(prompt, {'__type__':'update'})
            self.assertEqual((width,height),(1296,904))
            # Read doesn't write any native fields.
            request['mode']='get'
            p,w,h,receipt=fn(json.dumps(request), 1024, 768)
            self.assertEqual(p,w)
            self.assertEqual(w,h)
            self.assertEqual((json.loads(receipt)['width'],json.loads(receipt)['height']),(1024,768))
            # Malformed input cannot partially change native fields.
            request['mode']='prompt';request['width']='NaN'
            p,w,h,receipt=fn(json.dumps(request),512,512)
            self.assertEqual(p,w)
            self.assertEqual(w,h)
            self.assertFalse(json.loads(receipt)['ok'])

    def test_deferred_binding_is_context_local(self):
        prompt,width,height=(Component('txt2img_'+k) for k in ('prompt','width','height'))
        a=types.SimpleNamespace(blocks={0:prompt})
        b=types.SimpleNamespace(blocks={0:prompt,1:width,2:height})
        button=Component()
        with patch.object(transfer,'_context',return_value=a):
            transfer.register('fap_json_t2i','txt2img_prompt',button,Component(),Component())
        with patch.object(transfer,'_context',return_value=b):
            transfer.after_component(height)
        self.assertFalse(button.events)
        a.blocks.update({1:width,2:height})
        with patch.object(transfer,'_context',return_value=a):
            transfer.after_component(height)
            transfer.after_component(height)
        self.assertEqual(len(button.events),1)


if __name__ == '__main__':
    unittest.main()
