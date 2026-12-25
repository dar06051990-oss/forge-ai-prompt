"""Offline regression tests for MOSS guidance, with synthetic native sampler/modules."""
import copy
import json
import io
from contextlib import redirect_stdout
import importlib.util
import tempfile
import math
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"backend"))
import fap_moss_guidance as g
try:
    import torch
except ImportError:
    torch=None

class BaseTests(unittest.TestCase):
    def test_settings_and_layers(self):
        self.assertEqual(g.parse_layers("22, 24;26",42),[22,24,26])
        for bad in ("22,-1","42","abc",""):
            with self.assertRaises(ValueError):g.parse_layers(bad,42)
        self.assertEqual(g.settings(())["layers"],"22")
        self.assertEqual(g.settings((float("nan"),))["eta"],.5)
        self.assertEqual(g.settings((0,5,-.5,"22",3,.8,.2))["start"],.2)
    def test_patch_isolated_and_collision(self):
        orig={"transformer_options":{"patches_replace":{"dit":{("single_block",3):object()}}}}
        skip=g._patch_skip(orig,[22])
        self.assertNotIn(("single_block",22),orig["transformer_options"]["patches_replace"]["dit"])
        v=object()
        self.assertIs(skip["transformer_options"]["patches_replace"]["dit"][("single_block",22)]({"img":v},None)["img"],v)
        with self.assertRaises(ValueError):g._patch_skip(orig,[3])
    def test_legacy_slg_only(self):
        def native(*args):pass
        native.__module__="builtin.slg";native.__qualname__="SkipLayerGuidance.make_calc_cond_batch_function.<locals>.calc_batch_function"
        opts={"sampler_calc_cond_batch_function":native}
        self.assertNotIn("sampler_calc_cond_batch_function",g._base_options(opts,True))
        self.assertIs(opts["sampler_calc_cond_batch_function"],native)
        with self.assertRaises(ValueError):g._base_options({"sampler_calc_cond_batch_function":lambda:None},True)
    def test_subject_offsets(self):
        class Tokenizer:
            def __call__(self,s,**kw):
                return {"input_ids":list(range(len(s))),"offset_mapping":[(i,i+1) for i in range(len(s))]}
        engine=types.SimpleNamespace(llama_template="user:{}:assistant",tokenizer=types.SimpleNamespace(tokenizer=Tokenizer()))
        p=types.SimpleNamespace(prompt="red umbrella; blue bicycle",sd_model=types.SimpleNamespace(text_processing_engine_qwen=engine))
        length,content,groups=g._token_targets(p,"red umbrella; blue bicycle")
        self.assertEqual(length,len("user:red umbrella; blue bicycle:assistant"))
        self.assertEqual(min(content),5)
        self.assertEqual(groups[0],list(range(5,17)))
        self.assertEqual(len(groups[1]),12)
        with self.assertRaises(ValueError):g._token_targets(p,"missing")

    def test_json_subjects_and_long_prompt(self):
        class Tokenizer:
            def __call__(self,s,**kw):
                return {"input_ids":list(range(len(s))),"offset_mapping":[(i,i+1) for i in range(len(s))]}
        engine=types.SimpleNamespace(llama_template="user:{}:assistant",tokenizer=types.SimpleNamespace(tokenizer=Tokenizer()))
        obj={"summary":{"caption":"x"*1400},"items":[{"label":"object","caption":"red umbrella"},{"label":"character","caption":"woman wearing a coat"},{"label":"text","caption":"sign"}]}
        prompt="  "+json.dumps(obj)+"  "
        p=types.SimpleNamespace(prompt=prompt,sd_model=types.SimpleNamespace(text_processing_engine_qwen=engine))
        self.assertEqual(g._auto_subjects(prompt),["red umbrella","woman wearing a coat"])
        length,_,groups=g._token_targets(p,"")
        self.assertGreater(length,1024);self.assertEqual(len(groups),2)
        self.assertEqual(length,len("user:"+prompt.strip()+":assistant"))

class SlowQwenTokenizer:
    """Fixture with the GPT-2/Qwen byte alphabet and literal added tokens."""
    is_fast = False
    all_special_tokens = ["<|im_start|>", "<|im_end|>", "<think>"]
    def __init__(self):
        # Same reversible byte alphabet as GPT-2 and slow Qwen2.
        bs = list(range(33,127))+list(range(161,173))+list(range(174,256))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b); cs.append(256+n); n += 1
        self.byte_decoder = dict(zip(map(chr,cs),bs))
        self.byte_encoder = {v:k for k,v in self.byte_decoder.items()}
        self.tokens = []
        self.native_calls = 0
    def get_added_vocab(self):
        return {token:i for i,token in enumerate(self.all_special_tokens)}
    def __call__(self, text, **kw):
        if kw.get("return_offsets_mapping"):
            raise NotImplementedError("return_offset_mapping is not available when using Python tokenizers")
        self.native_calls += 1
        # Simulate merges across whitespace and deliberately split UTF-8 bytes.
        import re
        pattern = r"(<\|im_start\|>|<\|im_end\|>|<think>| red| umbrella)"
        pieces = re.split(pattern,text)
        self.tokens = []
        for piece in pieces:
            if piece in self.all_special_tokens:
                self.tokens.append(piece)
            elif piece in (" red"," umbrella"):
                self.tokens.append("".join(self.byte_encoder[b] for b in piece.encode()))
            else:
                self.tokens.extend(self.byte_encoder[b] for b in piece.encode())
        return {"input_ids":list(range(len(self.tokens)))}
    def convert_ids_to_tokens(self, ids):
        return [self.tokens[i] for i in ids]


class SlowTokenizerTests(unittest.TestCase):
    template = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    def make_prompt(self, text, tok=None):
        tok = tok or SlowQwenTokenizer()
        engine = types.SimpleNamespace(llama_template=self.template,
                                       tokenizer=types.SimpleNamespace(tokenizer=tok))
        return types.SimpleNamespace(prompt=text,
            sd_model=types.SimpleNamespace(text_processing_engine_qwen=engine)), tok

    def test_native_slow_qwen_offsets_and_unicode(self):
        p,tok = self.make_prompt("  a red umbrella, кот 🐈  ")
        length,content,groups = g._token_targets(p,"red umbrella; кот; 🐈")
        self.assertEqual(tok.native_calls,1)
        self.assertEqual(length,len(tok.tokens))
        self.assertEqual(len(groups[0]),2)
        self.assertEqual(len(groups[1]),6)
        self.assertEqual(len(groups[2]),4)
        self.assertTrue(all(i in content for group in groups for i in group))
        self.assertNotIn(0,content)
        self.assertNotIn(length-1,content)
        self.assertEqual("".join(tok.tokens[i] for i in groups[0]),"ĠredĠumbrella")

    def test_unsupported_offsets_exception_fallback(self):
        p,tok = self.make_prompt("a red umbrella")
        tok.is_fast = None
        length,_,groups = g._token_targets(p,"red umbrella")
        self.assertEqual(tok.native_calls,1)
        self.assertEqual(length,len(tok.tokens))
        self.assertEqual(len(groups[0]),2)

    def test_json_subjects_on_slow_qwen(self):
        text = json.dumps({"items":[{"label":"object","caption":"красный зонт"},
                                    {"label":"character","caption":"red umbrella"}]},ensure_ascii=False)
        p,tok = self.make_prompt(text)
        length,content,groups = g._token_targets(p,"")
        self.assertEqual(length,len(tok.tokens))
        self.assertEqual(len(groups),2)
        self.assertTrue(all(set(group)<=set(content) for group in groups))
        self.assertEqual(len(groups[0]),len("красный зонт".encode()))

    def test_auto_plain_natural_prompt(self):
        text = ("A young woman wearing a green coat holds a red umbrella beside a "
                "blue bicycle, cinematic lighting, best quality")
        p,tok = self.make_prompt(text)
        selected=[]
        length,content,groups=g._token_targets(p,"",selected)
        self.assertEqual(selected,["young woman","green coat","red umbrella","blue bicycle"])
        self.assertEqual(length,len(tok.tokens))
        self.assertEqual(len(groups),4)
        self.assertTrue(all(set(group)<=set(content) for group in groups))
        self.assertEqual(tok.native_calls,1)

    def test_auto_tags_and_markup(self):
        text=("masterpiece, best quality, 1girl, long black hair, blue eyes, red dress, "
              "holding a red umbrella, <lora:anime:1>, 8k")
        self.assertEqual(g._auto_subjects(text),["1girl","red umbrella","red dress"])

    def test_auto_unknown_nouns_and_russian(self):
        self.assertEqual(g._auto_subjects("a quokka beside a didgeridoo"),
                         ["quokka","didgeridoo"])
        text="Девушка с рыжими волосами держит красный зонт рядом с велосипедом, высокое качество"
        self.assertEqual(g._auto_subjects(text),["Девушка","красный зонт","велосипедом"])
        p,tok=self.make_prompt(text)
        selected=[]
        _,_,groups=g._token_targets(p,"",selected)
        self.assertEqual(selected,["Девушка","красный зонт","велосипедом"])
        self.assertEqual(len(groups),3)

    def test_styles_negation_and_unrecognized_json(self):
        self.assertEqual(g._auto_subjects("cinematic lighting, masterpiece, photorealistic, best quality, 8k"),[])
        self.assertEqual(g._auto_subjects("a cat without a hat, a dog"),["cat","dog"])
        self.assertEqual(g._auto_subjects("black and white, full body, 1boy"),["1boy"])
        self.assertEqual(g._auto_subjects('{"width": 1024, "height": 1024}'),[])
        self.assertEqual(g._auto_subjects('"a red umbrella"'),["red umbrella"])
        p,_=self.make_prompt("masterpiece, best quality")
        with self.assertRaisesRegex(ValueError,"No automatic subject"):
            g._token_targets(p,"")

    def test_auto_skips_unusable_repeated_subject_manual_stays_strict(self):
        p,tok=self.make_prompt(("cat, "*40)+"dog")
        chosen=[]
        _,_,groups=g._token_targets(p,"",chosen)
        self.assertEqual(chosen,["dog"])
        self.assertEqual(len(groups),1)
        with self.assertRaisesRegex(ValueError,"too many matching tokens"):
            g._token_targets(p,"cat")
        p,tok=self.make_prompt("a woman beside a bicycle")
        chosen=[]
        _,_,groups=g._token_targets(p,"bicycle",chosen)
        self.assertEqual(chosen,["bicycle"])
        self.assertEqual(len(groups),1)

    def test_unverified_decoding_is_refused(self):
        p,tok = self.make_prompt("a red umbrella")
        original = tok.convert_ids_to_tokens
        def wrong(ids):
            tokens = original(ids)
            tokens[1] = "Z"
            return tokens
        tok.convert_ids_to_tokens = wrong
        with self.assertRaisesRegex(ValueError,"alignment failed"):
            g._token_targets(p,"red umbrella")


@unittest.skipIf(torch is None,"CPU PyTorch not installed")
class TensorTests(unittest.TestCase):
    def test_apg_removes_parallel_and_preserves_orthogonal(self):
        c=torch.tensor([[[[2.,0.]]]])
        u=torch.tensor([[[[1.,-3.]]]])
        self.assertTrue(torch.allclose(g.apg_delta(c,u,0,0,0,{},1),torch.tensor([[[[0.,3.]]]])))
        self.assertTrue(torch.equal(g.apg_delta(c,u,1,0,0,{},1),c-u))
        self.assertLessEqual(float(torch.linalg.vector_norm(g.apg_delta(c,u,1,1,0,{},1))),1.00001)
    def test_reinjection_preserves_mean_std(self):
        torch.manual_seed(8); x=torch.randn(1,6,16); y=torch.randn_like(x); original=x.clone()
        z=g.reinject(x,y,.025)
        self.assertTrue(torch.equal(x,original))
        self.assertFalse(torch.equal(z,x))
        self.assertTrue(torch.allclose(z.mean(-1),x.mean(-1),atol=1e-6))
        self.assertTrue(torch.allclose(z.std(-1,unbiased=False),x.std(-1,unbiased=False),atol=1e-6))
    def test_attention_score(self):
        q=torch.zeros(1,6,2); k=torch.zeros_like(q); k[0,4]=torch.tensor([3.,0.]);k[0,5]=torch.tensor([-3.,0.])
        info=(2,[0,1],[[0]])
        baseline=g.attention_score(q,k,1,(2,2),info)
        q[0,:4,0]=2
        self.assertGreater(g.attention_score(q,k,1,(2,2),info),baseline)
        self.assertIsNone(g.attention_score(q,k,1,(2,3),info))
        # Joint attention must account for image tokens competing for attention.
        original=g.attention_score(q,k,1,(2,2),info)
        k[0,:4,0]=20
        self.assertLess(g.attention_score(q,k,1,(2,2),info),original)
    def setUp(self):
        class FakeMOSS(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.text_embedder=torch.nn.Identity();self.video_embedder=torch.nn.Identity()
                class Block(torch.nn.Module):
                    def __init__(self,i):super().__init__();self.i=i;self.mix=True
                    def forward(self,x):
                        # Mix text and image tokens, unlike Preview 2's pointwise
                        # fake that incorrectly returned the hidden text tokens.
                        return x+torch.sin(x*(.01*self.i+1))*.03+(x.mean(1,keepdim=True)*.035 if self.mix else 0)
                self.layers=torch.nn.ModuleList(Block(i) for i in range(42))
            def forward(self,x,timestep,**kwargs):
                text=self.text_embedder(kwargs["text"])
                output=torch.cat((x.flatten(2).transpose(1,2),text),1)
                for layer in self.layers:output=layer(output)
                return output[:,:x.shape[-2]*x.shape[-1]].transpose(1,2).reshape_as(x)
        class Patcher:
            def __init__(self,model):
                self.diffusion=model
                self.model=types.SimpleNamespace(predictor=types.SimpleNamespace(percent_to_sigma=lambda v:1-v))
                self.model_options={"transformer_options":{}}
            def clone(self):
                result=Patcher(self.diffusion)
                result.model_options=copy.deepcopy(self.model_options)
                return result
            def get_model_object(self,n):return self.diffusion
            def set_model_sampler_pre_cfg_function(self,fn):self.model_options.setdefault("sampler_pre_cfg_function",[]).append(fn)
            def set_model_sampler_post_cfg_function(self,fn):self.model_options.setdefault("sampler_post_cfg_function",[]).append(fn)
            def set_model_unet_function_wrapper(self,fn):self.model_options["model_function_wrapper"]=fn
        self.m=FakeMOSS()
        self.p=types.SimpleNamespace(sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=Patcher(self.m))),extra_generation_params={},seed=5)
        self.calls=[]; self.invoke_patches=True; self.dispatch_controller=True
        def calc(m,c,u,x,t,opts):
            fn=opts.get("sampler_calc_cond_batch_function")
            if fn and self.dispatch_controller:return fn(m,c,u,x,t,opts)
            patch=opts.get("transformer_options",{}).get("patches_replace",{}).get("dit",{})
            self.calls.append((bool(c),bool(u),list(patch)))
            actually_skipped=False
            if self.invoke_patches:
                for handler in patch.values():
                    self.assertIs(handler({"img":x},None)["img"],x)
                    actually_skipped=True
            # A change in the fake prediction only when a block replacement ran.
            return x+(1 if actually_skipped else 2),x-(1 if actually_skipped else 2)
        self.calc=calc
        backend=types.ModuleType("backend")
        args=types.SimpleNamespace(dynamic_args=types.SimpleNamespace(ref_latents=[],is_referencing=False))
        sampling=types.ModuleType("backend.sampling");sampling.sampling_function=types.SimpleNamespace(calc_cond_uncond_batch=calc)
        self.modules=patch.dict(sys.modules,{"backend":backend,"backend.args":args,"backend.sampling":sampling})
        self.modules.start();self.addCleanup(self.modules.stop)
    def opts(self):return self.p.sd_model.forge_objects.unet.model_options
    def test_simple_slg_and_cleanup(self):
        def native(*a):return None
        native.__module__="builtin.slg";native.__qualname__="SkipLayerGuidance.make_calc_cond_batch_function.<locals>.calc_batch_function"
        self.opts()["sampler_calc_cond_batch_function"]=native
        foreign=lambda *a:None;self.opts()["sampler_pre_cfg_function"]=[foreign]
        g.configure(self.p,"Simple SLG",(),0)
        pre=self.opts()["sampler_pre_cfg_function"][-1]
        x=torch.zeros(1,2,2,2);t=torch.tensor([.8]);cond=[{}];uncond=[{}]
        m,c,u,x,t,o=pre(self.m,cond,uncond,x,t,self.opts())
        c_out,u_out=g._calc(m,c,u,x,t,o)
        self.assertEqual(self.calls,[(True,False,[]),(False,True,[("single_block",22)]),(False,True,[])])
        self.assertEqual(getattr(self.p,g.DIAG_ATTR).counts["changed"],1)
        self.assertEqual(getattr(self.p,g.DIAG_ATTR).counts["skipped_blocks"],1)
        self.assertTrue(torch.equal(c_out,x+2));self.assertTrue(torch.equal(u_out,x-1))
        self.assertEqual(self.p.extra_generation_params["FAP MOSS Guidance"],"Simple SLG")
        outside=pre(self.m,cond,uncond,x,torch.tensor([.1]),self.opts())[-1]
        self.assertNotIn("sampler_calc_cond_batch_function",outside)
        g.detach(self.p);self.assertEqual(self.opts()["sampler_pre_cfg_function"],[foreign])
        self.assertIs(self.opts()["sampler_calc_cond_batch_function"],native)
    def test_standard_slg_and_apg_cfg1(self):
        def native_controller(*a):self.fail("native negative controller must not be used by extra positive pass")
        native_controller.__module__="builtin.slg";native_controller.__qualname__="SkipLayerGuidance.make_calc_cond_batch_function.<locals>.calc_batch_function"
        self.opts()["sampler_calc_cond_batch_function"]=native_controller
        g.configure(self.p,"Standard SLG",(),1)
        self.assertNotIn("sampler_pre_cfg_function", self.opts())
        self.assertIs(self.opts()["sampler_calc_cond_batch_function"],native_controller)
        x=torch.zeros(1,2,2,2);t=torch.tensor([.8]);c=[{}]
        post=self.opts()["sampler_post_cfg_function"][0]
        native=x+5
        out=post(dict(denoised=native,model_options=self.opts(),cond_denoised=x+2,model=self.m,cond=c,input=x,sigma=t,cond_scale=3))
        self.assertTrue(torch.equal(out,x+8));self.assertEqual(self.calls[-1][2],[("single_block",22)])
        self.assertEqual(getattr(self.p,g.DIAG_ATTR).counts["changed"],1)
        self.assertIs(self.opts()["sampler_calc_cond_batch_function"],native_controller)
        g.detach(self.p);g.configure(self.p,"APG",(),1)
        hook=self.opts()["sampler_post_cfg_function"][0]
        self.assertIs(hook(dict(denoised=native,cond_scale=1,sigma=t)),native)
    def test_reinject_scoped_hooks(self):
        g.configure(self.p,"Prompt Reinjection",(),1)
        wrap=self.opts()["model_function_wrapper"]
        x=torch.randn(2,8,2,2); text=torch.randn(2,3,8);t=torch.tensor([.8])
        payload=dict(input=x,timestep=t,c={"text":text},cond_or_uncond=[0,1])
        native=self.m(x,t,text=text);out=wrap(self.m,payload)
        self.assertTrue(torch.equal(out[1],native[1]))
        self.assertEqual(out.shape,x.shape)
        self.assertFalse(torch.equal(out[0],native[0]))
        self.assertEqual(getattr(self.p,g.DIAG_ATTR).counts["changed"],1)
        self.assertTrue(all(not l._forward_hooks for l in self.m.layers))
        self.assertFalse(self.m.text_embedder._forward_hooks)
        g.detach(self.p);self.assertNotIn("model_function_wrapper",self.opts())
    def test_attention_probe_isolated_override(self):
        opts={"transformer_options":{"other":True}}
        q=torch.zeros(1,6,2);k=torch.zeros_like(q)
        x=torch.ones(1,2,2,2);token_info=(2,[0,1],[[0]])
        seen=[]
        def original(*a,**kw):
            seen.append(kw["transformer_options"])
            return q
        def fake_calc(m,c,u,latent,t,options):
            tr=options["transformer_options"]
            tr.update(block_type="single",block_index=12)
            tr["optimized_attention_override"](original,q,k,k,1,transformer_options=tr)
            return x,x
        with patch.object(g,"_calc",side_effect=fake_calc):
            score,pred=g._probe(self.m,[{}],x,torch.tensor([.9]),opts,token_info,12)
        self.assertAlmostEqual(score,1/6,places=5)
        self.assertTrue(torch.equal(pred,x))
        self.assertEqual(opts,{"transformer_options":{"other":True}})
        self.assertNotIn("optimized_attention_override",seen[0])
        self.assertTrue(seen[0]["other"])
        with self.assertRaises(ValueError):
            g._probe(self.m,[{}],x,torch.tensor([.9]),{"transformer_options":{"optimized_attention_override":original}},token_info,12)
    def test_excite_installs_from_plain_prompt_without_manual_subjects(self):
        self.p.prompt="A woman holding a red umbrella, best quality"
        tok=SlowQwenTokenizer()
        self.p.sd_model.text_processing_engine_qwen=types.SimpleNamespace(
            llama_template=SlowTokenizerTests.template,
            tokenizer=types.SimpleNamespace(tokenizer=tok))
        buf=io.StringIO()
        with redirect_stdout(buf):
            g.configure(self.p,"Attend-and-Excite",(),1)
        self.assertIn("automatic subjects: ['woman', 'red umbrella']",buf.getvalue())
        self.assertIn("installed Attend-and-Excite",buf.getvalue())
        self.assertEqual(tok.native_calls,1)
        self.assertTrue(self.opts()["sampler_pre_cfg_function"])
        self.assertEqual(self.p.extra_generation_params["FAP MOSS Guidance"],"Attend-and-Excite")

    def test_excite_only_measured_gain_and_rng(self):
        token_info=(2,[0,1],[[0],[1]])
        values=list(g.DEFAULTS); values[8]="one; two"
        with patch.object(g,"_token_targets",return_value=token_info):
            g.configure(self.p,"Attend-and-Excite",values,1)
        hook=self.opts()["sampler_pre_cfg_function"][0]
        x=torch.ones(1,2,4,4);rng=torch.random.get_rng_state().clone()
        with patch.object(g,"_probe",side_effect=[(.5,x),(.4,x),(.45,x),(.48,x)]) as probe:
            out=hook(self.m,[{"batch_indices":[0]}],[{}],x,torch.tensor([.9]),self.opts())
            self.assertIs(out[3],x);self.assertEqual(probe.call_count,4)
        with patch.object(g,"_probe",side_effect=[(.5,x),(.55,x+.2),(.49,x-.2),(.6,x+.3)]) as probe:
            out=hook(self.m,[{"batch_indices":[0]}],[{}],x,torch.tensor([.8]),self.opts())
            self.assertFalse(torch.equal(out[3],x));self.assertEqual(probe.call_count,4)
            self.assertEqual(getattr(self.p,g.DIAG_ATTR).counts["changed"],1)
        self.assertTrue(torch.equal(x,torch.ones_like(x)))
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
        g.detach(self.p);self.assertNotIn("sampler_pre_cfg_function",self.opts())
    def test_reinjection_hidden_change_without_image_change(self):
        for layer in self.m.layers:layer.mix=False
        g.configure(self.p,"Prompt Reinjection",(),1)
        x=torch.randn(1,8,2,2);text=torch.randn(1,3,8);t=torch.tensor([.8])
        baseline=self.m(x,t,text=text)
        out=self.opts()["model_function_wrapper"](self.m,dict(input=x,timestep=t,c={"text":text},cond_or_uncond=[0]))
        self.assertTrue(torch.equal(out,baseline))
        report=getattr(self.p,g.DIAG_ATTR)
        self.assertEqual(report.counts["applied"],1)
        self.assertEqual(report.counts["changed"],0)
        self.assertEqual(report.counts["unchanged"],1)
        g.detach(self.p)
        self.assertIn("ZERO MEASURED CHANGE",self.p.extra_generation_params["FAP MOSS Guidance status"])

    def test_simple_detects_native_duplicate_and_preserves_equivalence(self):
        def native_controller(m,c,u,x,t,opts):
            clean=dict(opts);clean.pop("sampler_calc_cond_batch_function",None)
            pos,_=self.calc(m,c,None,x,t,clean)
            _,neg=self.calc(m,[],u,x,t,g._patch_skip(clean,[22]))
            return pos,neg
        native_controller.__module__="builtin.slg"
        native_controller.__qualname__="SkipLayerGuidance.make_calc_cond_batch_function.<locals>.calc_batch_function"
        self.opts()["sampler_calc_cond_batch_function"]=native_controller
        x=torch.zeros(1,2,2,2);t=torch.tensor([.8]);c=[{}];u=[{}]
        native_pos,native_neg=self.calc(self.m,c,u,x,t,self.opts())
        native_result=native_neg+3*(native_pos-native_neg)
        shared=types.ModuleType("modules.shared")
        shared.opts=types.SimpleNamespace(slg_enable=True,slg_single_layers="22",slg_start_percent=0,slg_end_percent=.5)
        with patch.dict(sys.modules,{"modules.shared":shared}):
            g.configure(self.p,"Simple SLG",(),1)
            _,_,_,_,_,o=self.opts()["sampler_pre_cfg_function"][0](self.m,c,u,x,t,self.opts())
            pos,neg=self.calc(self.m,c,u,x,t,o)
            self.assertTrue(torch.equal(neg+3*(pos-neg),native_result))
            report=getattr(self.p,g.DIAG_ATTR)
            self.assertTrue(any("duplicates enabled native Forge SLG" in reason for reason in report.reasons))
        g.detach(self.p)

    def test_slg_fallback_when_dispatcher_missing(self):
        self.dispatch_controller=False
        g.configure(self.p,"Simple SLG",(),1)
        pre=self.opts()["sampler_pre_cfg_function"][0];post=self.opts()["sampler_post_cfg_function"][0]
        x=torch.zeros(1,2,2,2);t=torch.tensor([.8]);c=[{}];u=[{}]
        _,_,_,_,_,opts=pre(self.m,c,u,x,t,self.opts())
        co,uo=g._calc(self.m,c,u,x,t,opts)
        native=uo+(co-uo)*3
        out=post(dict(denoised=native,cond_denoised=co,uncond_denoised=uo,model_options=opts,model=self.m,cond=c,uncond=u,input=x,sigma=t,cond_scale=3))
        self.assertTrue(torch.equal(out,x+8))
        self.assertEqual(getattr(self.p,g.DIAG_ATTR).counts["changed"],1)
        g.detach(self.p)

    def test_standard_reports_unexecuted_patch(self):
        self.invoke_patches=False
        g.configure(self.p,"Standard SLG",(),1)
        x=torch.zeros(1,2,2,2);t=torch.tensor([.8]);native=x+5
        out=self.opts()["sampler_post_cfg_function"][0](dict(denoised=native,cond_denoised=x+2,model_options=self.opts(),model=self.m,cond=[{}],input=x,sigma=t,cond_scale=3))
        self.assertIs(out,native)
        self.assertEqual(getattr(self.p,g.DIAG_ATTR).counts["applied"],0)
        g.detach(self.p)

    def test_apg_actual_delta_and_neutral(self):
        c=torch.ones(1,2,2,2);u=torch.zeros_like(c);native=c*3;t=torch.tensor([.8])
        args=dict(denoised=native,cond_denoised=c,uncond_denoised=u,cond_scale=3,sigma=t)
        g.configure(self.p,"APG",(),1)
        out=self.opts()["sampler_post_cfg_function"][0](args)
        self.assertFalse(torch.equal(out,native))
        self.assertEqual(getattr(self.p,g.DIAG_ATTR).counts["changed"],1)
        g.detach(self.p)
        v=list(g.DEFAULTS);v[0]=1
        g.configure(self.p,"APG",v,1)
        self.assertTrue(torch.equal(self.opts()["sampler_post_cfg_function"][0](args),native))
        self.assertEqual(getattr(self.p,g.DIAG_ATTR).counts["unchanged"],1)
        g.detach(self.p)

    def test_no_hook_summary(self):
        g.configure(self.p,"APG",(),1)
        buf=io.StringIO()
        with redirect_stdout(buf):g.detach(self.p)
        self.assertIn("no sampler/model hook invoked",buf.getvalue())
        self.assertIn("NO CORRECTION APPLIED",buf.getvalue())

    def _enhancer(self):
        path=Path(__file__).resolve().parents[1]/"backend"/"fap_generation_enhancer.py"
        spec=importlib.util.spec_from_file_location("test_enhancer_runtime",path)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_forge_restores_extension_search_path(self):
        enhancer=self._enhancer()
        backend_dir=Path(g.__file__).resolve().parent
        filtered=[s for s in sys.path if Path(s).resolve()!=backend_dir]
        with patch.object(sys,"path",filtered), patch.dict(sys.modules):
            sys.modules.pop("fap_moss_guidance",None)
            enhancer.configure(self.p,True,mode="APG")
            self.assertEqual(len(self.opts()["sampler_post_cfg_function"]),1)
            self.assertEqual(enhancer._moss_guidance.MODES,enhancer.MOSS_MODES)
            self.assertEqual(Path(enhancer._moss_guidance.__file__).parent,backend_dir)
            self.assertEqual(sys.path,filtered)
            enhancer.detach(self.p)
            self.assertNotIn("sampler_post_cfg_function",self.opts())

    def test_missing_optional_module_keeps_old_modes_and_cleanup(self):
        enhancer=self._enhancer()
        with tempfile.TemporaryDirectory() as tmp, patch.object(enhancer,"__file__",str(Path(tmp)/"fap_generation_enhancer.py")):
            enhancer.configure(self.p,True,mode="Soft")
            self.assertTrue(self.opts()["model_function_wrapper"]._fap_enhancement)
            enhancer.configure(self.p,True,mode="APG")
            self.assertNotIn("model_function_wrapper",self.opts())
            self.assertNotIn("sampler_post_cfg_function",self.opts())
            enhancer.configure(self.p,True,mode="Strong")
            self.assertTrue(self.opts()["model_function_wrapper"]._fap_enhancement)
            enhancer.detach(self.p)
            self.assertNotIn("model_function_wrapper",self.opts())

    def test_cfg_one_skips_apg_and_simple_not_standard(self):
        self.p.cfg_scale=1.0
        original=self.opts()
        for mode in ("APG","Simple SLG"):
            g.configure(self.p,mode,(),1)
            self.assertIs(self.opts(),original)
        g.configure(self.p,"Standard SLG",(),1)
        self.assertIn("sampler_post_cfg_function",self.opts())

    def test_unsupported_reference_is_unchanged(self):
        self.p.init_images=[1];o=self.opts()
        g.configure(self.p,"APG",(),1)
        self.assertIs(self.opts(),o)

if __name__=="__main__":unittest.main()
