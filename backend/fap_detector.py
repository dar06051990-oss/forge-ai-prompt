"""Florence detection; model coordinates are authoritative, not Qwen's."""
import gc
import math
import traceback
from pathlib import Path

MODELS = {'Florence-2 Base':'microsoft/Florence-2-base-ft', 'Florence-2 Large':'microsoft/Florence-2-large-ft'}

def startup_install(runtime):
    from tagger_install import present, installed_dist
    deps = {'einops':'einops','timm':'timm','regex':'regex','PIL':'Pillow','transformers':'transformers','huggingface_hub':'huggingface-hub','safetensors':'safetensors','sentencepiece':'sentencepiece','torchvision':'torchvision','torch':'torch','numpy':'numpy','tokenizers':'tokenizers','packaging':'packaging','scipy':'scipy'}
    missing = [(m,p) for m,p in deps.items() if not present(m) and not installed_dist(p)]
    # Never install/replace Torch, torchvision or Transformers in the existing Forge stack.
    protected = [m for m,p in missing if m in ('torch','torchvision','transformers')]
    missing = [(m,p) for m,p in missing if m not in protected]
    log=[]
    if missing: runtime._install_packages(missing,log)
    if protected: log.append('Detector requires existing compatible Forge packages: '+', '.join(protected))
    return '\n'.join(log)

def detect(image, choice, release=None):
    import torch
    from transformers import AutoProcessor, AutoModelForCausalLM
    from modules import paths
    from modules.call_queue import queue_lock
    repo=MODELS[choice]
    cache=Path(paths.models_path)/'ai_prompt'/'detectors'
    cache.mkdir(parents=True,exist_ok=True)
    image=image.convert('RGB')
    w,h=image.size
    model=processor=inputs=generated=None
    with queue_lock:
        device='cuda' if torch.cuda.is_available() and callable(release) else 'cpu'
        try:
            if device=='cuda': release()
            dtype=torch.float16 if device=='cuda' else torch.float32
            print(f'[JSON Builder] Loading {repo} on {device}; cache: {cache}',flush=True)
            # Official Microsoft Florence checkpoints use custom modeling code on older Transformers.
            processor=AutoProcessor.from_pretrained(repo,cache_dir=str(cache),trust_remote_code=True)
            model=AutoModelForCausalLM.from_pretrained(repo,cache_dir=str(cache),trust_remote_code=True,torch_dtype=dtype,attn_implementation='eager').to(device).eval()
            task='<DENSE_REGION_CAPTION>'
            inputs=processor(text=task,images=image,return_tensors='pt')
            inputs={k:v.to(device=device,dtype=dtype) if v.is_floating_point() else v.to(device) for k,v in inputs.items()}
            print(f'[JSON Builder] Florence inputs: {[(k, tuple(v.shape), str(v.dtype)) for k,v in inputs.items()]}',flush=True)
            if inputs.get('pixel_values') is None or inputs.get('input_ids') is None:
                raise RuntimeError('Florence processor did not return pixel_values and input_ids')
            with torch.inference_mode():
                try:
                    generated=model.generate(**inputs,max_new_tokens=1024,num_beams=3,do_sample=False,use_cache=False)
                except AttributeError as exc:
                    if "NoneType" not in str(exc) or "shape" not in str(exc): raise
                    traceback.print_exc()
                    print('[JSON Builder] Retrying Florence with explicit decoder input and no cache',flush=True)
                    start=getattr(model.config,'decoder_start_token_id',None)
                    if start is None: start=getattr(getattr(model.config,'text_config',None),'decoder_start_token_id',None)
                    if start is None: start=processor.tokenizer.bos_token_id
                    if start is None: raise RuntimeError('Florence decoder start token unavailable') from exc
                    generated=model.generate(**inputs,decoder_input_ids=torch.full((inputs['input_ids'].shape[0],1),start,dtype=torch.long,device=device),max_new_tokens=1024,num_beams=1,do_sample=False,use_cache=False)
            raw=processor.batch_decode(generated,skip_special_tokens=False)[0]
            data=processor.post_process_generation(raw,task=task,image_size=(w,h))[task]
            result=[]
            for box,label in zip(data['bboxes'],data['labels']):
                if len(box)!=4 or not all(math.isfinite(float(v)) for v in box): continue
                b=[max(0,min(1000,round(float(v)*1000/d))) for v,d in zip(box,(w,h,w,h))]
                if b[2]<=b[0] or b[3]<=b[1]: continue
                result.append({'id':len(result)+1,'label':str(label).strip(),'bbox':b})
            print(f'[JSON Builder] Florence dense region captions: {len(result)} regions',flush=True)
            if not result: raise ValueError('Florence returned no valid objects; try another detector or Disabled.')
            print(f'[JSON Builder] Florence regions: {result}',flush=True)
            return result[:50]
        except Exception:
            traceback.print_exc()
            raise
        finally:
            del model,processor,inputs,generated
            gc.collect()
            if device=='cuda': torch.cuda.empty_cache()
            print('[JSON Builder] Detector released',flush=True)

def merge(raw, boxes):
    import json,re
    raw=re.sub(r'^```(?:json)?\s*|\s*```$', '', raw.strip())
    obj=json.loads(raw)
    if not isinstance(obj,dict): raise ValueError('Expected JSON object')
    by_id={}
    for item in obj.get('items',[]):
        if isinstance(item,dict):
            try: by_id[int(item.get('id'))]=item
            except (ValueError,TypeError): pass
    items=[]
    for box in boxes:
        item=by_id.get(box['id'],{})
        kind=item.get('type','object')
        if kind not in ('object','character','text'): kind='object'
        text=str(item.get('text') or '').strip()
        if kind=='text' and not text: kind='object'
        entry={'type':kind,'caption':str(box['label']) if not item.get('caption') else str(item['caption']),'bbox':box['bbox']}
        if kind=='text': entry['text']=text
        items.append(entry)
    return json.dumps({'caption':str(obj.get('caption','')),'items':items},ensure_ascii=False)
