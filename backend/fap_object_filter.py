"""Local multi-pass object grounding for JSON Builder. No generative VLM needed."""
from __future__ import annotations

import gc
import inspect
import importlib.util
import json
import math
import re
import tempfile
from pathlib import Path

PRECISE_MODELS = {
    "Precision Base (DINO)": "IDEA-Research/grounding-dino-base",
    "Precision Tiny (DINO)": "IDEA-Research/grounding-dino-tiny",
}
DEFAULT = next(iter(PRECISE_MODELS))

# Broad search and independently prompted small structures. Prompting in
# separate batches avoids making all the attributes compete with whole people.
SCENE = ("person", "anime character", "animal", "vehicle", "building", "tree", "plant", "flower",
         "furniture", "chair", "table", "window", "door", "mountain", "cloud",
         "fire", "water", "rock", "book", "sign", "bag", "weapon")
DETAIL = ("face", "hair", "hand", "eye", "tattoo", "earring", "necklace",
          "glasses", "headwear", "shoe", "collar", "bracelet", "ring",
          "belt", "shirt", "jacket", "dress", "pants", "gloves", "sword")
# Tags are evidence for what we should LOOK FOR, not evidence that a box exists.
OBJECT_WORDS = set(SCENE + DETAIL + tuple("""
    cat dog horse bird butterfly dragon fox wolf rabbit fish lion tiger bear
    hat cap helmet crown tiara bow ribbon mask scarf choker pendant jewelry
    earrings necklace earphones headphones watch wristwatch tattoo piercing
    flower rose leaf branch grass bush mushroom fruit apple food cup bottle
    glass plate bowl fork spoon knife sword katana dagger shield spear axe
    gun pistol rifle staff wand bow arrow scabbard sheath armor cape cloak wings tail
    shirt coat jacket sweater hoodie dress skirt pants shorts trousers boots kimono yukata robe sash obi hakama
    shoes sandals sock stockings tights gloves handbag backpack umbrella
    belt buckle button zipper glasses goggles sunglasses phone cellphone
    smartphone laptop computer monitor camera microphone guitar violin piano
    car taxi bus truck bike bicycle motorcycle train boat ship airplane
    fence wall roof bridge tower house castle streetlight lamp lantern candle
    bed sofa couch chair bench desk table mirror curtain pillow blanket clock
    ball toy doll teddy bear plushie helmet crown horn horns ears eye eyes
    hand hands finger fingers arm arms leg legs foot feet mouth lips nose
    face hair braid ponytail bangs beard mustache text letters logo
    smoke flame flames lightning snow rain moon sun star stars planet
""".split()))
ALIASES = {
    "man":"person", "woman":"person", "girl":"person", "boy":"person",
    "human":"person", "people":"person", "character":"person", "anime character":"person",
    "eyes":"eye", "hands":"hand", "earrings":"earring", "glove":"gloves",
    "shoes":"shoe", "boot":"boots", "flames":"fire", "flame":"fire",
    "sunglasses":"glasses", "goggles":"glasses", "choker":"necklace",
    "tiara":"headwear", "crown":"headwear", "hat":"headwear",
    "cap":"headwear", "helmet":"headwear", "katana":"sword", "sheath":"scabbard", "sword sheath":"scabbard",
    "obi":"sash", "obijime":"sash", "obiage":"sash", "yukata":"kimono",
    "bangs":"hair", "pony tail":"hair", "ponytail":"hair", "braid":"hair",
    "hair tips":"hair", "ears":"ear", "wings":"wing",
    "letters":"text", "lettering":"text", "logo":"text",
}
PART_FAMILIES = {"face", "hair", "hand", "eye", "ear", "tattoo", "mouth",
                 "nose", "arm", "leg", "foot", "finger", "necklace",
                 "earring", "glasses", "headwear", "bracelet", "ring"}
# Not literal transcription. Never label a detected sign as a text item
# without a transcription; detector has no OCR capability.
BLOCKED_TAGS = {"solo", "duo", "trio", "multiple girls", "multiple boys",
                "looking at viewer", "simple background", "white background",
                "black background", "artist name", "watermark", "signature",
                "rating safe", "rating questionable", "rating explicit"}
ATTR_WORDS = {
    "hair": ("hair","bangs","braid","ponytail","streaks","highlights","tips"),
    "face": ("eye","eyes","eyebrow","eyelashes","lip","lips","makeup","freckles",
             "nose","mouth","face","beard","mustache","blush","expression","teeth"),
    "eye": ("eye","eyes","pupil","pupils","eyelashes","eyebrow","eyebrows"),
    "hand": ("hand","hands","finger","fingers","nail","nails","glove","gloves"),
    "tattoo": ("tattoo","tattoos"),
    "necklace": ("necklace","choker","pendant"),
    "headwear": ("hat","helmet","cap","tiara","crown"),
    "kimono": ("kimono","yukata","robe","japanese","floral","sleeve","sleeves","print","pattern","collar","obi","sash"),
    "sash": ("sash","obi","obijime","obiage","belt"),
    "sword": ("sword","katana","blade","weapon"),
    "scabbard": ("sheath","scabbard"),
    "fire": ("fire","flame","flames"),
    "person": tuple(("hair eyes eye bangs braid ponytail tattoo freckles skin "
                     "face lips makeup beard jacket shirt coat skirt dress pants kimono yukata robe floral sleeves obi sash "
                     "gloves boots shoes earring earrings necklace choker collar "
                     "armor cape cloak belt glasses headwear hat crown horns "
                     "expression smile muscular tall petite body scar").split()),
}


def norm(value):
    return re.sub(r"\s+", " ", str(value).strip().lower().replace("_", " ")).strip(" .,-")


def tags_list(values):
    if isinstance(values, dict):
        values = sorted(values, key=lambda x: values[x], reverse=True)
    elif isinstance(values, str):
        values = values.split(",")
    return list(dict.fromkeys(norm(x) for x in (values or []) if norm(x)))


def family(label):
    label = norm(label)
    # Match the most specific known suffix before falling back to noun.
    if label in ALIASES:
        return ALIASES[label]
    head = label.rsplit(" ", 1)[-1]
    return ALIASES.get(head, head) if head in OBJECT_WORDS or head in ALIASES else label


def candidate_terms(tags, hint=""):
    defaults = set(SCENE + DETAIL)
    extra = []
    for t in tags_list(tags):
        if t in BLOCKED_TAGS or len(t.split()) > 4 or re.search(r"[^a-z0-9 -]", t):
            continue
        if re.fullmatch(r"\d+(?:girls?|boys?)", t):
            continue
        noun = t.rsplit(" ", 1)[-1]
        if noun in OBJECT_WORDS or noun in ALIASES:
            # Search the actual noun; retain useful multiword names (e.g.
            # "blue sword" -> sword, "hair tips" -> hair).
            f = family(t)
            if f not in defaults and f not in extra:
                extra.append(f)
    # Optional composition idea can supply precise English, comma-delimited
    # search terms. Full prose is not sent as an object query.
    explicit = []
    for part in re.split(r"[,;\n]", str(hint or "")):
        phrase = norm(part)
        if re.fullmatch(r"[a-z][a-z0-9 -]{1,48}", phrase) and len(phrase.split()) <= 4:
            if phrase not in defaults and phrase not in explicit:
                explicit.append(phrase)
    return list(dict.fromkeys(explicit[:12] + extra[:24]))[:30]


def resolved_label(label, candidates):
    label=norm(label)
    choices=[norm(x) for x in candidates]
    if label in choices:
        return label
    words=set(label.split())
    matches=[x for x in choices if set(x.split())<=words]
    if not matches:
        # Processor occasionally emits only the noun portion of a phrase.
        matches=[x for x in choices if words and words<=set(x.split())]
    families={family(x) for x in matches}
    if len(families)==1:
        return max(matches,key=len)
    # Ambiguous cross-phrase decoding is not a reliable object label.
    return None


def tag_support(label, tags):
    f=family(label)
    synonyms={f}
    synonyms.update(k for k in ALIASES if family(k)==f)
    if f=="person":
        return any(re.fullmatch(r"\d+(?:girls?|boys?)",t) or
                   t in ("person","male","female","solo") for t in tags_list(tags))
    # A print on fabric is not a separate flower/animal/object.
    for tag in tags_list(tags):
        if any(x in tag for x in (" print"," pattern"," motif"," costume"," shaped")):
            continue
        if any(re.search(r"(?<![a-z0-9])"+re.escape(word)+r"(?![a-z0-9])",tag)
               for word in synonyms):
            return True
    return False


RISKY={"shoe","boots","bag","handbag","backpack","dress","bracelet","ring","necklace",
       "earring","glasses","headwear","collar","belt","furniture","chair","table",
       "window","door","book","sign","flower","plant","tree","vehicle","building","scabbard"}


def query_terms(global_tags, hint):
    terms=candidate_terms(global_tags,hint)
    # Specialized clothing/weapon nouns should be queried even if the generic
    # tagger name has an alias in the default list.
    return list(dict.fromkeys(terms+[f for f in ("kimono","sash","scabbard","tattoo")
        if tag_support(f,global_tags)]))


def tiles(w, h):
    """Overlapping 2x2 windows. Small/very narrow images need fewer windows."""
    def axis(n):
        if n < 320:
            return [(0, n)]
        span = math.ceil(n * .62)
        return [(0, span), (n-span, n)]
    return [(x1,y1,x2,y2) for x1,x2 in axis(w) for y1,y2 in axis(h)
            if (x1,y1,x2,y2) != (0,0,w,h)]


def box_area(b):
    return max(0,b[2]-b[0])*max(0,b[3]-b[1])


def overlap(a,b):
    inter = box_area((max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])))
    aa,bb=box_area(a),box_area(b)
    return inter/max(1e-9,aa+bb-inter), inter/max(1e-9,min(aa,bb)), min(aa,bb)/max(1e-9,max(aa,bb))


def _center(b):
    return ((b[0]+b[2])/2,(b[1]+b[3])/2)


def _contains(b,point):
    return b[0]<=point[0]<=b[2] and b[1]<=point[1]<=b[3]


def _views(obj):
    return set(obj.get("views",[])) or {obj.get("source","full")}


def _face_anchors(boxes):
    faces=[]
    for obj in sorted((x for x in boxes if family(x["label"])=="face"),
                      key=lambda x:(-int(x.get("specialist",False)),-x["score"])):
        if not any(overlap(obj["bbox"],b)[0]>=.45 for b in faces):
            faces.append(obj["bbox"])
    return [_center(b) for b in faces]


def suppress(boxes, limit=50):
    """Fuse same-instance evidence, including nested full/partial detections."""
    result=[]
    anchors=_face_anchors(boxes)
    for original in sorted(boxes,key=lambda x:(-int(x.get("specialist",False)),-x["score"],-box_area(x["bbox"]))):
        obj=dict(original,bbox=list(original["bbox"]),views=sorted(_views(original)))
        dup=False
        for kept in result:
            f1,f2=family(obj["label"]),family(kept["label"])
            iou,containment,scale=overlap(obj["bbox"],kept["bbox"])
            if f1!=f2:
                groups=({"weapon","sword","knife","dagger","gun","pistol","rifle","staff","bow","axe","spear"},
                        {"animal","cat","dog","horse","bird","dragon","wolf","fox","rabbit"},
                        {"vehicle","car","taxi","bus","truck","bike","bicycle","motorcycle","train","boat","ship","airplane"},
                        {"building","house","castle","tower"},{"plant","tree","flower","rose","bush"},
                        {"dress","kimono","robe","shirt","jacket","coat"},
                        {"belt","sash"})
                generic={"weapon","animal","vehicle","building","plant","dress","robe","shirt","jacket","coat","belt"}
                if iou>=.65 and ((f1 in generic) != (f2 in generic)) and any(f1 in g and f2 in g for g in groups):
                    if f2 in generic and f1 not in generic:
                        kept["label"]=obj["label"]
                    kept["views"]=sorted(_views(kept)|_views(obj))
                    kept["score"]=max(kept["score"],obj["score"])
                    dup=True
                    break
                continue
            same=iou>=.50 or (containment>=.88 and scale>=.50)
            if f1=="person":
                a={i for i,v in enumerate(anchors) if _contains(obj["bbox"],v)}
                b={i for i,v in enumerate(anchors) if _contains(kept["bbox"],v)}
                # Distinct known faces protect overlapping people against fusion.
                if a and b and not a&b:
                    same=False
                elif a&b and len(a|b)==1 and (iou>=.22 or containment>=.72):
                    same=True
                elif containment>=.90 and (not a or not b or len(a|b)==1):
                    same=True
            elif f1 in {"sword","scabbard","staff","hair","kimono","sash"}:
                same=same or (containment>=.83 and scale>=.15)
            if not same:
                continue
            # Keep full silhouette/weapon extent instead of the smaller crop
            # fragment. Specialist face/hand geometry is otherwise retained.
            if f1 in {"person","sword","scabbard","staff","hair","kimono","sash"} and containment>=.78:
                if box_area(obj["bbox"])>box_area(kept["bbox"]):
                    kept["bbox"]=obj["bbox"]
            kept["views"]=sorted(_views(kept)|_views(obj))
            kept["score"]=max(kept["score"],obj["score"])
            kept["specialist"]=bool(kept.get("specialist") or obj.get("specialist"))
            if f1=="person":
                kept["label"]="person"
            dup=True
            break
        if not dup:
            if family(obj["label"])=="person": obj["label"]="person"
            result.append(obj)
    primary=[x for x in result if family(x["label"]) not in PART_FAMILIES]
    parts=[x for x in result if family(x["label"]) in PART_FAMILIES]
    chosen=primary[:max(1,limit//2)]+parts[:max(0,limit-len(primary[:max(1,limit//2)]))]
    if len(chosen)<limit:
        chosen+=primary[max(1,limit//2):max(1,limit//2)+limit-len(chosen)]
    return sorted(chosen,key=lambda obj:(family(obj["label"])!="person",-obj["score"]))[:limit]


def normalize_detection(box, label, score, window, size, local=False):
    """Map processor's crop pixel xyxy to original reference's normalized xyxy."""
    x,y,x2,y2 = window
    w,h = size
    cw,ch=x2-x,y2-y
    try:
        v=[float(k) for k in box]
        score=float(score)
    except (ValueError,TypeError):
        return None
    if len(v)!=4 or not all(math.isfinite(k) for k in v+[score]):
        return None
    a,b,c,d=v
    a,b=max(0,a),max(0,b)
    c,d=min(cw,c),min(ch,d)
    if c-a < 3 or d-b < 3:
        return None
    # Discard clipped predictions at interior tile seams; keep boxes on the
    # actual image border. The overlapping window or global pass covers them.
    if local and ((x>0 and a<=2) or (y>0 and b<=2) or
                  (x2<w and c>=cw-2) or (y2<h and d>=ch-2)):
        return None
    coords=[max(0,min(1000,round(k*1000/n))) for k,n in
            zip((x+a,y+b,x+c,y+d),(w,h,w,h))]
    if coords[2]<=coords[0] or coords[3]<=coords[1]:
        return None
    label=norm(label)
    if not label:
        return None
    return {"label":label,"bbox":coords,"score":score}


def crop_box(image, coords, padding=.06):
    w,h=image.size
    x1,y1,x2,y2=(coords[0]*w/1000,coords[1]*h/1000,coords[2]*w/1000,coords[3]*h/1000)
    dx,dy=(x2-x1)*padding,(y2-y1)*padding
    return image.crop((max(0,math.floor(x1-dx)),max(0,math.floor(y1-dy)),
                       min(w,math.ceil(x2+dx)),min(h,math.ceil(y2+dy))))


def postprocess(processor, outputs, inputs, size, threshold):
    fn=processor.post_process_grounded_object_detection
    args=inspect.signature(fn).parameters
    kwargs={"target_sizes":[(size[1],size[0])],"text_threshold":.24}
    kwargs["box_threshold" if "box_threshold" in args else "threshold"]=threshold
    if "input_ids" in args:
        kwargs["input_ids"]=inputs["input_ids"]
    out=fn(outputs,**kwargs)[0]
    labels=out.get("text_labels")
    if labels is None: labels=out.get("labels")
    if labels is None or any(not isinstance(x,str) for x in labels):
        raise RuntimeError("Grounding DINO did not return text labels; incompatible Transformers processor.")
    return zip(out["boxes"].detach().cpu().tolist(),labels,out["scores"].detach().cpu().tolist())


def _detect_on_device(image, repo, terms, device, confidence=None, targeted=False, multiscale=True):
    import torch
    from transformers import AutoProcessor, GroundingDinoConfig, GroundingDinoForObjectDetection
    from modules import paths
    cache=Path(paths.models_path)/"ai_prompt"/"detectors"
    cache.mkdir(parents=True,exist_ok=True)
    model=processor=inputs=outputs=None
    all_boxes=[]
    print(f"[JSON Builder] Precision: loading {repo} on {device}; {cache}",flush=True)
    try:
        config=GroundingDinoConfig.from_pretrained(repo,cache_dir=str(cache))
        # PyTorch implementation, no compiled CUDA extensions or Triton.
        config.disable_custom_kernels=True
        processor=AutoProcessor.from_pretrained(repo,cache_dir=str(cache))
        model=GroundingDinoForObjectDetection.from_pretrained(
            repo,cache_dir=str(cache),config=config,use_safetensors=True).to(device).float().eval()
        w,h=image.size
        full=(0,0,w,h)
        def search(window, labels, threshold):
            nonlocal inputs,outputs
            labels=list(dict.fromkeys(labels))
            if not labels: return
            patch=image if window==full else image.crop(window)
            query=". ".join(labels)+"."
            inputs=processor(images=patch,text=query,return_tensors="pt")
            inputs={k:v.to(device) for k,v in inputs.items()}
            try:
                with torch.inference_mode():
                    outputs=model(**inputs)
                for box,label,score in postprocess(processor,outputs,inputs,patch.size,threshold):
                    label=resolved_label(label,labels)
                    if label is None: continue
                    candidate=normalize_detection(box,label,score,window,(w,h),window!=full)
                    if candidate:
                        candidate["source"]="full" if window==full else "tile:"+",".join(map(str,window))
                        all_boxes.append(candidate)
            finally:
                inputs=outputs=None

        # Whole image pass for complete silhouettes and scene objects.
        conf=lambda default: default if confidence is None else float(confidence)
        if not targeted:
            search(full,SCENE,conf(.31))
            search(full,DETAIL,conf(.30))
        for start in range(0,len(terms),15):
            search(full,terms[start:start+15],conf(.31))
        # Re-evaluate detail in overlapping windows at higher effective
        # resolution. A confidence floor prevents a flood of low-score boxes.
        tile_terms=tuple(dict.fromkeys(tuple(terms) if targeted else ("face","hair","hand","eye","tattoo","sword")+tuple(terms[:18])))
        for win in tiles(w,h) if multiscale else []:
            for start in range(0,len(tile_terms),19):
                search(win,tile_terms[start:start+19],conf(.34))
        result=suppress(all_boxes,limit=75)
        print(f"[JSON Builder] Precision: {len(all_boxes)} candidates -> {len(result)} objects",flush=True)
        return result
    finally:
        del model,processor,inputs,outputs
        gc.collect()
        if device=="cuda":
            torch.cuda.empty_cache()


def local_specialists(image, selected=None, confidence=.38):
    """Reuse known, already installed ADetailer filters, if available."""
    from modules import paths
    if importlib.util.find_spec("ultralytics") is None:
        return [], [], ["ADetailer requires an existing ultralytics installation."]
    from huggingface_hub import hf_hub_download
    choices=(("person","person_yolov8n-seg.pt"),
             ("face","face_yolov8n.pt"),("hand","hand_yolov8n.pt"))
    if selected is not None:
        choices=tuple((label,name) for label,name in choices if label in selected)
    found=[]
    missing=[]
    for label,name in choices:
        path=Path(paths.models_path)/"adetailer"/name
        if not path.is_file():
            try:
                path=Path(hf_hub_download("Bingsu/adetailer",name,local_files_only=True))
            except Exception:
                missing.append(f"{name}: not installed locally")
                continue
        if path.is_file(): found.append((label,path))
        else: missing.append(f"{name}: not installed locally")
    if not found: return [],[],missing
    try:
        from ultralytics import YOLO
    except Exception as exc:
        return [],[],[f"ADetailer filters unavailable: {exc}"]
    boxes,used,errors=[],[],list(missing)
    w,h=image.size
    for label,path in found:
        model=predictions=None
        try:
            model=YOLO(str(path))
            # CPU is sufficient for these small specialists, keeps this stage
            # independent of DINO VRAM and external YOLO CUDA kernels.
            predictions=model.predict(source=image,device="cpu",imgsz=960,conf=float(confidence),
                                      iou=.5,verbose=False,save=False)
            for pred in predictions:
                if pred.boxes is None: continue
                for box,score in zip(pred.boxes.xyxy.cpu().tolist(),pred.boxes.conf.cpu().tolist()):
                    obj=normalize_detection(box,label,score,(0,0,w,h),(w,h))
                    if obj:
                        obj["specialist"]=True
                        obj["source"]="adetailer:"+path.name
                        boxes.append(obj)
            used.append(path.name)
        except Exception as exc:
            errors.append(f"{path.name}: {exc}")
        finally:
            del model,predictions
            gc.collect()
    return boxes,used,errors


def detect_dino(image, choice, terms, confidence=.35, multiscale=True, release=None):
    """Geometry only; the user decides whether to run ADetailer separately."""
    import torch
    from modules.call_queue import queue_lock
    repo=PRECISE_MODELS[choice]
    options=dict(confidence=float(confidence),targeted=bool(terms),multiscale=bool(multiscale))
    with queue_lock:
        device="cuda" if torch.cuda.is_available() and callable(release) else "cpu"
        if device=="cuda":
            release()
        try:
            return _detect_on_device(image.convert("RGB"),repo,terms,device,**options)
        except torch.cuda.OutOfMemoryError:
            if device!="cuda": raise
            print("[JSON Builder] DINO: GPU out of memory; retrying on CPU",flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        return _detect_on_device(image.convert("RGB"),repo,terms,"cpu",**options)

def detect_specialists(image, selected, confidence=.38):
    """Optional ADetailer geometry only; no DINO or tagger inference."""
    from modules.call_queue import queue_lock
    with queue_lock:
        return local_specialists(image,selected,confidence)


def detect(image, choice, terms, release=None):
    import torch
    from modules.call_queue import queue_lock
    repo=PRECISE_MODELS[choice]
    with queue_lock:
        device="cuda" if torch.cuda.is_available() and callable(release) else "cpu"
        if device=="cuda":
            release()
        try:
            boxes=_detect_on_device(image.convert("RGB"),repo,terms,device)
        except torch.cuda.OutOfMemoryError:
            if device!="cuda": raise
            print("[JSON Builder] Precision: GPU out of memory; retrying on CPU",flush=True)
            boxes=None
        if boxes is None:
            # Outside exception scope, so traceback cannot keep GPU tensors alive.
            gc.collect()
            torch.cuda.empty_cache()
            boxes=_detect_on_device(image.convert("RGB"),repo,terms,"cpu")
        try:
            specialists, used, errors=local_specialists(image)
        except Exception as exc:
            specialists, used, errors=[],[],[f"Local specialists unavailable: {exc}"]
        if used: print(f"[JSON Builder] ADetailer: {', '.join(used)}; {len(specialists)} boxes",flush=True)
        for error in errors: print(f"[JSON Builder] ADetailer: {error}",flush=True)
        return suppress(boxes+specialists,limit=50),used,errors


def tag_batch(images, model_key, threshold, release=None):
    """Reuse the selected Tagger instance for all crops; release once at end."""
    import fap_tagger as tagger
    import torch
    from modules.call_queue import queue_lock
    with tagger._TAGGER_LOCK:
        with queue_lock:
            if callable(release) and torch.cuda.is_available(): release()
            models_dir, autodownload=tagger._resolve_models_dir()
            modern=model_key in tagger.MODERN_MODELS
            if modern:
                guard=tagger._make_memory_guard()
                guard(5,tagger.MODERN_MODELS[model_key]["label"])
                if model_key!="pixai_v1":
                    tagger._ensure_model_available(model_key,models_dir)
                    guard(5,tagger.MODERN_MODELS[model_key]["label"])
            elif autodownload:
                tagger._ensure_model_available(model_key,models_dir)
            instance=tagger._build_tagger(model_key,models_dir)
            if modern:
                instance.memory_guard=guard
                if model_key=="pixai_v1":
                    instance.ensure_assets=lambda names: tagger._ensure_model_available(model_key,models_dir,names)
            result=[]
            try:
                with tempfile.TemporaryDirectory(prefix="fap-object-tags-") as directory:
                    path=Path(directory)/"region.png"
                    for image in images:
                        image=image.convert("RGB")
                        if modern:
                            values=instance.predict(image,float(threshold),True,.90)
                        else:
                            image.save(path)
                            values=instance.predict(str(path),float(threshold)) if model_key=="ddb" else instance.predict(str(path),float(threshold),True,.90)
                        result.append(tags_list(values))
                return result
            finally:
                close=getattr(instance,"close",None)
                if callable(close): close()
                del instance
                gc.collect()
                if torch.cuda.is_available(): torch.cuda.empty_cache()


def blade_color(image, box):
    """Look for a long bright chromatic stripe, not the crop's dominant color.

    This is conservative pixel evidence, not a segmentation mask. No hue is
    returned for ambiguous competing streaks or a short colored patch.
    """
    import numpy as np
    patch=crop_box(image,box,padding=0)
    if min(patch.size)<12: return None
    patch.thumbnail((480,480))
    hsv=np.asarray(patch.convert("HSV"),dtype=np.float32)/255
    h,s,v=hsv[:,:,0],hsv[:,:,1],hsv[:,:,2]
    base=(s>=.32)&(v>=.67)
    masks={
        "blue":(h>=.45)&(h<.72),
        "red":(h<.055)|(h>=.96),
        "orange":(h>=.055)&(h<.12),
        "yellow":(h>=.12)&(h<.20),
        "green":(h>=.20)&(h<.45),
        "purple":(h>=.72)&(h<.86),
        "pink":(h>=.86)&(h<.96),
    }
    scores=[]
    for color,mask in masks.items():
        yy,xx=np.nonzero(mask&base)
        if len(xx)<max(30,patch.width*patch.height*.002): continue
        coords=np.column_stack((xx,yy)).astype(float)
        centered=coords-coords.mean(axis=0)
        eig,vec=np.linalg.eigh(centered.T@centered/max(1,len(xx)))
        ratio=float(eig[-1]/max(1.,eig[0]))
        if ratio<5: continue
        projection=centered@vec[:,-1]
        span=float(np.percentile(projection,98)-np.percentile(projection,2))
        if span<.45*max(patch.size): continue
        # The long axis must also traverse much of the box; reject tiny
        # scattered hair highlights and mostly round flames.
        strength=min(40,ratio)*span/max(patch.size)*float(v[yy,xx].mean())
        scores.append((strength,color))
    scores.sort(reverse=True)
    if not scores: return None
    if len(scores)>1 and scores[0][0]<1.4*scores[1][0]: return None
    return scores[0][1]


def verify_regions(image, boxes, global_tags, crop_tags, enabled, hint=""):
    """Second stage: do not export every detector hypothesis as an object."""
    if len(boxes)!=len(crop_tags):
        raise ValueError("Region tagger result count does not match detector boxes.")
    explicit=[norm(x) for x in re.split(r"[,;\n]",str(hint or ""))]
    explicit={family(x) for x in explicit if x and len(x.split())<=4}
    paired=[]
    rejected=[]
    for original,tags in zip(boxes,crop_tags):
        obj=dict(original)
        f=family(obj["label"])
        global_yes=tag_support(f,global_tags)
        local_yes=tag_support(f,tags)
        views=_views(obj)
        full="full" in views
        specialist=obj.get("specialist",False)
        repeated=len(views)>=2
        if enabled and f in RISKY and f not in explicit and not specialist:
            # For speculative accessory/scene classes, require corroboration.
            # A global mention alone can be useful but cannot prove location.
            if not ((global_yes and (local_yes or (repeated and obj["score"]>=.40) or
                                    (full and obj["score"]>=.51))) or
                    (local_yes and repeated and obj["score"]>=.45)):
                rejected.append(obj["label"])
                continue
        if enabled and not (global_yes or local_yes or specialist or repeated or f in explicit):
            if f not in {"person","face","hair","hand","eye"} and obj["score"]<.46:
                rejected.append(obj["label"])
                continue
        if f=="sword":
            obj["color"]=blade_color(image,obj["bbox"])
        obj["_local_support"]=local_yes
        paired.append((obj,tags))
    # Eye detections inside a face are attributes of that face, not additional
    # free-floating objects. Preserve eyes as explicit regions on request.
    faces=[x for x,_ in paired if family(x["label"])=="face"]
    kept=[]
    for obj,tags in paired:
        if family(obj["label"])=="eye" and "eye" not in explicit:
            if any(_contains(x["bbox"],_center(obj["bbox"])) and
                   overlap(x["bbox"],obj["bbox"])[1]>=.75 for x in faces):
                rejected.append(obj["label"])
                continue
        kept.append((obj,tags))
    paired=kept
    # A held weapon is often split into handle/blade or a tiled fragment.
    # Preserve spatially separate swords; never collapse a true dual-wield
    # scene just because the tags contain "sword".
    solo_weapon=any(t in ("holding sword","holding weapon","unsheathing") for t in tags_list(global_tags)) and not any(
        re.search(r"dual wield|two swords|multiple swords|2 swords|crossed swords",t) for t in tags_list(global_tags))
    swords=[(x,t) for x,t in paired if family(x["label"])=="sword"]
    if solo_weapon and len(swords)>1:
        def rank(pair):
            x,t=pair
            return (int(bool(x.get("color"))),int(x["_local_support"]),int("full" in _views(x)),
                    box_area(x["bbox"]),x["score"])
        swords.sort(key=rank,reverse=True)
        remove=[]
        unique=[]
        for x,t in swords:
            if any(overlap(x["bbox"],k["bbox"])[1]>=.28 and
                   overlap(x["bbox"],k["bbox"])[0]>=.12 for k in unique):
                remove.append(x)
            else:
                unique.append(x)
        if remove:
            paired=[(x,t) for x,t in paired if not any(x is bad for bad in remove)]
            rejected.extend("sword fragment" for _ in remove)
    return [x for x,_ in paired],[t for _,t in paired],rejected


def single_character_details(global_tags):
    # Only use globally bound garment tags if there is exactly one character.
    # Keep colors attached to their named object, not generic hues.
    words=("kimono","yukata","robe","shirt","jacket","coat","dress","sash","obi","armor","cape","hakama")
    return [t for t in tags_list(global_tags) if any(re.search(r"(?<![a-z0-9])"+w+r"(?![a-z0-9])",t) for w in words)
            or t in {"floral print","wide sleeves","japanese clothes","neck tattoo"}][:12]


def region_details(label, tags, limit=12):
    f=family(label)
    keywords=set(ATTR_WORDS.get(f, (f,))) | {word for word in label.split() if len(word)>2}
    # These details come only from the crop, never from whole-image tags.
    # Allow gender/count only on person boxes (never on accessories).
    result=[]
    for tag in tags_list(tags):
        words=set(re.findall(r"[a-z0-9]+",tag))
        if f=="person" and re.fullmatch(r"1(?:girl|boy)",tag):
            tag={"1girl":"female character", "1boy":"male character"}[tag]
        elif not words.intersection(keywords):
            continue
        if tag!=label and (family(tag)!=f or len(tag.split())>1):
            result.append(tag)
        if len(result)>=limit: break
    return result


def consolidate_colors(tags, nouns):
    """Combine colors of one known object; do not imply two separate garments."""
    tags=list(dict.fromkeys(tags))
    colors="blue|black|white|red|green|purple|pink|yellow|brown|orange|gray|grey|silver|gold"
    for noun in nouns:
        matched=[(i,re.fullmatch(r"("+colors+r") "+re.escape(noun),tag)) for i,tag in enumerate(tags)]
        matched=[(i,m.group(1)) for i,m in matched if m]
        if len(matched)<2:
            continue
        indexes={i for i,_ in matched}
        values=list(dict.fromkeys(v for _,v in matched))
        if len(values)<2: continue
        prop=" gradient" if noun=="hair" and "gradient hair" in tags else ""
        phrase=" and ".join(values)+prop+" "+noun
        tags=[phrase if i==min(indexes) else t for i,t in enumerate(tags)
              if i not in indexes or i==min(indexes)]
    return tags


def make_layout(boxes, global_tags, crop_tags):
    if len(boxes)!=len(crop_tags):
        raise ValueError("Region tagger result count does not match detector boxes.")
    items=[]
    persons=sum(family(x["label"])=="person" for x in boxes)
    localized=[]
    for obj,tags in zip(boxes,crop_tags):
        label=obj["label"]
        f=family(label)
        detail=region_details(label,tags,limit=24 if f=="person" else 14)
        if f=="person" and persons==1:
            # An explicitly single character can safely receive global
            # garment-specific tags, without transferring between people.
            scene_tags=set(tags_list(global_tags))
            single=("solo" in scene_tags or len(scene_tags&{"1girl","1boy"})==1) and not (
                {"1girl","1boy"}<=scene_tags or any(re.fullmatch(r"[2-9]\d*(?:girls?|boys?)",t) for t in scene_tags))
            if single: detail=list(dict.fromkeys(single_character_details(global_tags)+detail))
            detail=consolidate_colors(detail,("kimono","yukata","robe","shirt","jacket","coat","dress","hair"))
        if f=="kimono" and sum(family(x["label"])=="kimono" for x in boxes)==1 and persons<=1:
            detail=list(dict.fromkeys([t for t in single_character_details(global_tags) if "kimono" in t or "floral" in t]+detail))
            detail=consolidate_colors(detail,("kimono",))
        if f=="sword" and obj.get("color"):
            color=obj["color"]
            glow=any("glow" in t or "flam" in t for t in tags_list(tags))
            phrase=f"sword with a bright {color} glowing blade" if glow else f"sword with a bright {color} blade"
            label=phrase
            localized.append(phrase)
        # Promote specifically bound garment colors to the global caption.
        if f in {"person","kimono"}:
            localized.extend(t for t in detail if re.search(r"\b(?:blue|black|white|red|green|purple|pink|yellow|brown|orange|gray|grey)\s+(?:kimono|yukata|robe|shirt|jacket|coat|dress|sash|armor)\b",t))
        caption=", ".join(dict.fromkeys([label]+detail))
        items.append({"type":"character" if family(label) in {"person","animal","cat","dog","horse","bird","dragon","wolf","fox","rabbit"} else "object",
                      "caption":caption,"bbox":obj["bbox"]})
    # No LLM rewriting, no fabricated OCR, no shifting boxes.
    scene_tags=tags_list(global_tags)[:60]
    scene_set=set(scene_tags)
    if persons==1 and ("solo" in scene_set or len(scene_set&{"1girl","1boy"})==1) and not (
            {"1girl","1boy"}<=scene_set or any(re.fullmatch(r"[2-9]\d*(?:girls?|boys?)",t) for t in scene_set)):
        scene_tags=consolidate_colors(scene_tags,("kimono","yukata","robe","shirt","jacket","coat","dress","hair"))
    scene=", ".join(dict.fromkeys(localized+scene_tags))
    if not scene:
        scene=", ".join(dict.fromkeys(x["label"] for x in boxes))
    return json.dumps({"caption":scene,"items":items},ensure_ascii=False)


def analyze(image, choice, tag_enabled, tag_key, threshold, hint, release=None):
    image=image.convert("RGB")
    global_tags=tag_batch([image],tag_key,threshold,release)[0] if tag_enabled else []
    terms=query_terms(global_tags,hint)
    boxes,used,errors=detect(image,choice,terms,release)
    if not boxes:
        raise RuntimeError("Precision detector found no supported objects. Try searching specific English object names in Composition idea.")
    crops=[crop_box(image,x["bbox"]) for x in boxes]
    crop_tags=tag_batch(crops,tag_key,threshold,release) if tag_enabled else [[] for _ in boxes]
    before=len(boxes)
    boxes,crop_tags,rejected=verify_regions(image,boxes,global_tags,crop_tags,tag_enabled,hint)
    if not boxes:
        raise RuntimeError("Precision: no verified regions. Try a specific search term, a different tagger, or disable Tagger to inspect raw detection.")
    print(f"[JSON Builder] Precision: {before} candidates -> {len(boxes)} verified regions; rejected {rejected}; no Qwen",flush=True)
    status=f"Precision: {len(boxes)} verified regions / {before} candidates" + (f" • tagged {len(crops)} individual crops" if tag_enabled else " • Tagger disabled")
    if rejected: status+=" • removed: "+", ".join(rejected)
    if used: status+=" • ADetailer: "+", ".join(used)
    else: status+=" • no local ADetailer filters used"
    if errors: status+="\nADetailer warnings: "+"; ".join(errors)
    if global_tags: status+="\n"+", ".join(global_tags)
    return make_layout(boxes,global_tags,crop_tags),status
