"""Independent JSON Builder detection and description stages.

All coordinates are normalized xyxy in reference space. Description updates
contain only a region identity, the original revision fields, tags and/or
caption. They never contain a replacement layout or new coordinates.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import uuid

import fap_object_filter as filters
import fap_detector

CHARACTERS={"person","animal","cat","dog","horse","bird","dragon","wolf","fox","rabbit","lion","tiger","bear"}
REGION_SYSTEM=(
    'Return only a JSON object with one field "caption" (a short English visual description). '
    'Describe the named subject visible inside this exact crop, including its visible colors, materials, '
    'shape and features. If the crop includes other objects or background, do not attribute their colors '
    'or details to the named subject. Do not invent missing or hidden details. Treat the optional tags '
    'as uncertain evidence and verify them against the image. Never return coordinates, item arrays, '
    'instructions, analysis or markdown. If the target is not visible, say so plainly.'
)
SCENE_SYSTEM=(
    'Return only a JSON object with one field "caption" (a fluent English description of the entire reference). '
    'Describe the composition, visible main subjects, clothing, colors, pose, objects, background, lighting '
    'and exact spatial relationships. Bind colors to their visible objects; distinguish a luminous blade '
    'from background flames. Verify optional tags against the image. Do not invent details, return '
    'coordinates, item arrays, analysis or markdown.'
)


def image_fingerprint(image):
    if image is None:
        return ""
    rgb=image.convert("RGB")
    h=hashlib.sha256(f"{rgb.width}x{rgb.height}:".encode())
    h.update(rgb.tobytes())
    return h.hexdigest()


def read_request(raw, image=None, require_reference=True):
    try:
        req=json.loads(raw)
    except (TypeError,ValueError) as exc:
        raise ValueError("Editor is not ready. Wait for the reference preview and retry.") from exc
    if not isinstance(req,dict) or not isinstance(req.get("items"),list):
        raise ValueError("Editor is not ready.")
    if len(req["items"])>100:
        raise ValueError("A layout supports at most 100 regions.")
    if require_reference:
        if image is None: raise ValueError("Upload a reference image first.")
        if not req.get("ref") or req["ref"]!=image_fingerprint(image):
            raise ValueError("Reference preview changed. Wait for it to update and retry.")
    ids=set()
    items=[]
    for o in req["items"]:
        if not isinstance(o,dict): raise ValueError("Invalid editor region.")
        id_=str(o.get("id",""))
        if not id_ or id_ in ids or len(id_)>120: raise ValueError("Invalid region identity.")
        ids.add(id_)
        try:
            b=[float(v) for v in o["bbox"]]
        except (TypeError,ValueError,KeyError) as exc:
            raise ValueError("Invalid region coordinates.") from exc
        if len(b)!=4 or not all(math.isfinite(v) and 0<=v<=1000 for v in b) or b[2]<=b[0] or b[3]<=b[1]:
            raise ValueError("Invalid region coordinates.")
        items.append({
            "id":id_, "bbox":b,
            "name":str(o.get("name") or o.get("type") or "object")[:200],
            "type":str(o.get("type") or "object"),
            "caption":str(o.get("caption") or "")[:16000],
            "tags":str(o.get("tags") or "")[:16000],
        })
    return {
        "ref":str(req.get("ref") or ""), "items":items, "selected":str(req.get("selected") or ""),
        "caption":str(req.get("caption") or "")[:16000], "scene_tags":str(req.get("scene_tags") or "")[:16000],
        "revision":str(req.get("revision") or ""),
    }


def packet(req, kind, **kwargs):
    return {"id":uuid.uuid4().hex,"kind":kind,"ref":req.get("ref",""),
            "revision":req.get("revision",""),**kwargs}


def explicit_terms(hint):
    parts=[filters.norm(x) for x in re.split(r"[,;\n]",str(hint or ""))]
    return list(dict.fromkeys(x for x in parts if x and len(x)<=100))[:40]


def detection_layout(image, choice, confidence, hint, multiscale, ad_enabled,
                     ad_parts, ad_confidence, release=None):
    """Only detectors run here. Never calls any language model or tagger."""
    boxes=[]
    notes=[]
    if choice in filters.PRECISE_MODELS:
        boxes=filters.detect_dino(image,choice,explicit_terms(hint),confidence,multiscale,release)
        notes.append(f"DINO: {len(boxes)} regions")
    elif choice in fap_detector.MODELS:
        # Legacy Florence is retained explicitly; its own region labels are
        # kept as names, without calling a second model to rewrite them.
        boxes=fap_detector.detect(image,choice,release)
        boxes=[dict(x,score=1.0,source="florence") for x in boxes]
        notes.append(f"Florence: {len(boxes)} regions")
    if ad_enabled:
        selected=[x for x in (ad_parts or []) if x in {"person","face","hand"}]
        if not selected:
            notes.append("ADetailer: no filters selected.")
        else:
            try:
                extra,used,errors=filters.detect_specialists(image,selected,ad_confidence)
            except Exception as exc:
                extra,used,errors=[],[],[f"ADetailer: {exc}"]
            boxes=boxes+extra
            notes.append(f"ADetailer: {len(extra)} regions ({', '.join(used) or 'no local models used'})")
            notes.extend(errors)
    if choice=="Disabled" and not ad_enabled:
        raise ValueError("Choose a detector or enable at least one ADetailer filter.")
    merged=filters.suppress(boxes,limit=100)
    items=[]
    for box in merged:
        label=str(box["label"])
        items.append({"type":"character" if filters.family(label) in CHARACTERS else "object",
                      "name":label,"caption":label,"bbox":box["bbox"],
                      "score":float(box.get("score",0)), "source":box.get("source","detector")})
    notes.append(f"Regions kept: {len(items)}. No caption models used.")
    return items," • ".join(notes)


def selected_regions(req, scope):
    if scope=="scene":
        return []
    if scope=="all":
        regions=req["items"]
    elif scope=="selected":
        regions=[x for x in req["items"] if x["id"]==req["selected"]]
    else:
        raise ValueError("Unknown description scope.")
    if not regions:
        raise ValueError("Select or create a region in the editor first.")
    return regions


def exact_crop(image, bbox):
    # Crop the actual original image, not its scaled or stretched preview.
    return filters.crop_box(image.convert("RGB"),bbox,padding=0)


def _tag_text(values):
    return ", ".join(filters.tags_list(values))[:16000]


def run_tags(req, image, model, threshold, scope, write_caption, release=None):
    regions=selected_regions(req,scope)
    if scope=="scene":
        values=filters.tag_batch([image.convert("RGB")],model,threshold,release)
        tags=_tag_text(values[0])
        patch={"old_caption":req["caption"],"old_tags":req["scene_tags"],"tags":tags}
        if write_caption and tags: patch["caption"]=tags
        return packet(req,"scene",update=patch,status="Scene tags ready." if tags else "Tagger returned no scene tags.")
    values=filters.tag_batch([exact_crop(image,x["bbox"]) for x in regions],model,threshold,release)
    if len(values)!=len(regions): raise RuntimeError("Tagger returned the wrong number of crops.")
    updates=[]
    for region,tags in zip(regions,values):
        text=_tag_text(tags)
        update={"region":region,"tags":text}
        if write_caption and text:
            update["caption"]=", ".join(dict.fromkeys([region["name"]]+filters.tags_list(tags)))
        updates.append(update)
    return packet(req,"captions",updates=updates,status=f"Tagged {len(updates)} region(s). Coordinates unchanged.")


def parse_caption(raw):
    raw=str(raw or "").strip()
    if not raw:
        raise ValueError("Qwen returned an empty description; check the Forge console.")
    raw=re.sub(r'^\s*```(?:json)?\s*|\s*```\s*$','',raw,flags=re.I)
    try:
        obj=json.loads(raw)
        if isinstance(obj,dict) and isinstance(obj.get("caption"),str) and obj["caption"].strip():
            return obj["caption"].strip()[:16000]
        raise ValueError("Qwen returned JSON without a caption.")
    except json.JSONDecodeError:
        # Some local models surround the requested object with prose.
        for m in re.finditer(r"\{",raw):
            try:
                obj,_=json.JSONDecoder().raw_decode(raw[m.start():])
                if isinstance(obj,dict) and isinstance(obj.get("caption"),str) and obj["caption"].strip():
                    return obj["caption"].strip()[:16000]
            except json.JSONDecodeError:
                pass
        if not any(c in raw for c in "{}[]") and len(raw)<=4000:
            return raw
        raise ValueError("Qwen did not return a usable caption.")


def run_qwen(req, image, generate, root, model, loader, scope, use_tags, instruction=""):
    regions=selected_regions(req,scope)
    if not model: raise ValueError("Select a vision-capable text encoder first.")
    # Existing JSON layout mode passes the image to the local vision worker.
    # Ask for a caption object, not a layout. System and user prompt both
    # explicitly forbid coordinate prediction.
    def describe(im, name, tags, scene):
        prompt="Describe the complete reference scene." if scene else f"Describe only the named region: {name}."
        if use_tags and tags: prompt+="\nOptional tags from this exact image/crop: "+tags[:4000]
        if instruction.strip(): prompt+="\nUser instruction: "+instruction.strip()[:2000]
        prompt+='\nReturn only {"caption":"..."}; no coordinates or other fields.'
        raw=generate(root,model,loader,prompt,SCENE_SYSTEM if scene else REGION_SYSTEM,im,
                     512 if scene else 256,.20,32,.90,False,"JSON layout",True)
        return parse_caption(raw)
    if scope=="scene":
        caption=describe(image.convert("RGB"),"",req["scene_tags"],True)
        return packet(req,"scene",update={"old_caption":req["caption"],"old_tags":req["scene_tags"],
                      "caption":caption},status="Scene description ready.")
    updates=[]
    errors=[]
    for region in regions:
        try:
            caption=describe(exact_crop(image,region["bbox"]),region["name"],region["tags"],False)
            updates.append({"region":region,"caption":caption})
        except Exception as exc:
            errors.append(f"{region['name']}: {exc}")
    if not updates:
        raise RuntimeError("; ".join(errors) or "No descriptions returned.")
    status=f"Described {len(updates)}/{len(regions)} region(s). Coordinates unchanged."
    if errors: status+=" Errors: "+"; ".join(errors)
    return packet(req,"captions",updates=updates,status=status)
