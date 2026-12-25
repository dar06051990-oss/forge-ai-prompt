"""Experimental, per-sampling MOSS guidance. No model weights or global callbacks changed."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from bisect import bisect_left, bisect_right

MODES = ("APG", "Simple SLG", "Standard SLG", "Prompt Reinjection", "Attend-and-Excite")
PREFIX = "[Forge AI Prompt / MOSS Guidance]"
MARK = "_fap_moss_guidance"
VERSION = "Preview 5"
DIAG_ATTR = "_fap_moss_guidance_diagnostics"
DEFAULTS = (0.5, 0.0, 0.0, "22", 3.0, 0.0, 0.5, 0.08, "", 3)
HOOKS = ("sampler_pre_cfg_function", "sampler_post_cfg_function")
# APG eta, limit, momentum; SLG layers, scale, start/end; reinjection weight;
# explicit subjects; number of numerical refinement steps.

def _finite(v, default, low, high):
    try:
        v = float(v)
        return min(high, max(low, v)) if math.isfinite(v) else default
    except (ValueError, TypeError):
        return default

def settings(values):
    v = list(values) if isinstance(values, (tuple, list)) else []
    v = (v + list(DEFAULTS[len(v):]))[:len(DEFAULTS)]
    start = _finite(v[5], 0, 0, 1)
    end = _finite(v[6], .5, 0, 1)
    return dict(eta=_finite(v[0], .5, 0, 1), limit=_finite(v[1], 0, 0, 30),
                momentum=_finite(v[2], 0, -.95, .95), layers=str(v[3]),
                scale=_finite(v[4], 3, 0, 5), start=min(start,end), end=max(start,end),
                weight=_finite(v[7], .08, 0, .2),
                subjects=str(v[8])[:512], probes=int(_finite(v[9], 3, 1, 8)))

def parse_layers(s, count):
    if not re.fullmatch(r"\s*\d+(?:\s*[,;]\s*\d+)*\s*", s):
        raise ValueError("Enter zero-based layer numbers separated by commas")
    layers = sorted(set(map(int,re.findall(r"\d+",s))))
    if not layers or len(layers)>8 or any(n>=count for n in layers):
        raise ValueError(f"Choose 1–8 layers in the range 0–{count-1}")
    return layers

def mark(fn):
    setattr(fn, MARK, True)
    return fn

class Diagnostics:
    """One sampling run. Measures actual returned predictions, never just hook registration."""
    def __init__(self, p, mode):
        self.p, self.mode = p, mode
        self.counts = Counter()
        self.reasons = Counter()
        self.peak = 0.0
        self.peak_relative = 0.0
        self.measurement = None
        self.label = None
        self.finished = False
        self.installed = False
        self.metadata("requested")
        print(f"{PREFIX} {VERSION}: requested {mode}; CFG={getattr(p, 'cfg_scale', '?')}", flush=True)

    def metadata(self, status):
        params = getattr(self.p, "extra_generation_params", None)
        if isinstance(params, dict):
            params.update({"FAP MOSS Guidance": self.mode, "FAP MOSS Guidance status": status})

    def count(self, key):
        self.counts[key] += 1

    def note(self, reason):
        reason = str(reason)
        self.reasons[reason] += 1
        if self.reasons[reason] == 1:
            print(f"{PREFIX} {self.mode}: {reason}", flush=True)

    def install(self, model, opt, strength, start, end):
        self.installed = True
        self.metadata("hook installed; not yet measured")
        print(f"{PREFIX} {VERSION}: installed {self.mode}; model={type(model).__name__}; "
              f"layers={len(model.layers)}; sigma={float(start):.6g}..{float(end):.6g}; "
              f"strength={strength:.3g}; settings={opt}", flush=True)

    def compare(self, baseline, candidate, label):
        import torch
        if not (torch.is_tensor(baseline) and torch.is_tensor(candidate) and baseline.shape == candidate.shape):
            self.note("measurement failed: output tensors have different shapes/types")
            return None
        with torch.no_grad():
            a = baseline.detach().float()
            b = candidate.detach().float()
            delta = b - a
            # Transfer a single small diagnostic vector; no GPU tensor is retained.
            rms, reference, peak = torch.stack((delta.square().mean().sqrt(), a.square().mean().sqrt(), delta.abs().amax())).tolist()
        if not all(map(math.isfinite, (rms, reference, peak))):
            self.note("non-finite output difference")
            return None
        relative = rms / max(reference, 1e-12)
        changed = peak > 0.0
        self.count("measured")
        self.count("changed" if changed else "unchanged")
        self.peak = max(self.peak, peak)
        self.peak_relative = max(self.peak_relative, relative)
        self.label = label
        self.measurement = (rms, relative, peak)
        if self.counts["measured"] == 1 or (changed and self.counts["changed"] == 1):
            print(f"{PREFIX} {self.mode} prediction delta [{label}]: rms={rms:.7g}; "
                  f"relative={relative:.5%}; max={peak:.7g}; {'CHANGED' if changed else 'ZERO'}", flush=True)
        self.metadata(f"{label}: {'changed' if self.counts['changed'] else 'zero delta'}; max relative RMS={self.peak_relative:.5%}")
        params = getattr(self.p, "extra_generation_params", None)
        if isinstance(params, dict):
            params["FAP MOSS delta RMS relative max"] = round(self.peak_relative, 8)
        return changed

    def finish(self):
        if self.finished:
            return
        self.finished = True
        if self.counts["changed"]:
            status = "MEASURED CHANGE"
        elif self.counts["measured"]:
            status = "ZERO MEASURED CHANGE"
        elif self.counts["applied"]:
            status = "HOOK APPLIED; PREDICTION NOT MEASURED"
        elif self.installed:
            status = "NO CORRECTION APPLIED"
        else:
            status = "NOT INSTALLED"
        if not self.counts["visited"] and self.installed:
            self.note("no sampler/model hook invoked; check runtime compatibility or later patcher replacement")
        elif not self.counts["eligible"] and self.installed and self.counts["visited"]:
            self.note("no eligible sampling evaluations")
        self.metadata(f"{status}; {self.label or 'no tensor comparison'}; peak relative RMS={self.peak_relative:.5%}")
        print(f"{PREFIX} {VERSION} SUMMARY {self.mode}: {status}; "
              f"visited={self.counts['visited']}, eligible={self.counts['eligible']}, "
              f"applied={self.counts['applied']}, measured={self.counts['measured']}, "
              f"changed={self.counts['changed']}, zero={self.counts['unchanged']}, "
              f"skipped_blocks={self.counts['skipped_blocks']}, max_relative_RMS={self.peak_relative:.5%}, "
              f"max_abs={self.peak:.7g}; reasons={dict(self.reasons)}", flush=True)


def finish(p):
    report = getattr(p, DIAG_ATTR, None)
    if report is not None:
        report.finish()
        delattr(p, DIAG_ATTR)


def _unit_conditioning(cond):
    if not isinstance(cond, (list, tuple)) or not cond:
        return False
    try:
        return all(isinstance(row, dict) and float(row.get("strength", 1)) == 1
                   and all(row.get(k) is None for k in ("area", "mask", "control")) for row in cond)
    except (ValueError, TypeError):
        return False


def _native_slg_equivalent(fn, layers, opt):
    if not _is_native_slg(fn):
        return False
    try:
        from modules.shared import opts
        return (bool(opts.slg_enable) and parse_layers(str(opts.slg_single_layers), 42) == layers
                and abs(float(opts.slg_start_percent) - opt["start"]) < 1e-6
                and abs(float(opts.slg_end_percent) - opt["end"]) < 1e-6)
    except Exception:
        return False


def detach(p):
    finish(p)
    unet = p.sd_model.forge_objects.unet
    opts = unet.model_options
    changed = any(any(getattr(f, MARK, False) for f in opts.get(k, [])) for k in HOOKS)
    current = opts.get("model_function_wrapper")
    if getattr(current, MARK, False):
        changed = True
    if not changed:
        return
    clone = unet.clone()
    for k in HOOKS:
        if k in clone.model_options:
            remaining = [f for f in clone.model_options[k] if not getattr(f, MARK, False)]
            if remaining:
                clone.model_options[k] = remaining
            else:
                clone.model_options.pop(k, None)
    if getattr(current, MARK, False):
        previous = current._fap_previous
        if previous is None:
            clone.model_options.pop("model_function_wrapper", None)
        else:
            clone.set_model_unet_function_wrapper(previous)
    p.sd_model.forge_objects.unet = clone

def _is_native_slg(fn):
    return (fn is not None and "SkipLayerGuidance" in getattr(fn,"__qualname__","")
            and (getattr(fn,"__module__","").split(".")[-1] == "slg"
                 or getattr(getattr(fn,"__code__",None),"co_filename","").replace("\\","/").endswith("/slg.py")))

def _base_options(options, remove_slg=False):
    result = dict(options)
    fn = result.get("sampler_calc_cond_batch_function")
    if fn is not None:
        if not remove_slg or not _is_native_slg(fn):
            raise ValueError("Another sampling batch controller is active")
        result.pop("sampler_calc_cond_batch_function",None)
    return result

def _patch_skip(options, layers, on_skip=None):
    # Copy only the affected option branches; never mutate a shared Forge patch.
    out = dict(options)
    tr = dict(out.get("transformer_options", {}))
    patches = dict(tr.get("patches_replace", {}))
    dit = dict(patches.get("dit", {}))
    for n in layers:
        key = ("single_block", n)
        if key in dit or any(isinstance(k, tuple) and k[:2] == key for k in dit):
            raise ValueError(f"Layer {n} already patched by another extension")
        def skip(args, extra_args, layer=n):
            if on_skip is not None:
                on_skip(layer)
            return {"img": args["img"]}
        dit[key] = skip
    patches["dit"] = dit; tr["patches_replace"] = patches; out["transformer_options"] = tr
    return out

def _calc(model, cond, uncond, x, sigma, options):
    from backend.sampling import sampling_function
    # Calling the public dispatcher with no custom batch controller avoids recursion.
    return sampling_function.calc_cond_uncond_batch(model, cond, uncond, x, sigma, options)

def _sigma(t):
    return float(t.flatten()[0].item())

def _rms(x):
    return x.float().square().mean().sqrt().clamp_min(1e-6)

def apg_delta(cond, uncond, eta, limit, momentum, state, sigma):
    """Project the conditional difference on the prediction direction (ICLR 2025)."""
    import torch
    c = cond.float()
    delta = c - uncond.float()
    axes = tuple(range(1,delta.ndim))
    old = state.get("buffer")
    if (old is not None and old.shape == delta.shape and old.device == delta.device
            and sigma < state.get("sigma", math.inf)):
        delta = delta + momentum*old
    if sigma <= state.get("sigma",math.inf):
        state["buffer"] = delta.detach()
        state["sigma"] = sigma
    else:
        state.clear(); state.update(buffer=delta.detach(),sigma=sigma)
    if limit > 0:
        norm = torch.linalg.vector_norm(delta,dim=axes,keepdim=True)
        delta = delta * (limit/norm.clamp_min(1e-8)).clamp(max=1)
    unit = c / torch.linalg.vector_norm(c,dim=axes,keepdim=True).clamp_min(1e-8)
    parallel = (delta*unit).sum(dim=axes,keepdim=True)*unit
    return delta + (eta-1.0)*parallel

def _positive_rows(flags, batch):
    if not isinstance(flags,(list,tuple)) or not flags or batch%len(flags) or any(x not in (0,1) for x in flags):
        return []
    return [i for i in range(batch) if flags[i//(batch//len(flags))]==0]

def reinject(text, origin, weight):
    """Distribution-anchored residual, MOSS adaptation without offline Procrustes calibration."""
    import torch
    x=text.float(); y=origin.float()
    mean=x.mean(dim=-1,keepdim=True)
    sd=x.std(dim=-1,unbiased=False,keepdim=True)
    a=(x-mean)/sd.clamp_min(1e-6)
    b=(y-y.mean(dim=-1,keepdim=True))/y.std(dim=-1,unbiased=False,keepdim=True).clamp_min(1e-6)
    # Re-normalize the mixed representation to recover the target per-token RMS/mean.
    mix=a+weight*b
    mix=(mix-mix.mean(dim=-1,keepdim=True))/mix.std(dim=-1,unbiased=False,keepdim=True).clamp_min(1e-6)
    out=(mean+sd*mix).to(text.dtype)
    return out if bool(torch.isfinite(out).all()) else text

# Lightweight phrase selection for ordinary prompts. These are ranking hints,
# not a closed list of permitted objects or a linguistic model.
_SUBJECT_WORD = re.compile(r"[^\W_]+(?:[-’'][^\W_]+)*", re.UNICODE)
_ARTICLES = set("a an the this that these those one two several some".split())
_SUBJECT_BREAKS = _ARTICLES | set("""
and or with without of in on at by to from into onto over under above below
behind beside near between among around through across against before after
inside outside underneath upon alongside next is are was were be being been
has have had there it its his her their my our your who which that as while
wearing wears wear dressed holding holds hold carrying carries sitting sits
standing stands walking walks running runs riding rides looking looks facing
driving drives flying flies playing plays leaning leans surrounded sitting
showing depicts depicting features featuring including include using painted
lit wearing standing posed poses posing made make create generate draw render
в на с со у за под над около возле рядом между через из по к от и или без
для это который которая которые стоит стоящая сидит сидящая держит держащая
идёт идет бежит смотрит одета одет носит изображает изображение
""".split())
_SUBJECT_CORES = set("""
woman women man men girl girls boy boys child children person people lady
gentleman teenager adult couple family crowd character humanoid robot android
astronaut knight wizard witch soldier princess queen king fairy elf vampire
dog dogs cat cats kitten puppy horse horses bird birds fox wolf wolves tiger
lion bear rabbit deer owl eagle butterfly dragon dinosaur fish whale dolphin
elephant panda monkey turtle snake shark unicorn creature monster animal
1girl 1boy 2girls 2boys
девушка женщина мужчина парень мальчик девочка ребёнок ребенок человек люди
кот кошка собака лошадь птица волк лиса медведь дракон робот персонаж
""".split())
_SUBJECT_OBJECTS = set("""
umbrella bicycle bike motorcycle car truck bus train airplane plane boat ship
sword shield book chair table bench lamp lantern backpack bag camera telephone
phone cup glass bottle flower flowers rose tree mountain mountains house building
castle tower bridge street city forest garden island beach ocean sea river lake
waterfall temple village cottage spaceship spacecraft balloon guitar piano violin
dress gown coat jacket hat helmet ring necklace crown clock cake apple fruit
sign text lettering logo window door bench sofa couch bed mirror statue
зонт велосипед машина автомобиль мотоцикл поезд самолёт корабль книга стол
стул фонарь сумка цветок дерево гора дом замок мост город лес река озеро
платье куртка шляпа корона вывеска окно дверь меч
""".split())
_SUBJECT_STYLE = set("""
masterpiece quality best worst lowres highres high-resolution high-quality best-quality low-quality ultra-detailed
ultra detailed detail highly professional photorealistic realistic realism
hyperrealistic cinematic photography photograph photo artwork art illustration
render rendering resolution hd uhd hdr 4k 8k 16k sharp focus bokeh depth field
lighting light shadows shadow contrast exposure composition framing angle
view shot portrait close-up closeup wide-angle macro lens film grain aesthetic
beautiful stunning amazing gorgeous intricate perfect high low soft hard
smooth dramatic dynamic vibrant natural atmospheric volumetric studio
award-winning award winning masterpiece excellent exquisite premium
no negative watermark jpeg artifacts rating score style anime manga watercolor
oil painting digital 3d cgi monochrome black-and-white highly detailed solo
night day dusk dawn daylight sunrise sunset noon afternoon evening morning
качество шедевр реализм реалистичный фотореализм киношный кино освещение
детализация высокое высокодетализированный красивый красивая фото фотография
портрет рисунок стиль резкость контраст композиция
""".split())
_SUBJECT_ATTRIBUTES = set("""
hair eyes eye skin face hands hand fingers finger legs arms body lips nose
eyebrows eyelashes smile expression makeup background foreground atmosphere
texture colors colour color pattern pose silhouette scenery black white red blue green
yellow purple pink brown silver gold gray grey orange blonde dark pale bright
волосы волос глаза глаз кожа лицо руки кисти пальцы ноги губы нос фон
текстура цвет поза волосами волосах волосов глазами глазах лицом коже кожей
чёрный черный белый красный синий зеленый зелёный тёмный темный светлый
""".split())
_NEGATION = set("no not without excluding except avoid без нет кроме".split())


def _plain_subject_candidates(prompt, limit):
    """Rank short literal phrases without dependencies or a second model call."""
    # Do not let LoRA/embedding/control markup become an object. Preserve indices.
    masked = re.sub(r"<[^<>\r\n]+>", lambda m: " " * len(m.group()), prompt)
    candidates = []
    run = []
    introduced = False
    negated = False
    previous_end = 0

    def flush():
        nonlocal run, introduced, negated
        if not run:
            return
        if not negated:
            # Keep the noun-bearing tail, not a long descriptive clause.
            words = run[-4:]
            terms = [m.group().lower() for m in words]
            meaningful = [w for w in terms if w not in _SUBJECT_STYLE
                          and w not in _SUBJECT_ATTRIBUTES and not w.isdigit()]
            if meaningful:
                head = terms[-1]
                known_core = any(w in _SUBJECT_CORES or re.fullmatch(r"\d+(?:girls?|boys?)", w)
                                 for w in terms)
                known_object = any(w in _SUBJECT_OBJECTS for w in terms)
                # A style/attribute head is usually not a subject, even if the
                # phrase contains arbitrary adjectives (e.g. "long black hair").
                if (head not in _SUBJECT_STYLE and head not in _SUBJECT_ATTRIBUTES
                        and not head.isdigit()):
                    phrase = prompt[words[0].start():words[-1].end()]
                    score = (12 if known_core else 7 if known_object else 2)
                    score += 3 if introduced else 0
                    if any(w in _SUBJECT_STYLE for w in terms):
                        score -= 2
                    candidates.append((score, words[0].start(), phrase))
        run = []
        introduced = False
        negated = False

    for word in _SUBJECT_WORD.finditer(masked):
        gap = prompt[previous_end:word.start()]
        if gap and not gap.isspace():
            flush()
            # Negation ends at punctuation/markup, not at every function word.
            negated = False
            introduced = False
        term = word.group().lower()
        if term in _NEGATION:
            flush()
            negated = True
        elif term in _SUBJECT_BREAKS:
            was_negated = negated
            flush()
            negated = was_negated
            introduced = term in _ARTICLES
        else:
            run.append(word)
        previous_end = word.end()
    flush()
    result = []
    seen = set()
    for _, _, phrase in sorted(candidates, key=lambda x: (-x[0], x[1])):
        key = phrase.casefold()
        if key not in seen:
            seen.add(key)
            result.append(phrase)
        if len(result) >= limit:
            break
    return result


def _auto_subjects(prompt, limit=4):
    """Prefer JSON Builder regions; otherwise select literal plain-text phrases."""
    try:
        data = json.loads(prompt)
    except (TypeError, ValueError):
        return _plain_subject_candidates(prompt, limit) if isinstance(prompt, str) else []
    if isinstance(data, str):
        return _plain_subject_candidates(prompt, limit)
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        # Structured prompts without region captions must not target JSON keys.
        return []
    result=[]
    for item in data["items"]:
        if not isinstance(item, dict) or item.get("label", item.get("type")) not in ("character", "object"):
            continue
        caption=item.get("caption")
        if not isinstance(caption, str):
            continue
        # First short, literal phrase in the caption, excluding punctuation.
        match=re.search(r"[^\W\d_][\w'-]*(?:[ \t]+[\w'-]+){0,4}",caption, re.UNICODE)
        phrase=match.group(0) if match else ""
        if phrase and phrase.lower() not in {x.lower() for x in result} and re.search(re.escape(phrase), prompt, re.I):
            result.append(phrase)
        if len(result)==4:
            break
    return result

def _slow_token_offsets(tok, text):
    """Align the native slow Qwen byte-BPE tokens to the exact input.

    Never tokenize subjects separately: their BPE boundaries can depend on
    whitespace and neighboring text. Byte offsets also preserve tokens that
    split a Unicode code point (including Cyrillic or emoji).
    """
    ids = tok(text)["input_ids"]
    if not isinstance(ids, list) or not all(isinstance(i, int) for i in ids):
        raise ValueError("Tokenizer does not provide single-prompt input IDs")
    if len(ids) > 4096:
        raise ValueError("Attend-and-Excite preview supports up to 4096 encoder tokens")
    tokens = tok.convert_ids_to_tokens(ids)
    if not isinstance(tokens, list) or len(tokens) != len(ids):
        raise ValueError("Slow tokenizer did not return one token per input ID")
    byte_decoder = getattr(tok, "byte_decoder", None)
    literals = set(getattr(tok, "all_special_tokens", ()) or ())
    get_added_vocab = getattr(tok, "get_added_vocab", None)
    if callable(get_added_vocab):
        literals.update(get_added_vocab())
    raw = text.encode("utf-8")
    boundaries = [0]
    for char in text:
        boundaries.append(boundaries[-1] + len(char.encode("utf-8")))
    cursor = 0
    spans = []
    for token in tokens:
        if not isinstance(token, str):
            raise ValueError("Slow tokenizer returned a non-text token")
        if token in literals:
            piece = token.encode("utf-8")
        elif byte_decoder is not None:
            try:
                piece = bytes(byte_decoder[c] for c in token)
            except (KeyError, ValueError, TypeError) as e:
                raise ValueError("Slow tokenizer has an unsupported byte-BPE token") from e
        else:
            # Other slow tokenizer implementations are accepted only if their
            # individual decoded pieces reproduce the original input exactly.
            piece = tok.convert_tokens_to_string([token]).encode("utf-8")
        if not piece or not raw.startswith(piece, cursor):
            raise ValueError("Slow tokenizer token alignment failed; refusing unverified subject positions")
        end = cursor + len(piece)
        spans.append((bisect_right(boundaries, cursor) - 1,
                      bisect_left(boundaries, end)))
        cursor = end
    if cursor != len(raw):
        raise ValueError("Slow tokenizer token alignment did not cover the full prompt")
    return ids, spans


def _encoder_offsets(tok, text):
    if getattr(tok, "is_fast", None) is not False:
        try:
            enc = tok(text, return_offsets_mapping=True)
            return enc["input_ids"], enc["offset_mapping"]
        except NotImplementedError:
            pass
    return _slow_token_offsets(tok, text)


def _token_targets(p, subjects, selected_phrases=None):
    engine = p.sd_model.text_processing_engine_qwen
    tok = engine.tokenizer.tokenizer
    prompts = getattr(p,"all_prompts",None) or [p.prompt]
    if not prompts or any(not isinstance(s,str) or s.strip() != prompts[0].strip() for s in prompts):
        raise ValueError("Attend-and-Excite requires identical prompts within the run")
    # Match the native MOSS encoder (it strips the prompt before tokenizing).
    prompt = prompts[0].strip() or " "
    template=engine.llama_template
    offset=template.index("{}")
    wrapped=template.format(prompt)
    ids, spans = _encoder_offsets(tok, wrapped)
    if not isinstance(ids,list) or len(ids)!=len(spans):
        raise ValueError("Tokenizer does not provide single-prompt offsets")
    content=[i for i,(l,r) in enumerate(spans) if r>l and l<offset+len(prompt) and r>offset]
    manual = [s.strip() for s in subjects.split(";") if s.strip()]
    if len(manual)>4:
        raise ValueError("Enter at most 4 exact subject phrases separated by semicolons")
    # Inspect extra automatic candidates so an overlong/repeated phrase does
    # not block a valid later subject. Manual selection remains strict.
    phrases = manual or _auto_subjects(prompt, limit=12)
    if not phrases:
        raise ValueError("No automatic subject phrases found; enter 1–4 exact phrases if needed")
    groups=[]
    selected=[]
    for phrase in phrases:
        matches=list(re.finditer(re.escape(phrase),prompt,re.I))
        # Prefer word boundaries where possible: 'cat' must not select 'catalog'.
        matches=[m for m in matches if (m.start()==0 or not (prompt[m.start()-1].isalnum() and phrase[0].isalnum()))
                 and (m.end()==len(prompt) or not (prompt[m.end()].isalnum() and phrase[-1].isalnum()))]
        group=sorted({i for m in matches for i in content
                      if spans[i][0] < offset+m.end() and spans[i][1] > offset+m.start()})
        if not group or len(group)>32:
            if manual:
                raise ValueError("Subject not found or too many matching tokens: "+phrase)
            continue
        if not manual and any(set(group)<=set(previous) for previous in groups):
            continue
        groups.append(group)
        selected.append(phrase)
        if len(groups)==4:
            break
    if len(ids)>4096 or not content:
        raise ValueError("Attend-and-Excite preview supports up to 4096 encoder tokens")
    if not groups:
        raise ValueError("No automatic subjects could be aligned to encoder tokens")
    if selected_phrases is not None:
        selected_phrases.extend(selected)
    return len(ids),content,groups


def attention_score(q,k,heads,hw,token_info):
    """Actual joint-attention mass for each subject, normalized over ALL keys.

    MOSS uses image+text self-attention, rather than a separate cross-attention.
    Score the weakest subject's smoothed spatial maximum; chunk queries and keys
    to keep diagnostic memory bounded for full-size MOSS images.
    """
    import torch
    import torch.nn.functional as F
    h,w=hw; n=h*w; length,content,groups=token_info
    if q.ndim!=3 or k.shape!=q.shape or q.shape[0]!=1 or q.shape[1]!=n+length or q.shape[-1]%heads:
        return None
    if not all(g and all(0<=i<length for i in g) for g in groups):
        return None
    d=q.shape[-1]//heads; gh=min(16,h); gw=min(16,w)
    yy=torch.linspace(0,h-1,gh,device=q.device).round().long()
    xx=torch.linspace(0,w-1,gw,device=q.device).round().long()
    positions=(yy[:,None]*w+xx[None,:]).flatten()
    qh=q[0,positions].reshape(-1,heads,d).transpose(0,1).float()
    # Keep full keys in the original dtype. Only convert limited blocks to fp32.
    kh=k[0].reshape(-1,heads,d).transpose(0,1)
    chunks=[]
    for query in qh.split(16,dim=1):
        denominator=None
        for key in kh.split(512,dim=1):
            lse=torch.logsumexp((query@key.float().transpose(-1,-2))*(d**-.5),dim=-1)
            denominator=lse if denominator is None else torch.logaddexp(denominator,lse)
        mass=[]
        for group in groups:
            keys=kh[:,[n+i for i in group]].float()
            lognum=torch.logsumexp((query@keys.transpose(-1,-2))*(d**-.5),dim=-1)
            mass.append((lognum-denominator).exp().mean(dim=0))
        chunks.append(torch.stack(mass))
    maps=torch.cat(chunks,dim=1).reshape(1,len(groups),gh,gw)
    kernel=torch.tensor([[1.,2.,1.],[2.,4.,2.],[1.,2.,1.]],device=q.device)/16
    smooth=F.conv2d(F.pad(maps,(1,1,1,1),mode="replicate"),
                    kernel.expand(len(groups),1,3,3).contiguous(),groups=len(groups))
    return float(smooth.flatten(2).amax(dim=-1).amin().item())


def _probe(model, cond, x, sigma, opts, token_info, block):
    results=[]
    options=_base_options(opts,remove_slg=True)
    tr=dict(options.get("transformer_options",{}))
    if tr.get("optimized_attention_override") is not None:
        raise ValueError("An external attention override is active")
    def capture(original,*args,**kwargs):
        info=kwargs.get("transformer_options",{})
        if info.get("block_type")=="single" and info.get("block_index")==block and len(args)>=4:
            score=attention_score(args[0],args[1],int(args[3]),x.shape[-2:],token_info)
            if score is not None and math.isfinite(score):
                results.append(score)
        clean=dict(info);clean.pop("optimized_attention_override",None)
        if "transformer_options" in kwargs:kwargs["transformer_options"]=clean
        return original(*args,**kwargs)
    tr["optimized_attention_override"]=capture
    options["transformer_options"]=tr
    prediction,_=_calc(model,cond,None,x,sigma,options)
    if len(results)!=1:
        raise ValueError("Native joint-attention layout/token count not verified")
    return results[0],prediction.detach()


def configure(p, mode, values, strength=1.15):
    """Install exactly one optional MOSS method on the actual Forge sampling patcher."""
    import torch
    report=Diagnostics(p,mode)
    setattr(p,DIAG_ATTR,report)
    unet=p.sd_model.forge_objects.unet
    model=unet.get_model_object("diffusion_model")
    from backend.args import dynamic_args
    if not (hasattr(model,"text_embedder") and hasattr(model,"video_embedder")
            and "moss" in type(model).__name__.lower() and len(getattr(model,"layers",()))==42):
        report.note(f"unsupported architecture {type(model).__name__}; native 42-block MOSS Image required")
        finish(p);return
    if (getattr(p,"init_images",None) or getattr(dynamic_args,"ref_latents",None)
            or getattr(dynamic_args,"is_referencing",False)):
        report.note("text-to-image only; reference/edit workflow detected")
        finish(p);return
    if mode in ("APG", "Simple SLG") and getattr(p, "cfg_scale", None) is not None:
        try:
            if float(p.cfg_scale) <= 1:
                report.note("CFG must be above 1; method has no negative branch at CFG 1")
                finish(p);return
        except (ValueError,TypeError):
            pass
    opt=settings(values)
    strength=_finite(strength,1.15,0,2)
    if not strength and mode not in ("Simple SLG","Standard SLG"):
        report.note("strength is zero");finish(p);return
    clone=unet.clone()
    predictor=unet.model.predictor
    start=predictor.percent_to_sigma(opt["start"]);end=predictor.percent_to_sigma(opt["end"])
    def active(sigma):
        report.count("visited")
        if getattr(dynamic_args,"ref_latents",None) or getattr(dynamic_args,"is_referencing",False):
            report.note("reference conditioning active during sampling");return False
        v=_sigma(sigma)
        if not (min(start,end)<=v<=max(start,end) and opt["start"]<opt["end"]):
            report.count("outside_window");return False
        report.count("eligible");return True

    def monitored_skip(options,layers):
        hits=[]
        def skipped(layer):
            hits.append(layer);report.count("skipped_blocks")
        return _patch_skip(options,layers,skipped),hits

    if mode=="APG":
        state={}
        @mark
        def apg(args):
            native=args["denoised"]
            try:
                if not active(args["sigma"]):return native
                scale=float(args["cond_scale"])
                if scale<=1:
                    report.note("effective CFG <= 1");return native
                c,u=args["cond_denoised"],args["uncond_denoised"]
                if u is None or c.shape!=u.shape or c.shape!=native.shape:
                    report.note("conditional/negative prediction not available or shape differs");return native
                delta=apg_delta(c,u,opt["eta"],opt["limit"],opt["momentum"],state,_sigma(args["sigma"]))
                mix=min(strength,1.0)
                out=(native.float()+mix*(scale-1)*(delta-(c.float()-u.float()))).to(native.dtype)
                if bool(torch.isfinite(out).all()):
                    report.count("applied")
                    report.compare(native,out,"final denoised vs native CFG/SLG")
                    return out
                report.note("non-finite APG correction; native output preserved")
            except Exception as e:report.note(f"APG failed: {e}")
            return native
        clone.set_model_sampler_post_cfg_function(apg)

    elif mode=="Simple SLG":
        layers=parse_layers(opt["layers"],len(model.layers))
        current={}
        measurement_attempted=False
        @mark
        def pre(m,cond,uncond,x,sigma,options):
            current.clear()
            try:
                native_controller=options.get("sampler_calc_cond_batch_function")
                base=_base_options(options,remove_slg=True)
                if not active(sigma):return m,cond,uncond,x,sigma,base
                if uncond is None:
                    report.note("effective CFG <= 1; negative pass is disabled")
                    return m,cond,uncond,x,sigma,base
                _patch_skip(base,layers) # validate collisions
                duplicate=_native_slg_equivalent(native_controller,layers,opt)
                if duplicate:
                    report.note("duplicates enabled native Forge SLG with identical layer/interval; no additional effect versus that baseline is expected")
                current.update(eligible=True,called=False,uncond=uncond,duplicate=duplicate)
                def calc(m,c,u,latent,t,opts):
                    nonlocal measurement_attempted
                    current["called"]=True
                    clean=dict(opts);clean.pop("sampler_calc_cond_batch_function",None)
                    if u is None:return _calc(m,c,u,latent,t,clean)
                    skip_opts,hits=monitored_skip(clean,layers)
                    # Equivalent to Forge's native negative-only block skipping.
                    c_out,_=_calc(m,c,None,latent,t,clean)
                    _,u_out=_calc(m,[],u,latent,t,skip_opts)
                    if not hits:
                        report.note("negative model pass did not execute the selected layer replacement")
                        return c_out,u_out
                    report.count("applied")
                    # One extra normal negative pass, solely to prove the skipped
                    # prediction's effect. Do not claim a change against native SLG.
                    if not measurement_attempted:
                        measurement_attempted=True
                        try:
                            _,vanilla_u=_calc(m,[],u,latent,t,clean)
                            report.compare(vanilla_u,u_out,"negative prediction vs no-SLG (not vs native SLG)")
                        except Exception as e:
                            report.note(f"negative diagnostic pass failed: {e}")
                    return c_out,u_out
                base["sampler_calc_cond_batch_function"]=calc
                return m,cond,uncond,x,sigma,base
            except Exception as e:
                current.clear();report.note(f"Simple SLG setup failed: {e}");return m,cond,uncond,x,sigma,options
        clone.set_model_sampler_pre_cfg_function(pre)
        @mark
        def simple_fallback(args):
            native=args["denoised"]
            if not current.get("eligible") or current.get("called"):
                return native
            try:
                # Some Forge forks do not dispatch the custom batch controller.
                # Fall back to an extra negative pass only for ordinary scalar CFG.
                opts=args["model_options"]
                scale=float(args["cond_scale"])
                if scale<=1 or opts.get("sampler_cfg_function") is not None or not _unit_conditioning(args["cond"]) or len(args["cond"])!=1:
                    report.note("batch controller not invoked; fallback requires ordinary unit-weight CFG > 1")
                    return native
                report.note("batch controller not invoked; using explicit negative-pass correction")
                clean=dict(opts);clean.pop("sampler_calc_cond_batch_function",None)
                skipped,hits=monitored_skip(clean,layers)
                _,u=_calc(args["model"],[],current["uncond"],args["input"],args["sigma"],skipped)
                original=args["uncond_denoised"]
                if not hits:
                    report.note("fallback did not execute the selected layer replacement");return native
                out=(native.float()+(1-scale)*(u.float()-original.float())).to(native.dtype)
                if out.shape==native.shape and bool(torch.isfinite(out).all()):
                    report.count("applied");report.compare(native,out,"final denoised vs unmodified CFG");return out
            except Exception as e:report.note(f"Simple SLG fallback failed: {e}")
            return native
        clone.set_model_sampler_post_cfg_function(simple_fallback)

    elif mode=="Standard SLG":
        layers=parse_layers(opt["layers"],len(model.layers))
        @mark
        def standard(args):
            native=args["denoised"]
            try:
                if not active(args["sigma"]):return native
                scale=opt["scale"]
                if scale==0:
                    report.note("SLG scale is zero");return native
                # The native result is already built using Forge's native negative
                # SLG (if enabled). Keep it; bypass that controller only for the
                # extra positive skipped pass, as in the official MOSS pipeline.
                opts=_base_options(args["model_options"],remove_slg=True)
                skipped_opts,hits=monitored_skip(opts,layers)
                c=args["cond_denoised"]
                skipped,_=_calc(args["model"],args["cond"],None,args["input"],args["sigma"],skipped_opts)
                if not hits:
                    report.note("positive model pass did not execute the selected layer replacement");return native
                if c.shape!=skipped.shape or native.shape!=c.shape:
                    report.note("SLG prediction shapes differ");return native
                if float(args["cond_scale"])<=1:
                    out=skipped.float()+scale*(c.float()-skipped.float())
                else:
                    out=native.float()+scale*(c.float()-skipped.float())
                out=out.to(native.dtype)
                if bool(torch.isfinite(out).all()):
                    report.count("applied");report.compare(native,out,"final denoised vs native CFG/SLG");return out
                report.note("non-finite SLG correction; native output preserved")
            except Exception as e:report.note(f"Standard SLG failed: {e}")
            return native
        clone.set_model_sampler_post_cfg_function(standard)

    elif mode=="Prompt Reinjection":
        previous=unet.model_options.get("model_function_wrapper")
        measured=False
        @mark
        def wrapper(fn,payload):
            nonlocal measured
            def invoke():
                return previous(fn,payload) if previous else fn(payload["input"],payload["timestep"],**payload["c"])
            try:
                x=payload["input"]
                within_window=active(payload["timestep"])
                rows=_positive_rows(payload.get("cond_or_uncond"),x.shape[0])
                weight=min(.2,opt["weight"]*strength)
            except Exception as e:
                report.note(f"reinjection setup: {e}")
                within_window=False
            if not within_window:return invoke()
            if x.ndim!=4:
                report.note("expected 4D latent");return invoke()
            if not rows:return invoke()
            if weight==0:
                report.note("reinjection weight is zero");return invoke()
            n=x.shape[-2]*x.shape[-1];state={"injections":0};handles=[]
            def text_hook(_,__,output):
                if torch.is_tensor(output) and output.ndim==3 and output.shape[0]==x.shape[0]:state["tokens"]=output.shape[1]
            def valid(o):
                return torch.is_tensor(o) and o.ndim==3 and o.shape[0]==x.shape[0] and o.shape[1]==n+state.get("tokens",-1)
            def capture(_,__,o):
                if valid(o):state["origin"]=o[rows,n:].detach().clone()
                else:report.note("early text/image token layout not verified")
            def inject(_,__,o):
                if valid(o) and "origin" in state:
                    try:
                        candidate=reinject(o[rows,n:],state["origin"],weight)
                        out=o.clone();out[rows,n:]=candidate
                        state["injections"]+=1
                        return out
                    except Exception as e:report.note(f"reinjection layer failed: {e}")
                return o
            try:
                handles.append(model.text_embedder.register_forward_hook(text_hook))
                handles.append(model.layers[1].register_forward_hook(capture))
                for i in (8,16,24,32,40):handles.append(model.layers[i].register_forward_hook(inject))
            except Exception as e:
                for h in handles:h.remove()
                report.note(f"reinjection hook install failed: {e}");return invoke()
            try:
                result=invoke()
            finally:
                for h in reversed(handles):h.remove()
            if not state["injections"]:
                report.note("no reinjection hook produced a candidate; original prediction returned")
                return result
            report.count("applied")
            # Important: compare the returned image/denoised prediction, not the
            # hidden text features. Only one extra model pass per sampling run.
            if not measured:
                measured=True
                try:
                    baseline=invoke()
                    if not (torch.is_tensor(result) and result.shape==x.shape and torch.is_tensor(baseline) and baseline.shape==x.shape):
                        report.note("model wrapper did not return a native image-shaped prediction; diagnostic not verified")
                    else:
                        report.compare(baseline[rows],result[rows],"positive image prediction vs no reinjection")
                except Exception as e:report.note(f"reinjection diagnostic pass failed: {e}")
            return result
        wrapper._fap_previous=previous
        clone.set_model_unet_function_wrapper(wrapper)

    elif mode=="Attend-and-Excite":
        try:
            selected_phrases=[]
            token_info=_token_targets(p,opt["subjects"],selected_phrases)
            source="manual" if opt["subjects"].strip() else "automatic"
            print(f"{PREFIX} Attend-and-Excite: {source} subjects: {selected_phrases}; "
                  f"resolved {len(token_info[2])} subject groups; "
                  f"encoder tokens={token_info[0]}; group sizes={[len(g) for g in token_info[2]]}", flush=True)
        except Exception as e:
            report.note(f"subject selection failed: {e}");finish(p);return
        probes=0;last=math.inf;failed=False
        @mark
        def excite(m,cond,uncond,x,sigma,options):
            nonlocal probes,last,failed
            if not active(sigma) or failed or probes>=opt["probes"]:return m,cond,uncond,x,sigma,options
            t=_sigma(sigma)
            if t>=last:return m,cond,uncond,x,sigma,options
            if x.ndim!=4 or x.shape[0]!=1 or not isinstance(cond,(list,tuple)) or len(cond)!=1 or not isinstance(cond[0],dict):
                report.note("only batch size 1 and a single conditioning are supported");return m,cond,uncond,x,sigma,options
            row=cond[0];indices=row.get("batch_indices")
            supported_indices=indices is None or (isinstance(indices,(list,tuple)) and len(indices)==1 and isinstance(indices[0],int) and indices[0]==0)
            if not _unit_conditioning(cond) or not supported_indices:
                report.note("requires a single full-image, unit-weight conditioning");return m,cond,uncond,x,sigma,options
            cross=row.get("cross_attn")
            if cross is not None and (not torch.is_tensor(cross) or cross.ndim!=3 or cross.shape[1]!=token_info[0]):
                report.note("text token count differs from the native encoder");return m,cond,uncond,x,sigma,options
            last=t;probes+=1
            try:
                import torch.nn.functional as F
                # Quantization-safe, derivative-free directional search. Probe
                # both directions, then verify a larger step in the better direction.
                rng=torch.Generator(device=x.device).manual_seed((int(getattr(p,"seed",0))+probes*1009)&0x7fffffff)
                shape=(1,x.shape[1],min(8,x.shape[-2]),min(8,x.shape[-1]))
                direction=torch.randint(0,2,shape,generator=rng,device=x.device).float()*2-1
                direction=F.interpolate(direction,size=x.shape[-2:],mode="bilinear",align_corners=False)
                direction=direction/_rms(direction)
                eps=.035*min(strength,2.)*_rms(x)
                baseline,base_prediction=_probe(m,cond,x,sigma,options,token_info,12)
                plus=(x.float()+eps*direction).to(x.dtype)
                minus=(x.float()-eps*direction).to(x.dtype)
                a,pa=_probe(m,cond,plus,sigma,options,token_info,12)
                b,pb=_probe(m,cond,minus,sigma,options,token_info,12)
                best, candidate, prediction = (a,plus,pa) if a>b else (b,minus,pb)
                sign=1 if a>b else -1
                # Avoid an unbounded noise change; verify objectively, no blind step.
                bigger=(x.float()+sign*eps*2.5*direction).to(x.dtype)
                large,pl=_probe(m,cond,bigger,sigma,options,token_info,12)
                if large>best:
                    best,candidate,prediction=large,bigger,pl
                improved=all(map(math.isfinite,(baseline,best))) and best>baseline+max(1e-9,abs(baseline)*1e-4)
                print(f"{PREFIX} Attend-and-Excite {probes}/{opt['probes']}: joint attention {baseline:.7g} -> {best:.7g}; {'candidate' if improved else 'unchanged'}",flush=True)
                if not improved:
                    report.note("no verified increase in joint attention");return m,cond,uncond,x,sigma,options
                if bool(torch.isfinite(candidate).all()) and report.compare(base_prediction,prediction,"positive image prediction vs original latent"):
                    report.count("applied")
                    return m,cond,uncond,candidate,sigma,options
                report.note("attention candidate did not change verified image prediction")
            except Exception as e:
                failed=True;report.note(f"attention refinement failed: {e}")
            return m,cond,uncond,x,sigma,options
        clone.set_model_sampler_pre_cfg_function(excite)
    else:
        report.note("unknown method");finish(p);return
    p.sd_model.forge_objects.unet=clone
    report.install(model,opt,strength,start,end)
