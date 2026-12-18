import traceback
"""Experimental MOSS composition editor; uses existing local vision worker."""
import json, re, base64, io, math, threading, uuid
import gradio as gr
import fap_detector
import fap_object_filter
import fap_region_analysis as regions
import fap_encoder_catalog as catalog
import fap_resolution_transfer as resolution_transfer

_SETTINGS_LOCK=threading.RLock()

SYSTEM = '''Return only a JSON object with caption (global English scene description) and items (array). Each item has type (object, character or text), caption (English visible description, preserve exact printed text), text (only for actual visible lettering), bbox [left,top,right,bottom] as integers normalized to 0..1000 relative to the entire image. Include only salient visible entities, use tight boxes. For text-only input, plan a plausible layout instead. Use text items only for actual legible lettering, never patterns, eyes, or decorative effects. Distinguish lighting from intrinsic colors and describe character gender when visually clear. No markdown or commentary.'''

def parse_layout(raw):
    raw = raw.strip()
    if raw.startswith('```'):
        raw = re.sub(r'^```(?:json)?\s*|\s*```$', '', raw)
    obj = json.loads(raw)
    if not isinstance(obj, dict) or not isinstance(obj.get('items'), list):
        raise ValueError('Expected caption and items array')
    items = []
    for item in obj['items'][:100]:
        if not isinstance(item, dict):
            continue
        raw_box = item.get('bbox')
        # Accept flat coordinates or two corner pairs, never multiple boxes.
        if isinstance(raw_box, list) and len(raw_box) == 1:
            raw_box = raw_box[0]
        if isinstance(raw_box, list) and len(raw_box) == 2 and all(isinstance(v, list) and len(v) == 2 for v in raw_box):
            raw_box = raw_box[0] + raw_box[1]
        if not isinstance(raw_box, list) or len(raw_box) != 4:
            continue
        try:
            values = [float(v) for v in raw_box]
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in values):
            continue
        b = [max(0,min(1000,v)) for v in values]
        if len(b)!=4 or b[2]<=b[0] or b[3]<=b[1]:
            continue
        if item.get('type') == 'text' and not str(item.get('text') or '').strip():
            continue
        items.append(dict(type=item['type'] if item.get('type') in ('object','character','text') else 'object', caption=str(item.get('caption','')), bbox=b, **({'text':str(item.get('text',item.get('caption','')))} if item.get('type')=='text' else {})))
    if obj['items'] and not items:
        raise ValueError('No valid bounding boxes in model output')
    return json.dumps(dict(caption=str(obj.get('caption','')),items=items),ensure_ascii=False)

def build(suffix, parent_prompt, generate, encoder_root, models, selected, loader_types, clip_default, paste_handler, paste_js, state_path):
    key='fap_json_'+suffix
    from pathlib import Path
    state=Path(state_path).with_name('json_builder_settings.json')
    try: cfg=json.loads(state.read_text(encoding='utf-8'))
    except (OSError,ValueError): cfg={}
    if not isinstance(cfg,dict): cfg={}
    chosen=cfg.get('model',selected)
    loader=cfg.get('loader',clip_default)
    from fap_tagger import MODERN_MODELS
    tag_choices=[('WD14','wd14'),('WD3','wd3'),('WD ViT v3','wd_vit_v3'),('WD EVA v3','wd_eva_v3'),('WD Conv v3','wd_conv_v3'),('DDB','ddb'),('E621','e621')]+[(v['label'],k) for k,v in MODERN_MODELS.items()]
    detector_choices=[*fap_object_filter.PRECISE_MODELS,*fap_detector.MODELS,'Disabled']
    saved_detector=cfg.get('detector',fap_object_filter.DEFAULT)
    release=generate.__globals__.get('_release_forge_models_for_text')
    # Gradio State is server-owned. Do not transport it through the custom
    # JS editor snapshot callback, which can return a stale/shifted value.
    initial_root=getattr(encoder_root,'value',None)
    read_main_config=generate.__globals__.get('_read_config')
    default_model_folder=generate.__globals__.get('_default_model_folder')
    def model_folder():
        main=read_main_config() if callable(read_main_config) else {}
        folder=(main or {}).get('encoder_root') or initial_root
        if not folder and callable(default_model_folder):
            folder=default_model_folder()
        return catalog.clean_root(folder)
    def checked_model(selection):
        folder,name,target=catalog.resolve_encoder(model_folder(),selection)
        print(f"[JSON Builder] Encoder selected: {name!r}; folder: {folder}",flush=True)
        return str(folder),name
    def generate_for_builder(*args):
        return generate(*args,raise_errors=True)
    def refresh_encoders(current):
        try:
            root=model_folder()
            choices=catalog.scan(root)
            value=catalog.retain_selection(choices,current)
            message=f"Found {len(choices)} encoder(s) in {root}"
            if value is None and choices:
                message+=". Select an encoder."
            print("[JSON Builder] "+message,flush=True)
            return gr.update(choices=choices,value=value),message
        except Exception as exc:
            return gr.update(choices=[],value=None),"Error: "+str(exc)
    def save_choice(*values):
        names=('model','loader','tagger','threshold','detector','dino_threshold','multiscale','append',
               'ad_enabled','ad_person','ad_face','ad_hand','ad_threshold','write_tags','qwen_use_tags','search_terms')
        with _SETTINGS_LOCK:
            try: stored=json.loads(state.read_text(encoding='utf-8'))
            except (OSError,ValueError): stored={}
            if not isinstance(stored,dict): stored={}
            stored.update(zip(names,values))
            state.parent.mkdir(parents=True,exist_ok=True)
            temp=state.with_suffix('.tmp')
            temp.write_text(json.dumps(stored,ensure_ascii=False),encoding='utf-8')
            temp.replace(state)

    with gr.Accordion('JSON Builder Plus', open=False):
        with gr.Row():
            with gr.Column():
                image=gr.Image(label='Reference',type='pil',height=180)
                paste=gr.Button('Past', variant='secondary', elem_id=key+'_paste')
                clipboard=gr.Textbox(visible=False)
            idea=gr.Textbox(label='Composition idea',lines=3)
        with gr.Accordion('Object detection',open=True):
            with gr.Row():
                detector=gr.Dropdown(choices=detector_choices,value=saved_detector if saved_detector in detector_choices else fap_object_filter.DEFAULT,label='Object detector',scale=3)
                dino_threshold=gr.Slider(.05,.95,step=.01,value=cfg.get('dino_threshold',.35),label='Detection threshold')
            search_terms=gr.Textbox(label='Search objects (optional, English, comma-separated)',value=cfg.get('search_terms',''),lines=1)
            with gr.Row():
                multiscale=gr.Checkbox(label='Search small details',value=cfg.get('multiscale',True))
                append=gr.Checkbox(label='Keep existing regions',value=cfg.get('append',False))
            with gr.Row():
                ad_enabled=gr.Checkbox(label='ADetailer',value=cfg.get('ad_enabled',False))
                ad_person=gr.Checkbox(label='Person',value=cfg.get('ad_person',True))
                ad_face=gr.Checkbox(label='Face',value=cfg.get('ad_face',True))
                ad_hand=gr.Checkbox(label='Hands',value=cfg.get('ad_hand',True))
            ad_threshold=gr.Slider(.05,.95,step=.01,value=cfg.get('ad_threshold',.38),label='ADetailer confidence')
            detect=gr.Button('Detect Objects', elem_id=key+'_detect',variant='primary')
        gr.HTML(f'<div id="{key}_editor" class="fap-jb" data-suffix="{suffix}" data-prompt="{parent_prompt}"></div><style>#{key}_transfer,#{key}_transfer_result {{display:none!important}}</style>')
        # Visible to Gradio for event dispatch, hidden visually by CSS.
        transfer_button=gr.Button('JSON transfer',elem_id=key+'_transfer')
        transfer_request=gr.Textbox(visible=False)
        transfer_result=gr.Textbox(elem_id=key+'_transfer_result',visible=True)
        resolution_transfer.register(key,parent_prompt,transfer_button,transfer_request,transfer_result)
        with gr.Accordion('Tagger - region tags',open=False):
            with gr.Row():
                tag_model=gr.Dropdown(choices=tag_choices,value=cfg.get('tagger','wd_eva_v3') if cfg.get('tagger','wd_eva_v3') in {k for _,k in tag_choices} else 'wd_eva_v3',label='Tagger model',scale=3)
                tag_threshold=gr.Slider(0,1,step=.01,value=cfg.get('threshold',.35),label='Threshold')
            write_tags=gr.Checkbox(label='Write tags to caption',value=cfg.get('write_tags',True))
            with gr.Row():
                tag_selected=gr.Button('Tag Selected')
                tag_all=gr.Button('Tag All')
                tag_scene=gr.Button('Tag Scene')
        with gr.Accordion('Qwen - optional descriptions',open=False):
            with gr.Row():
                model=gr.Dropdown(choices=models,value=catalog.retain_selection(models,chosen) or catalog.retain_selection(models,selected),label='Model',type='value',scale=3,elem_id=key+'_encoder')
                clip_type=gr.Dropdown(choices=loader_types,value=loader if loader in loader_types else clip_default,label='Load mode',scale=2)
                refresh_models=gr.Button('Refresh',scale=0,min_width=78)
            qwen_use_tags=gr.Checkbox(label='Use existing region tags',value=cfg.get('qwen_use_tags',True))
            instruction=gr.Textbox(label='Description instruction (optional)',lines=1)
            with gr.Row():
                desc_selected=gr.Button('Describe Selected')
                desc_all=gr.Button('Describe All')
                desc_scene=gr.Button('Describe Scene')
            plan=gr.Button('From Prompt', elem_id=key+'_plan')
        tag_status=gr.Textbox(label='Operation result',lines=2,interactive=False)
        with gr.Accordion('Analysis result', open=False):
            result=gr.Textbox(label='Analysis result',elem_id=key+'_result',visible=True,lines=3,interactive=True)
        preview=gr.Textbox(elem_id=key+'_preview',visible=True,label='Reference preview bridge')
        completion=gr.Textbox(elem_id=key+'_completion',visible=True)
        request_box=gr.Textbox(visible=False)
        refresh_models.click(refresh_encoders,inputs=[model],outputs=[model,tag_status],queue=False)
        settings=[model,clip_type,tag_model,tag_threshold,detector,dino_threshold,multiscale,append,
                  ad_enabled,ad_person,ad_face,ad_hand,ad_threshold,write_tags,qwen_use_tags,search_terms]
        for control in settings:
            control.change(save_choice,inputs=settings,outputs=[],queue=False)

        # The first argument is replaced synchronously with a snapshot of the
        # actual JS editor, including manually edited coordinates and IDs.
        snapshot_js=f"""(...args) => {{
            const root = typeof gradioApp === 'function' ? gradioApp() : document;
            const host = root.querySelector('#{key}_editor');
            args[0] = host && typeof host.fapJBRequest === 'function' ? host.fapJBRequest() : '';
            return args;
        }}"""
        def make_preview(im):
            if im is None: return ''
            w,h=im.size
            fingerprint=regions.image_fingerprint(im)
            im=im.copy(); im.thumbnail((1200,1200)); buf=io.BytesIO(); im.convert('RGB').save(buf,format='JPEG',quality=85)
            return json.dumps(dict(width=w,height=h,ref=fingerprint,url='data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()))
        def paste_reference(data, request: gr.Request):
            update, _, _ = paste_handler(data, request)
            return update
        paste.click(paste_reference,inputs=[clipboard],outputs=[image],_js=paste_js,queue=False)
        image.change(make_preview,inputs=[image],outputs=[preview],queue=False)

        def reply(packet, raw=None):
            data=json.dumps(packet,ensure_ascii=False)
            return raw if raw is not None else data,data,packet.get('status','')
        def error(exc,req=None):
            traceback.print_exc()
            message='Error: '+str(exc)
            return reply(regions.packet(req or {},'error',status=message),message)

        def run_detect(raw,im,choice,conf,terms,multi,keep,ad,p,f,h,adconf):
            req=None
            try:
                req=regions.read_request(raw,im)
                boxes,status=regions.detection_layout(im,choice,conf,terms,multi,ad,
                    [name for name,enabled in (('person',p),('face',f),('hand',h)) if enabled],adconf,release)
                layout={'caption':req['caption'],'items':boxes}
                return reply(regions.packet(req,'detect',items=boxes,append=bool(keep),status=status),
                             json.dumps(layout,ensure_ascii=False))
            except Exception as exc: return error(exc,req)

        def run_tag(raw,im,tag,threshold,write,scope):
            req=None
            try:
                req=regions.read_request(raw,im)
                return reply(regions.run_tags(req,im,tag,threshold,scope,write,release))
            except Exception as exc: return error(exc,req)

        def run_describe(raw,im,e,l,use_tags,ins,scope):
            req=None
            try:
                req=regions.read_request(raw,im)
                r,e=checked_model(e)
                return reply(regions.run_qwen(req,im,generate_for_builder,r,e,l,scope,use_tags,ins))
            except Exception as exc: return error(exc,req)

        def run_plan(raw,e,l,t):
            req=None
            try:
                req=regions.read_request(raw,require_reference=False)
                if not str(t or '').strip(): raise ValueError('Enter a composition idea.')
                r,e=checked_model(e)
                result_raw=generate_for_builder(r,e,l,t,SYSTEM,None,2048,.2,32,.9,False,'Enhance text',True)
                layout=parse_layout(result_raw)
                return reply(regions.packet(req,'layout',layout=json.loads(layout),status='Composition plan ready.'),layout)
            except Exception as exc: return error(exc,req)
        outputs=[result,completion,tag_status]
        detect.click(run_detect,inputs=[request_box,image,detector,dino_threshold,search_terms,multiscale,append,ad_enabled,ad_person,ad_face,ad_hand,ad_threshold],
                     outputs=outputs,_js=snapshot_js,queue=False)
        def tag_handler(scope):
            def callback(raw,im,t,th,write): return run_tag(raw,im,t,th,write,scope)
            return callback
        def desc_handler(scope):
            def callback(raw,im,e,l,use,ins): return run_describe(raw,im,e,l,use,ins,scope)
            return callback
        for button,scope in ((tag_selected,'selected'),(tag_all,'all'),(tag_scene,'scene')):
            button.click(tag_handler(scope),inputs=[request_box,image,tag_model,tag_threshold,write_tags],outputs=outputs,_js=snapshot_js,queue=False)
        for button,scope in ((desc_selected,'selected'),(desc_all,'all'),(desc_scene,'scene')):
            button.click(desc_handler(scope),inputs=[request_box,image,model,clip_type,qwen_use_tags,instruction],outputs=outputs,_js=snapshot_js,queue=False)
        plan.click(run_plan,inputs=[request_box,model,clip_type,idea],outputs=outputs,_js=snapshot_js,queue=False)
