"""One-shot Gradio-native prompt and resolution transfer for JSON Builder."""
import json
import math

# The normal Forge UI creates dimensions before scripts. If the user
# reorders these, the after_component callback finishes the deferred binding.
_pending = {}


def _context():
    try:
        from gradio.context import get_blocks_context
        context = get_blocks_context()
        if context is not None:
            return context
    except (ImportError, AttributeError):
        pass
    try:
        from gradio.context import Context
        return Context.root_block
    except (ImportError, AttributeError):
        return None


def _find(context, elem_id):
    return next((c for c in getattr(context, 'blocks', {}).values()
                 if getattr(c, 'elem_id', None) == elem_id), None)


def _number(value):
    v = float(value)
    if not math.isfinite(v):
        raise ValueError('Invalid resolution or coordinate')
    return v


def _round(value):
    # Match Math.round, including negative centralized coordinates.
    return math.floor(value + .5)


def _size(value, component):
    v = max(64, min(16384, _round(_number(value))))
    low = getattr(component, 'minimum', 64)
    high = getattr(component, 'maximum', 16384)
    step = getattr(component, 'step', 1)
    low = float(low if low is not None else 64)
    high = float(high if high is not None else 16384)
    step = float(step if step is not None else 1)
    if step <= 0 or high < low:
        raise ValueError('Invalid Forge resolution limits')
    return _round(low + max(0, min(math.floor((high-low)/step),
                                 _round((v-low)/step)))*step)


def _export(payload, w, h):
    summary = payload['summary']
    if not isinstance(summary, dict) or not isinstance(payload['items'], list):
        raise ValueError('Invalid composition')
    items = []
    for item in payload['items'][:100]:
        x, y, r, b = [max(0, min(1000, _number(v))) for v in item['bbox']]
        if r <= x or b <= y:
            raise ValueError('Invalid object coordinates')
        out = dict(label=item['type'], caption=str(item.get('caption', '')),
                   bbox=[_round(y*h/1000-h/2), _round(x*w/1000-w/2),
                         _round(b*h/1000-h/2), _round(r*w/1000-w/2)])
        if item['type'] == 'text':
            out['text'] = str(item.get('text') if item.get('text') is not None else item.get('caption', ''))
        items.append(out)
    return json.dumps(dict(summary=summary, items=items, bbox_coord_space='abs_centralized',
                           bbox_format='yxyx'), ensure_ascii=False, separators=(',', ':'))


def make_handler(width, height):
    import gradio as gr

    def transfer(raw, current_w, current_h):
        request_id = ''
        mode = ''
        try:
            payload = json.loads(raw)
            request_id = str(payload['id'])
            mode = payload['mode']
            if mode == 'get':
                w, h = _round(_number(current_w)), _round(_number(current_h))
                return gr.update(), gr.update(), gr.update(), json.dumps(
                    dict(id=request_id, mode=mode, ok=True, width=w, height=h))
            if mode not in ('send', 'prompt'):
                raise ValueError('Unknown transfer mode')
            w = _size(payload['width'], width)
            h = _size(payload['height'], height)
            prompt = _export(payload, w, h) if mode == 'prompt' else gr.update()
            return prompt, w, h, json.dumps(
                dict(id=request_id, mode=mode, ok=True, width=w, height=h,
                     adjusted=(w != payload['width'] or h != payload['height'])))
        except Exception as exc:
            return gr.update(), gr.update(), gr.update(), json.dumps(
                dict(id=request_id, mode=mode, ok=False, error=str(exc)))

    return transfer


def _bind(context, registration):
    key, parent_prompt, button, request, receipt = registration
    tab = 'img2img' if key.endswith('_i2i') else 'txt2img'
    prompt = _find(context, parent_prompt)
    width = _find(context, tab + '_width')
    height = _find(context, tab + '_height')
    if any(c is None for c in (prompt, width, height)):
        return False
    snapshot_js = f"""(...args) => {{
        const root = typeof gradioApp === 'function' ? gradioApp() : document;
        const host = root.querySelector('#{key}_editor');
        args[0] = host && typeof host.fapJBTransfer === 'function' ? host.fapJBTransfer() : '';
        return args;
    }}"""
    button.click(make_handler(width, height), inputs=[request, width, height],
                 outputs=[prompt, width, height, receipt], _js=snapshot_js, queue=False)
    print(f'[JSON Builder] Native Gradio transfer bound for {tab}', flush=True)
    return True


def register(key, parent_prompt, button, request, receipt):
    context = _context()
    if context is None:
        print(f'[JSON Builder] Cannot find Gradio UI context for {key}', flush=True)
        return
    registration = (key, parent_prompt, button, request, receipt)
    if _bind(context, registration):
        _pending.pop(key, None)
    else:
        _pending[key] = (context, registration)


def after_component(component, **kwargs):
    # Restrict to actual target components and to their original tab context.
    name = getattr(component, 'elem_id', None)
    if name not in ('txt2img_width', 'txt2img_height', 'txt2img_prompt',
                    'img2img_width', 'img2img_height', 'img2img_prompt'):
        return
    context = _context()
    for key, (original, registration) in list(_pending.items()):
        if original is context and _bind(context, registration):
            _pending.pop(key, None)
