"""Experimental conditioning contrast for Forge Neo, implemented independently.

Soft transforms projected features; Strong transforms input features.
Only positive conditioning is changed. No extra models,
no new dependencies, no global torch/Forge monkey-patches.
"""
import importlib.util
import math
from pathlib import Path

DEFAULT = 1.15
PREFIX = "[Forge AI Prompt / Generation Enhancement]"
MOSS_MODES = ("APG", "Simple SLG", "Standard SLG", "Prompt Reinjection", "Attend-and-Excite")
_moss_guidance = None


def _load_moss_guidance():
    """Load the sibling module even after Forge restores the script-search path."""
    global _moss_guidance
    if _moss_guidance is not None:
        return _moss_guidance
    path = Path(__file__).resolve().with_name("fap_moss_guidance.py")
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}; extract the complete update")
    spec = importlib.util.spec_from_file_location("_fap_private_moss_guidance", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _moss_guidance = module
    print(f"{PREFIX} MOSS guidance module loaded: {path.name}", flush=True)
    return module


def _value(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return DEFAULT
    return max(0.0, min(2.0, value)) if math.isfinite(value) else DEFAULT


def _positive_rows(flags, batch):
    # Forge may group several samples per cond/uncond entry.
    if not isinstance(flags, (list, tuple)) or not flags or batch % len(flags):
        return None
    if any(flag not in (0, 1) for flag in flags):
        return None
    repeat = batch // len(flags)
    return [i for i in range(batch) if flags[i // repeat] == 0]


def enhance_features(features, strength, focus, rows):
    import torch
    if not torch.is_tensor(features) or features.ndim not in (3, 4):
        return features
    if not features.is_floating_point() or features.shape[1] < 2 or not rows or strength <= 0:
        return features
    # All reductions are per sample. No cross-batch information leakage.
    selected = features[rows]
    v = selected.float().flatten(2)
    center = v.mean(dim=1, keepdim=True)
    deviation = v - center
    token_energy = deviation.square().mean(dim=-1, keepdim=True).sqrt()
    typical = token_energy.mean(dim=1, keepdim=True).clamp_min(1e-6)
    salience = (token_energy / typical - 1).clamp(-1, 1)
    # Contrast in token features plus selective emphasis of relatively
    # distinctive tokens. Preserve the sequence centroid and bound RMS drift.
    amplified = deviation * (1.0 + 0.18 * strength + 0.22 * strength * focus * salience)
    amplified = amplified - amplified.mean(dim=1, keepdim=True)
    delta = amplified - deviation
    ref_rms = v.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-6)
    delta_rms = delta.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-6)
    limit = (0.35 * ref_rms / delta_rms).clamp(max=1)
    changed = (v + delta * limit).reshape_as(selected).to(features.dtype)
    if not bool(torch.isfinite(changed).all()):
        return features
    result = features.clone()
    result[rows] = changed
    return result


def enhance_input_features(features, strength, focus, rows, label):
    """Stronger pre-projection contrast with bounded feature and depth gains."""
    import torch
    if (not torch.is_tensor(features) or features.ndim not in (3, 4)
            or not features.is_floating_point() or not rows or strength <= 0
            or features.shape[1] < 2):
        return features
    selected = features[rows]
    x = selected.float()
    # Normalize within each sample, not across the CFG batch.
    axes = tuple(range(2, x.ndim))
    center = x.mean(dim=1, keepdim=True)
    residual = x - center
    energy = residual.square().mean(dim=axes, keepdim=True).sqrt()
    scale = energy.mean(dim=1, keepdim=True).clamp_min(1e-6)
    relative = (energy / scale).clamp(0.25, 3.0)
    # Increase the contrast of distinctive tokens before the model's learned
    # projection; unlike Soft, allow the overall feature magnitude to change.
    gain = 1.0 + strength * (0.30 + 0.38 * focus * relative)
    candidate = center + residual * gain
    if label == "Krea 2" and x.ndim == 4 and x.shape[2] > 1:
        # Krea receives several encoder-layer taps per token. Emphasize
        # deeper taps smoothly rather than using a hard-coded layer profile.
        depth = torch.linspace(0, 1, x.shape[2], device=x.device,
                               dtype=x.dtype).view(1, 1, -1, 1)
        candidate = candidate * (1.0 + strength * (0.95 * depth.square() - 0.20))
    else:
        # For single-stream projections, emphasize feature channels with
        # higher sequence energy; no assumption about channel ordering.
        energy_ch = residual.square().mean(dim=1, keepdim=True).sqrt()
        ratio = energy_ch / energy_ch.mean(dim=-1, keepdim=True).clamp_min(1e-6)
        candidate = candidate * (1.0 + 0.30 * strength * (ratio.clamp(0.25, 2.5) - 1.0))
    # Strong is deliberately more permissive than Soft, but never unbounded.
    reduce = tuple(range(1, x.ndim))
    rms = x.square().mean(dim=reduce, keepdim=True).sqrt().clamp_min(1e-6)
    delta = candidate - x
    delta_rms = delta.square().mean(dim=reduce, keepdim=True).sqrt().clamp_min(1e-6)
    bound = (1.25 * rms / delta_rms).clamp(max=1.0)
    changed = (x + delta * bound).to(features.dtype)
    if not bool(torch.isfinite(changed).all()):
        return features
    result = features.clone()
    result[rows] = changed
    return result


def reweight_krea_taps(features, strength, rows):
    """Adjust the encoder depth mixture after layerwise normalization."""
    import torch
    if (not torch.is_tensor(features) or features.ndim != 4
            or not features.is_floating_point() or features.shape[-1] < 2
            or not rows or strength <= 0):
        return features
    # Projector layout: batch, token, channel, encoder depth.
    depth = torch.linspace(0, 1, features.shape[-1], device=features.device,
                           dtype=torch.float32)
    # Smooth depth response, stronger in the later encoder representations.
    # A gentle roll-off at the very end avoids relying on one layer alone.
    profile = 0.35 + 4.1 * torch.sin(depth * (2.0 * math.pi / 3.0)).square()
    gain = (1 + strength * (profile - 1)).clamp(0.1, 8.0)
    changed = (features[rows].float() * gain).to(features.dtype)
    if not bool(torch.isfinite(changed).all()):
        return features
    result = features.clone()
    result[rows] = changed
    return result


def blend_krea_projection(reference, candidate, rows):
    import torch
    if (not torch.is_tensor(reference) or not torch.is_tensor(candidate)
            or candidate.shape != reference.shape or reference.ndim < 2 or not rows):
        return reference
    orig = reference[rows].float()
    delta = candidate[rows].float() - orig
    if not bool(torch.isfinite(delta).all()):
        return reference
    axes = tuple(range(1, orig.ndim))
    baseline = orig.square().mean(dim=axes, keepdim=True).sqrt().clamp_min(1e-6)
    drift = delta.square().mean(dim=axes, keepdim=True).sqrt().clamp_min(1e-6)
    # More permissive than Soft, but bounded even at maximum strength.
    merged = (orig + delta * (2.0 * baseline / drift).clamp(max=1.0)).to(reference.dtype)
    if not bool(torch.isfinite(merged).all()):
        return reference
    result = reference.clone()
    result[rows] = merged
    return result


def strong_profile():
    """The existing Strong depth curve, exposed as editable target weights."""
    return [round((0.35 + 4.1 * math.sin(i / 11 * (2 * math.pi / 3)) ** 2) / 0.05) * 0.05
            for i in range(12)]


def _layer_weights(values):
    if not isinstance(values, (tuple, list)) or len(values) != 12:
        return (1.0,) * 12
    result = []
    for value in values:
        try:
            value = float(value)
        except (TypeError, ValueError):
            value = 1.0
        result.append(max(0.0, min(5.0, value)) if math.isfinite(value) else 1.0)
    return tuple(result)


def _match_rms(candidate, reference):
    # One scalar per sample. Do not rescale an empty or zero candidate.
    axes = tuple(range(1, reference.ndim))
    original = reference.square().mean(dim=axes, keepdim=True).sqrt()
    current = candidate.square().mean(dim=axes, keepdim=True).sqrt()
    import torch
    return torch.where(current > 1e-8, candidate * (original / current.clamp_min(1e-8)),
                       reference)


def adaptive_taps(features, strength, focus, rows, weights=None, preserve_rms=True):
    """Rebalance the native 12-tap projector input; never modify negative rows."""
    import torch
    if (not torch.is_tensor(features) or features.ndim != 4
            or features.shape[-1] != 12 or not features.is_floating_point()
            or not rows or strength <= 0):
        return features
    x = features[rows].float()
    if weights is not None:
        values = _layer_weights(weights)
        if all(v == 1.0 for v in values):
            return features
        target = torch.tensor(values, device=x.device, dtype=x.dtype)
        # Strength 1 is exact manual weighting; 0 is the native projection.
        gain = (1 + strength * (target - 1)).clamp(0, 9)
        changed = x * gain
    else:
        # Energy-adaptive depth bias: favour intermediate/deeper features
        # without allowing a high-energy tap to dominate purely by magnitude.
        depth = torch.linspace(0, 1, 12, device=x.device, dtype=x.dtype)
        bias = 0.7 + 0.85 * torch.sin(math.pi * (0.15 + 0.75 * depth)).square()
        energy = x.square().mean(dim=(1, 2), keepdim=True).sqrt()
        relative = energy / energy.mean(dim=-1, keepdim=True).clamp_min(1e-6)
        balance = relative.clamp(0.25, 4).pow(-0.25)
        target = bias * balance
        gain = (1 + strength * (target - 1)).clamp(0.1, 3.5)
        changed = x * gain
        if focus > 0:
            token_energy = (x - x.mean(dim=1, keepdim=True)).square().mean(
                dim=(2, 3), keepdim=True).sqrt()
            salience = (token_energy / token_energy.mean(dim=1, keepdim=True).clamp_min(1e-6) - 1).clamp(-1, 1)
            changed = changed * (1 + 0.25 * strength * focus * salience).clamp(0.1, 2.0)
    if preserve_rms:
        changed = _match_rms(changed, x)
    changed = changed.to(features.dtype)
    if not bool(torch.isfinite(changed).all()):
        return features
    result = features.clone()
    result[rows] = changed
    return result


def blend_adaptive_projection(reference, candidate, rows, preserve_rms=True, manual=False):
    import torch
    if (not torch.is_tensor(reference) or not torch.is_tensor(candidate)
            or reference.shape != candidate.shape or reference.ndim < 2 or not rows):
        return reference
    original, changed = reference[rows].float(), candidate[rows].float()
    if not bool(torch.isfinite(changed).all()):
        return reference
    if not manual:
        # Limit the deviation of automatic rebalancing before final RMS match.
        axes = tuple(range(1, original.ndim))
        delta = changed - original
        rms = original.square().mean(dim=axes, keepdim=True).sqrt().clamp_min(1e-6)
        drift = delta.square().mean(dim=axes, keepdim=True).sqrt().clamp_min(1e-6)
        changed = original + delta * (0.75 * rms / drift).clamp(max=1)
    if preserve_rms:
        changed = _match_rms(changed, original)
    changed = changed.to(reference.dtype)
    if not bool(torch.isfinite(changed).all()):
        return reference
    result = reference.clone()
    result[rows] = changed
    return result


def moss_token_gains(text, strength, focus, rows):
    """Calculate bounded per-token value gains from MOSS text embeddings."""
    import torch
    if (not torch.is_tensor(text) or text.ndim != 3 or not text.is_floating_point()
            or not rows or strength <= 0 or text.shape[1] == 0):
        return None
    x = text[rows].float()
    centered = x - x.mean(dim=1, keepdim=True)
    energy = centered.square().mean(dim=-1, keepdim=True).sqrt()
    relative = energy / energy.mean(dim=1, keepdim=True).clamp_min(1e-6)
    salience = (relative - 1).clamp(-1, 2)
    # Strength sets baseline value gain; Focus shifts it towards distinctive
    # tokens. Unlike attention-logit bias, this scales the V contribution.
    gain = (1 + strength * (0.20 + 0.40 * focus * salience)).clamp(0.35, 3.0)
    return torch.nan_to_num(gain, nan=1.0, posinf=1.0, neginf=1.0)


def moss_scale_values(output, image_count, text_count, rows, gain, fused=False):
    """Modify only V for the positive rows and text span in native joint attention."""
    import torch
    if (gain is None or not torch.is_tensor(output) or output.ndim != 3
            or not output.is_floating_point() or not rows
            or image_count <= 0 or text_count <= 0
            or output.shape[1] != image_count + text_count
            or gain.shape != (len(rows), text_count, 1)
            or max(rows) >= output.shape[0]):
        return output
    if fused and output.shape[-1] % 3:
        return output
    start = (output.shape[-1] // 3) * 2 if fused else 0
    # The projection output may be shared with other hooks; keep it immutable.
    result = output.clone()
    span = result[rows, image_count:, start:]
    result[rows, image_count:, start:] = span * gain.to(device=span.device, dtype=span.dtype)
    return result


def _moss_value_projections(model):
    """Native Forge MOSS Block supports separate V or packed QKV projections."""
    projections = []
    for block in getattr(model, "layers", ()):
        proj = getattr(block, "proj", None)
        fused = bool(getattr(block, "fused_qkv", False))
        try:
            value = proj["qkv" if fused else "v"]
        except (TypeError, KeyError, IndexError, AttributeError):
            return []
        if not hasattr(value, "register_forward_hook"):
            return []
        projections.append((value, fused))
    # Reject shared projections: repeated hooks would multiply gains twice.
    if len({id(module) for module, _ in projections}) != len(projections):
        return []
    return projections


def _moss_reference_active(dynamic_args):
    return bool(getattr(dynamic_args, "ref_latents", None)) or bool(
        getattr(dynamic_args, "is_referencing", False))


def run_moss_attention(model, model_function, payload, previous, strength, focus,
                       on_active, on_skip):
    """Scope all hooks to a single native model call; leave accelerators alone."""
    from backend.args import dynamic_args
    import torch

    def invoke():
        if previous is not None:
            return previous(model_function, payload)
        return model_function(payload["input"], payload["timestep"], **payload["c"])

    latent = payload.get("input")
    if (_moss_reference_active(dynamic_args) or not torch.is_tensor(latent)
            or latent.ndim != 4):
        on_skip("reference or unsupported latent layout")
        return invoke()
    rows = _positive_rows(payload.get("cond_or_uncond"), latent.shape[0])
    if rows is None:
        on_skip("unknown conditioning batch")
        return invoke()
    if not rows:
        return invoke()
    projections = _moss_value_projections(model)
    if not projections or not hasattr(model, "video_embedder"):
        on_skip("native MOSS attention projections not found")
        return invoke()
    state = {"gain": None, "text_count": 0, "image_count": 0, "video_calls": 0}
    handles = []

    def text_hook(module, inputs, output):
        try:
            if torch.is_tensor(output) and output.ndim == 3 and output.shape[0] == latent.shape[0]:
                state["gain"] = moss_token_gains(output, strength, focus, rows)
                state["text_count"] = output.shape[1]
        except Exception as exc:
            on_skip(f"text features: {exc}")

    def video_hook(module, inputs, output):
        state["video_calls"] += 1
        if (state["video_calls"] == 1 and torch.is_tensor(output)
                and output.ndim == 3 and output.shape[0] == latent.shape[0]
                and output.shape[1] == latent.shape[-2] * latent.shape[-1]):
            state["image_count"] = output.shape[1]
        else:
            # A second video embedding could be a reference image.
            state["gain"] = None

    def value_hook(fused):
        def apply(module, inputs, output):
            try:
                if (state["video_calls"] != 1 or _moss_reference_active(dynamic_args)
                        or not torch.is_tensor(output) or output.shape[0] != latent.shape[0]):
                    return output
                changed = moss_scale_values(output, state["image_count"],
                                             state["text_count"], rows, state["gain"], fused)
                if changed is not output:
                    on_active(len(projections))
                return changed
            except Exception as exc:
                on_skip(f"V projection: {exc}")
                return output
        return apply

    try:
        handles.append(model.text_embedder.register_forward_hook(text_hook))
        handles.append(model.video_embedder.register_forward_hook(video_hook))
        for projection, fused in projections:
            handles.append(projection.register_forward_hook(value_hook(fused)))
    except Exception as exc:
        for handle in reversed(handles):
            handle.remove()
        on_skip(f"hook setup: {exc}")
        return invoke()
    try:
        return invoke()
    finally:
        for handle in reversed(handles):
            handle.remove()


def _target(model):
    from backend.args import dynamic_args
    name = type(model).__name__.lower()
    for flag, marker, attr, label in (
        ("krea2", "krea", "txtfusion", "Krea 2"),
        ("moss", "moss", "text_embedder", "MOSS Image"),
        ("qwen21", "qwenimage21", "txt_in", "Qwen 2.1"),
    ):
        module = getattr(model, attr, None)
        if module is not None and (getattr(dynamic_args, flag, False) or marker in name):
            return module, label
    # Krea's TextFusion and MOSS's text embedder are architecture-specific.
    if getattr(model, "txtfusion", None) is not None:
        return model.txtfusion, "Krea 2"
    if getattr(model, "text_embedder", None) is not None and "moss" in name:
        return model.text_embedder, "MOSS Image"
    if getattr(model, "txt_in", None) is not None and hasattr(model, "build_sequence"):
        return model.txt_in, "Qwen 2.1"
    return None, None


def _unet(p):
    return p.sd_model.forge_objects.unet


def _remove_ours(wrapper):
    while getattr(wrapper, "_fap_enhancement", False):
        wrapper = wrapper._fap_original
    return wrapper


def detach(p):
    # The optional MOSS module must never prevent cleanup of older modes.
    try:
        if _moss_guidance is not None:
            _moss_guidance.detach(p)
        elif Path(__file__).resolve().with_name("fap_moss_guidance.py").is_file():
            _load_moss_guidance().detach(p)
    except Exception as exc:
        print(f"{PREFIX} MOSS cleanup skipped: {exc}")
    try:
        unet = _unet(p)
        current = unet.model_options.get("model_function_wrapper")
        original = _remove_ours(current)
        if original is current:
            return
        clean = unet.clone()
        if original is None:
            clean.model_options.pop("model_function_wrapper", None)
        else:
            clean.set_model_unet_function_wrapper(original)
        p.sd_model.forge_objects.unet = clean
    except Exception as exc:
        print(f"{PREFIX} Cleanup skipped: {exc}")


def configure(p, enabled=False, strength=DEFAULT, focus=DEFAULT, mode="Soft",
              preserve_rms=True, layer_weights=(), moss_values=()):
    detach(p)
    if not enabled:
        return
    if mode in MOSS_MODES:
        try:
            _load_moss_guidance().configure(p, mode, moss_values, strength)
        except Exception as exc:
            print(f"{PREFIX} {mode} setup skipped: {exc}", flush=True)
            if _moss_guidance is not None:
                report = getattr(p, _moss_guidance.DIAG_ATTR, None)
                if report is not None:
                    report.note(f"hook installation failed: {exc}")
                    _moss_guidance.finish(p)
        return
    if _value(strength) == 0:
        return
    if mode == "Attention":
        print(f"{PREFIX} Old experimental Attention mode retired; unchanged.")
        return
    strength, focus = _value(strength), _value(focus)
    mode = mode if mode in ("Soft", "Strong", "Adaptive", "Advanced", "Attention") else "Soft"
    layer_weights = _layer_weights(layer_weights)
    if mode == "Advanced" and all(v == 1.0 for v in layer_weights):
        return
    preserve_rms = bool(preserve_rms) if mode == "Advanced" else True
    try:
        from backend.args import dynamic_args
        unet = _unet(p)
        model = unet.get_model_object("diffusion_model")
        target, label = _target(model)
        if target is None or not hasattr(target, "register_forward_hook"):
            print(f"{PREFIX} Unsupported model; unchanged.")
            return
        if mode in ("Adaptive", "Advanced") and label != "Krea 2":
            print(f"{PREFIX} {mode} is Krea 2 only; unchanged.")
            return
        if mode == "Attention":
            if label != "MOSS Image":
                print(f"{PREFIX} Attention is MOSS Image only; unchanged.")
                return
            if (_moss_reference_active(dynamic_args) or getattr(p, "init_images", None)
                    or not _moss_value_projections(model)):
                print(f"{PREFIX} MOSS reference/edit or unsupported native architecture; Attention skipped.")
                return
        # Do not modify image-reference tokens in Qwen edit workflows.
        if label == "Qwen 2.1" and (getattr(dynamic_args, "image_slots", None)
                                     or getattr(p, "init_images", None)):
            print(f"{PREFIX} Qwen reference/edit mode skipped in this test.")
            return
        previous = unet.model_options.get("model_function_wrapper")
        # A nested wrapper may still belong to an active external extension.
        if getattr(previous, "_is_cpe_dit_enhancer", False):
            print(f"{PREFIX} External Creative Prompt Enhancer already active; skipped.")
            return
        warned = False
        logged = False

        def wrapper(model_function, payload):
            nonlocal warned, logged
            if mode == "Attention":
                def active(blocks):
                    nonlocal logged
                    if not logged:
                        print(f"{PREFIX} Active: {label}, mode=Attention, strength={strength:.2f}, focus={focus:.2f}, text V scaling, {blocks} blocks")
                        p.extra_generation_params.update({
                            "FAP Generation Enhancement": True,
                            "FAP Enhancement Mode": mode,
                            "FAP Enhancement Strength": strength,
                            "FAP Object Focus": focus,
                            "FAP Enhancement Model": label,
                            "FAP MOSS Attention": "Text V scaling",
                            "FAP MOSS Attention Blocks": blocks,
                        })
                        logged = True
                def skip(reason):
                    nonlocal warned
                    if not warned:
                        print(f"{PREFIX} MOSS Attention skipped: {reason}")
                        warned = True
                return run_moss_attention(model, model_function, payload, previous,
                                          strength, focus, active, skip)
            flags = payload.get("cond_or_uncond")

            def hook(module, inputs, output):
                nonlocal warned, logged
                try:
                    rows = _positive_rows(flags, output.shape[0])
                    if rows is None:
                        if not warned:
                            print(f"{PREFIX} Unknown conditioning batch; left unchanged.")
                            warned = True
                        return output
                    changed = enhance_features(output, strength, focus, rows)
                    if changed is not output and not logged:
                        print(f"{PREFIX} Active: {label}, mode={mode}, strength={strength:.2f}, focus={focus:.2f}")
                        logged = True
                    return changed
                except Exception as exc:
                    if not warned:
                        print(f"{PREFIX} Skipping incompatible conditioning: {exc}")
                        warned = True
                    return output

            def pre_hook(module, args, kwargs):
                nonlocal warned, logged
                try:
                    import torch
                    key = None
                    if args and torch.is_tensor(args[0]):
                        x = args[0]
                    elif not args:
                        # Only named primary text arguments, never masks or PE.
                        key = next((k for k in ("x", "x_in", "hidden_states", "input")
                                    if torch.is_tensor(kwargs.get(k))), None)
                        if key is None:
                            return None
                        x = kwargs[key]
                    else:
                        return None
                    rows = _positive_rows(flags, x.shape[0])
                    if rows is None:
                        if not warned:
                            print(f"{PREFIX} Unknown conditioning batch; left unchanged.")
                            warned = True
                        return None
                    changed = enhance_input_features(x, strength, focus, rows, label)
                    if changed is x:
                        return None
                    if not logged:
                        print(f"{PREFIX} Active: {label}, mode={mode}, strength={strength:.2f}, focus={focus:.2f}")
                        logged = True
                    if key is None:
                        return (changed, *args[1:]), kwargs
                    return args, {**kwargs, key: changed}
                except Exception as exc:
                    if not warned:
                        print(f"{PREFIX} Skipping incompatible pre-projection conditioning: {exc}")
                        warned = True
                    return None

            def krea_dual_hook(module, args, kwargs, reference):
                nonlocal warned, logged
                try:
                    import torch
                    if not torch.is_tensor(reference):
                        return reference
                    rows = _positive_rows(flags, reference.shape[0])
                    if not rows:
                        return reference
                    projector = getattr(module, "projector", None)
                    if not hasattr(projector, "register_forward_pre_hook"):
                        if not warned:
                            print(f"{PREFIX} Krea tap projector not found; {mode} skipped.")
                            warned = True
                        return reference
                    used = False

                    def mix_hook(layer, inputs):
                        nonlocal used
                        if not inputs or not torch.is_tensor(inputs[0]):
                            return None
                        x = inputs[0]
                        if x.ndim != 4 or x.shape[0] != reference.shape[0]:
                            return None
                        if mode == "Strong":
                            changed = reweight_krea_taps(x, strength, rows)
                        else:
                            changed = adaptive_taps(
                                x, strength, focus, rows,
                                weights=layer_weights if mode == "Advanced" else None,
                                preserve_rms=preserve_rms,
                            )
                        if changed is x:
                            return None
                        used = True
                        return (changed, *inputs[1:])

                    # The regular projection has already run. Run a second
                    # pass through the native module with a temporary depth
                    # hook. Calling forward directly avoids recursion.
                    second_args, second_kwargs = args, kwargs
                    if mode == "Strong" and focus > 0:
                        if args and torch.is_tensor(args[0]):
                            second_args = (enhance_input_features(
                                args[0], strength, focus, rows, label), *args[1:])
                        elif not args:
                            key = next((k for k in ("x", "x_in", "hidden_states", "input")
                                        if torch.is_tensor(kwargs.get(k))), None)
                            if key is not None:
                                second_kwargs = {**kwargs, key: enhance_input_features(
                                    kwargs[key], strength, focus, rows, label)}
                    handle = projector.register_forward_pre_hook(mix_hook)
                    try:
                        candidate = module.forward(*second_args, **second_kwargs)
                    finally:
                        handle.remove()
                    if not used:
                        if not warned:
                            print(f"{PREFIX} Krea projector shape unsupported; {mode} skipped.")
                            warned = True
                        return reference
                    if mode == "Strong":
                        result = blend_krea_projection(reference, candidate, rows)
                        detail = "dual projection / tap mixing"
                    else:
                        result = blend_adaptive_projection(
                            reference, candidate, rows, preserve_rms, manual=mode == "Advanced",
                        )
                        detail = ("manual 12-tap mixing" if mode == "Advanced" else "adaptive layer rebalance")
                        detail += f", RMS={'on' if preserve_rms else 'off'}"
                    if result is not reference and not logged:
                        print(f"{PREFIX} Active: {label}, mode={mode}, strength={strength:.2f}, focus={focus:.2f}, {detail}")
                        if mode == "Advanced":
                            print(f"{PREFIX} Tap weights: " + " / ".join(f"{v:.2f}" for v in layer_weights))
                        logged = True
                    return result
                except Exception as exc:
                    if not warned:
                        print(f"{PREFIX} Krea dual projection skipped: {exc}")
                        warned = True
                    return reference

            if mode in ("Strong", "Adaptive", "Advanced") and label == "Krea 2":
                handle = target.register_forward_hook(krea_dual_hook, with_kwargs=True)
            elif mode == "Strong":
                handle = target.register_forward_pre_hook(pre_hook, with_kwargs=True)
            else:
                handle = target.register_forward_hook(hook)
            try:
                if previous is not None:
                    return previous(model_function, payload)
                return model_function(payload["input"], payload["timestep"], **payload["c"])
            finally:
                handle.remove()

        wrapper._fap_enhancement = True
        wrapper._fap_original = previous
        clone = unet.clone()
        clone.set_model_unet_function_wrapper(wrapper)
        p.sd_model.forge_objects.unet = clone
        if mode == "Attention":
            return  # metadata is recorded only on actual V scaling
        p.extra_generation_params.update({
            "FAP Generation Enhancement": True,
            "FAP Enhancement Mode": mode,
            "FAP Enhancement Strength": strength,
            "FAP Object Focus": focus,
            "FAP Enhancement Model": label,
        })
        if mode in ("Adaptive", "Advanced"):
            p.extra_generation_params["FAP Preserve RMS"] = preserve_rms
        if mode == "Advanced":
            p.extra_generation_params["FAP Krea Tap Weights"] = " / ".join(f"{v:.2f}" for v in layer_weights)
    except Exception as exc:
        print(f"{PREFIX} Setup skipped: {exc}")
