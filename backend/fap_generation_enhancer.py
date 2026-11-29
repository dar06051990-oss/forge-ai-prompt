"""Experimental conditioning contrast for Forge Neo, implemented independently.

Soft transforms projected features; Strong transforms input features.
Only positive conditioning is changed. No extra models,
no new dependencies, no global torch/Forge monkey-patches.
"""
import math

DEFAULT = 1.15
PREFIX = "[Forge AI Prompt / Generation Enhancement]"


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


def configure(p, enabled=False, strength=DEFAULT, focus=DEFAULT, mode="Soft"):
    detach(p)
    if not enabled or _value(strength) == 0:
        return
    strength, focus = _value(strength), _value(focus)
    mode = "Strong" if mode == "Strong" else "Soft"
    try:
        from backend.args import dynamic_args
        unet = _unet(p)
        target, label = _target(unet.get_model_object("diffusion_model"))
        if target is None or not hasattr(target, "register_forward_hook"):
            print(f"{PREFIX} Unsupported model; unchanged.")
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
                            print(f"{PREFIX} Krea tap projector not found; Strong skipped.")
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
                        changed = reweight_krea_taps(x, strength, rows)
                        if changed is x:
                            return None
                        used = True
                        return (changed, *inputs[1:])

                    # The regular projection has already run. Run a second
                    # pass through the native module with a temporary depth
                    # hook. Calling forward directly avoids recursion.
                    second_args, second_kwargs = args, kwargs
                    if focus > 0:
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
                            print(f"{PREFIX} Krea projector shape unsupported; Strong skipped.")
                            warned = True
                        return reference
                    result = blend_krea_projection(reference, candidate, rows)
                    if result is not reference and not logged:
                        print(f"{PREFIX} Active: {label}, mode=Strong, strength={strength:.2f}, focus={focus:.2f}, dual projection / tap mixing")
                        logged = True
                    return result
                except Exception as exc:
                    if not warned:
                        print(f"{PREFIX} Krea dual projection skipped: {exc}")
                        warned = True
                    return reference

            if mode == "Strong" and label == "Krea 2":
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
        p.extra_generation_params.update({
            "FAP Generation Enhancement": True,
            "FAP Enhancement Mode": mode,
            "FAP Enhancement Strength": strength,
            "FAP Object Focus": focus,
            "FAP Enhancement Model": label,
        })
    except Exception as exc:
        print(f"{PREFIX} Setup skipped: {exc}")
