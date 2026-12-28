# Changelog

## v0.4.2 — LLM Promt

- Added the independent LLM Promt section in txt2img and img2img for LM Studio, Unsloth and other OpenAI-compatible servers.
- Shared system presets, independent generation controls, text and vision requests, model selection persistence, and native prompt insertion.
- Server settings and connection test in Forge Settings; Unsloth loaded-model fallback and exact model ID entry.
- Optional Forge VRAM handoff; automatic Unsloth unload enabled by default, with a compact manual unload icon when disabled.
- Retained local AI Prompt, Tagger, MOSS Guidance, JSON Builder, runtime pins and existing presets.

## v0.4.1 — MOSS Guidance Preview 5

- Added experimental native MOSS Image guidance: APG, Simple SLG, Standard SLG, Prompt Reinjection and Attend-and-Excite; retired the previous MOSS Attention mode.
- Added optional automatic text/JSON subject selection and verified slow Qwen token alignment for Attend-and-Excite.
- Report actual prediction changes, skipped blocks, and unsuccessful/ineligible guidance attempts in the console.
- Focus and scroll to the Forge prompt after a successful JSON Builder native transfer.
- Preserve existing Soft, Strong, Adaptive and Advanced modes, model weights, runtime dependencies, and user presets.

## v0.4.0 — JSON Builder Plus

- Integrated the complete tested Preview 1–16 development series into the unified extension.
- Independent Grounding DINO Base/Tiny and Florence-2 detection, optional existing ADetailer specialists, multiscale detail search and manual region editing.
- Tagger and optional Qwen descriptions run independently on selected regions, all regions or the full scene. Region identity checks prevent stale description results from overwriting edits.
- Native MOSS JSON import/export, expanded editor, resolution presets, orientation switch and aspect-ratio lock.
- Native Gradio transfer sends prompt and resolution together; removed automatic synchronization and redundant Apply Analysis / Send Resolution buttons.
- Automatic detector dependency checks, server-side encoder discovery, compatible resolution transfer with RAP v1.1.1.
- Retained AI Prompt, Tagger Prompt, image generation enhancement, runtime pins and existing license notices.

## v0.3.0 — Unified AI Prompt and Tagger

- Three independent collapsible sections, 13 taggers and ten new system presets.
- Automatic missing Tagger dependencies, preserving existing ONNX Runtime variants.
- Set default Triton FP fusion in the private worker only, respecting explicit settings.
- Tagger attribution and original non-commercial license retained.


## v0.2.19 — Performance and usability update

- Integrated the tested v0.2.17 persistent worker: one-time engine warm-up, encoder/tokenizer cache, UTF-8 request protocol, and recovery on worker failure.
- Integrated v0.2.18 Dynamic VRAM (AIMDO) bootstrap from the pinned ComfyUI core; legacy loading remains available when initialization is unavailable.
- Release GPU weights after requests and verify the VRAM handoff, including dynamic allocations; retain encoder state between requests where safe.
- Added timing for tokenization, CLIP.load_model, token generation, GPU handoff and request round trip.
- Reduced noisy backend startup logs and suppressed the routine no-op installer result without suppressing warnings/errors or changing installation checks.
- Focus and smoothly scroll to the native Forge prompt on **Insert into Prompt** in txt2img and img2img.
- Preserve text instructions, selected system preset and generation settings on reference image upload/replacement/removal and mode changes.
- Added **Paste from Clipboard** with safe browser permission/error handling and image size limits.
- Kept pinned runtime, dependencies, generation controls and user presets unchanged.

The integrated changes were tested in the preceding local patches on Windows/Forge Neo with RTX 4070. No new model weights or dependencies are bundled.

## v0.2.16 — Initial public release

- Fixed Cyrillic and other non-ASCII input on Windows by decoding worker stdin explicitly as UTF-8.
- Added automatic runtime/dependency verification at Forge startup (`install.py`, introduced in v0.2.15).
- Unloads Forge image-generation weights when **Generate Text** starts, reducing VRAM contention (v0.2.14).
- Removed obsolete runtime/status controls from the UI; live model-loading and token progress remain visible in the Forge console.
- Added copy buttons to input and output fields.
- Added editable system prompt presets and the preset editor dialog.
- Kept the extension as a native always-visible Forge script in txt2img and img2img.
- Text enhancement and reference-image description supported with compatible Qwen3-VL generation-capable encoders.

This is the first public release. Versions prior to v0.2.16 were development/test builds.
