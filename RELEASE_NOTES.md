# Forge AI Prompt v0.4.2 — LLM Promt

This release integrates the user-tested LLM Promt Preview 3.1 into the full extension.

- **New LLM Promt panel** in txt2img and img2img for LM Studio, Unsloth and other OpenAI-compatible APIs.
- **Text and vision:** enhance prompts, describe reference images with a vision-capable model, and insert the result into Forge.
- **Shared presets:** AI Prompt and LLM Promt use the same system presets, with independent generation settings.
- **Server settings:** model discovery, remembered model choice, exact model ID entry, connection check and Unsloth loaded-model fallback.
- **Memory management:** optional Forge model release; Unsloth unload after successful generation enabled by default. Disable auto-unload to show the compact manual eject button (⏏). LM Studio handles its own model memory.
- No new runtime dependencies or changes to the existing model weights, MOSS Guidance, JSON Builder or Tagger.

The Unsloth workflow, including automatic and manual unload, was confirmed by the user on Forge Neo for Windows. The API key must allow Unsloth model unload; automatic model switching lets the server reload the model on the next request. Other server versions and implementations may differ.

The complete ZIP includes the existing extension and updated English/Russian documentation. Existing users can update in place; there is no need to reapply the preview patches. API keys and user models are not bundled.
