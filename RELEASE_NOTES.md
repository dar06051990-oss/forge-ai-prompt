# Forge AI Prompt v0.4.1 — MOSS Guidance

This release includes the tested Preview 5 update on top of JSON Builder Plus v0.4.0.

- **MOSS Image:** experimental APG, Simple SLG, Standard SLG, Prompt Reinjection and Attend-and-Excite modes for native text-to-image workflows. Existing Soft, Strong, Adaptive and Advanced modes are retained; the earlier experimental Attention mode is retired.
- **Attend-and-Excite:** automatic subject selection from ordinary prompts and JSON Builder region captions, including verified token alignment for slow Qwen tokenizers. Manual subject phrases remain optional.
- **Diagnostics:** report measured prediction changes and skipped blocks, as well as situations where methods do not apply. Prediction differences do not establish improved image quality.
- **JSON Builder:** a successful Send to Prompt now also focuses and scrolls to the corresponding Forge prompt.
- No new runtime dependencies, model weight changes, or changes to the existing Torch/GPU stack.

Strong, Standard SLG, Prompt Reinjection and Attend-and-Excite have been exercised in user tests on MOSS. The new guidance methods remain experimental; broader checkpoint, hardware and quality results have not been independently established. APG and Simple SLG require effective CFG above 1.

The complete ZIP includes the extension and the [MOSS Guidance testing guide](README_MOSS_GUIDANCE_TEST_RU.md). Install or update the existing extension; there is no need to reapply individual previews. See [SHA256SUMS.txt](https://github.com/dar06051990-oss/forge-ai-prompt/releases/download/v0.4.1/SHA256SUMS.txt) to verify the archive.
