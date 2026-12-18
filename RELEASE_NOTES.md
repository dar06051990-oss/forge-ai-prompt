# Forge AI Prompt v0.4.0 — JSON Builder Plus

A complete integration of the Preview 1–16 development series.

- Independent object detection: Grounding DINO Base/Tiny, Florence-2, optional existing ADetailer person/face/hand filters.
- Separate Tagger and optional Qwen descriptions for selected regions, all regions, and the full scene.
- Editable regions, crops, expanded editor, undo/redo and MOSS JSON import/export.
- Compact resolution presets, orientation swap, lock, reference/Forge reads and native one-click prompt + resolution transfer.
- Automatic checks for detector dependencies and on-demand model downloads; no changes to the existing Torch/GPU stack.
- Retains AI Prompt, Tagger, generation enhancement, persistent worker and user presets.

If you use Forge Resolution Advanced Plus, update it to v1.1.1 or newer. See [JSON Builder guide](JSON_BUILDER.md). All Python and JavaScript offline regression checks passed; GPU inference was tested during the development previews on Forge Neo, not independently on every supported configuration. Review generated regions and descriptions before use.

Install or update the existing extension; no need to reapply any individual preview patches. Model weights and local settings are not included. Original license notices are retained.
