# JSON Builder Plus (MOSS) — v0.4.0

JSON Builder is a local, manually editable composition tool. The target model receives structured MOSS JSON, not actual image layers or a reconstruction of the reference. All operations run in Forge without launching a separate ComfyUI server.

## Workflow

1. Open **AI Prompt → JSON Builder Plus** in txt2img or img2img. Upload or paste a reference image.
2. Select **Precision Base (DINO)** or **Precision Tiny (DINO)** for open-vocabulary detection, or a Florence-2 alternative. **Search objects** optionally restricts DINO searches to comma-separated English names. A blank field uses general queries. Enable **Search small details** for tiled detail search. **Keep existing regions** appends non-duplicate detections rather than replacing your layout.
3. Optionally enable **ADetailer** with Person, Face and/or Hands. Set Object detector to Disabled to use ADetailer alone. Click **Detect Objects**. Object finding is separate from captions.
4. Edit the region list, name, type, caption or coordinates. Use **Draw** to drag a new region, **+ Item** to add a box, and Duplicate, Delete, Undo or Redo. **Expand** opens the same live editor in a larger dialog. The original reference remains the source for exact image crops.
5. In **Tagger - region tags**, choose a tagger and threshold. **Tag Selected**, **Tag All** and **Tag Scene** analyze the selected crop, all crops or whole image separately. **Write tags to caption** optionally writes them into the generation captions. In **Qwen - optional descriptions**, choose an encoder and its Load mode. Refresh finds available .safetensors files in the configured text encoder directory. **Describe Selected**, **Describe All** or **Describe Scene** writes descriptions without changing region geometry. **Use existing region tags** uses already generated tags as context; it does not run Tagger.
6. Set the target resolution using the presets (landscape, portrait and square), manual W/H, orientation swap, Lock AR, From Reference or From Forge. Reference loading adopts its original size. The canvas stretches to the selected aspect ratio; region coordinates remain proportional. Changing dimensions does not change Forge until you explicitly send the prompt.
7. Click **Send to Prompt** to transfer MOSS JSON and resolution together to the corresponding Forge tab, using the native Gradio event. The status shows the received resolution, including any adjustment to Forge's limits. **Save JSON** includes the target resolution; **Load JSON** and **Load from Prompt** restore a composition. **From Prompt** can also plan a layout from a written idea without a reference.

## Models and dependencies

- DINO: IDEA-Research/grounding-dino-base and IDEA-Research/grounding-dino-tiny; Florence-2: microsoft/Florence-2-base-ft and microsoft/Florence-2-large-ft. Supported weights download on first use to Forge's models/ai_prompt/detectors cache. The existing Florence path uses the model's custom Transformers code. Check each model's license and compatibility.
- The startup installer verifies missing libraries for the text worker, Tagger and detectors. It does not replace Forge's PyTorch, torchvision or GPU acceleration stack. Use a compatible Forge installation with Transformers supporting the selected detector. The detector setup checks dependencies such as timm, regex, safetensors, Pillow, numpy, scipy and Hugging Face libraries.
- Optional ADetailer reuses local person_yolov8n-seg.pt, face_yolov8n.pt and hand_yolov8n.pt and the existing ultralytics installation. It does not download these models or install an additional ADetailer stack.
- See [Tagger documentation](TAGGER_README.md) and [model installation details](MODERN_MODELS.md) for tagger weights. Qwen uses your locally selected compatible encoder.

## Compatibility and limitations

- If Forge Resolution Advanced Plus is installed, upgrade it to [v1.1.1 or later](https://github.com/dar06051990-oss/Forge-Resolution-Advanced-Plus/releases/tag/v1.1.1). Older resolution extensions may overwrite the dimensions after the native transfer. JSON Builder reports a mismatch rather than creating a synchronization loop.
- Detection and descriptions are fallible. Review boxes, names, attributes and captions manually. Detection results without Keep existing regions intentionally replace the layout; descriptions do not modify geometry. Pending stale description results are skipped if their original regions were changed.
- MOSS export includes summary, caption, label, bbox and optional text using absolute centered yxyx coordinates. Internal IDs, raw region tags and separate editor object names are not part of the ordinary MOSS JSON format.
- This release consolidates the local development previews. Python/JS offline regression checks cover the editor and native callback logic; full GPU inference and visual UI behavior depend on the installed Forge and model versions.
