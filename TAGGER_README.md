# Tagger Prompt

**Modern Models v0.1.8 — experimental modification, 2026-12-17.**
Original author: [abzaloff](https://github.com/abzaloff), original project: [tagger_prompt](https://github.com/abzaloff/tagger_prompt).
The original non-commercial license remains in effect. See [MODERN_MODELS.md](MODERN_MODELS.md) for changes and model-specific instructions.
`Tagger Prompt` is a small Forge extension that turns an input image into prompt tags inside the Stable Diffusion UI.

<img width="898" height="867" alt="777" src="https://github.com/user-attachments/assets/a710d8ed-4fc6-4a46-93df-d6ed0e5a930e" />

## What It Does

- Adds a `Tagger Prompt` panel to the Forge interface.
- Lets the user upload an image or paste one from the clipboard.
- Runs the selected tagger model and generates tags.
- Supports filtering unwanted tags with `Negative words`.
- Supports optional `Fooocus V2 Prompt Enhancement` with adjustable `Strength`.
- Inserts the generated tags into the active prompt field.

## Supported Taggers

- `WD14`
- `WD3` (`WD SwinV2 v3`)
- `WD ViT v3`
- `WD EVA v3`
- `WD Conv v3`
- `DeepDanbooru`
- `E621`

Modern model row: PixAI v1, Haruka Large, Camie v2, WD Canary, Anime Huge, CL v2.01a.

## Project Structure

- [scripts/tagger_prompt.py] contains the Forge/Gradio UI, settings, model auto-download logic, and the main user flow.
- [scripts/taggers_core.py] contains the ONNX-based tagger implementations.

## Model Storage

- If `tagger_prompt_models_dir` is set in Forge settings, the extension uses that directory. Legacy models must already be present there; modern models (except CL v2.01a) download missing files into their own subdirectories on first image inference.
- If it is empty, the extension uses `models/ai_prompt`.
- When the default models directory is used, the extension automatically downloads only the files required for the selected model on first use.
- If `Fooocus V2 Prompt Enhancement` is enabled, the extension also auto-downloads prompt-expansion assets on first use.

Select CL v2.01a to display manual installation instructions if any of its required files are missing. The panel links to the official gated repository and shows the exact local folder. After downloading all three files, select CL again and click Generate Tags; no restart is required.

## Prompt Controls

- `Negative words`: comma-separated words/phrases removed from generated tags.
- `Fooocus V2 Prompt Enhancement`: optional GPT-2 based prompt expansion.
- `Strength` (`0.0` to `1.0`): controls how much enhancement is applied.
  - `0.0` keeps original tagger output.
  - `1.0` applies full enhanced output.
  - Intermediate values blend original tags with added enhancement terms.

## Typical Flow

1. Open the `Tagger Prompt` accordion in Forge.
2. Upload an image or use **Past** below Negative words.
3. Select a tagger and adjust the settings.
4. Click **Generate Tags**. Only this button starts inference.
5. Click `Insert into Prompt`.

## Notes

- Legacy and most modern models use `onnxruntime`. WD Canary uses existing PyTorch/timm/safetensors. Missing dependencies are installed at Forge startup using uv or pip without dependency resolution. Existing ONNX distributions are preserved; conflicting installations are reported, not removed.
- WD-style taggers support both general and character thresholds.
- DeepDanbooru uses only the general threshold.
- `Fooocus V2 Prompt Enhancement` requires `transformers`/`torch` at runtime.
- During first enhancement run, download progress is shown in console with `[Fooocus V2]` logs, and UI status reports whether files were downloaded or loaded from cache.

## License

See [LICENSE.md](LICENSE.md).
