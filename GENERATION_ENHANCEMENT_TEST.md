# Experimental image generation enhancement

This branch adds optional positive conditioning feature contrast to AI Prompt, independent of text generation. It uses original tensor transformations and a temporary forward hook on the model's text projection inside Forge's sampling wrapper. It does not reproduce the third-party enhancer's algorithm or its calibrated gains. Defaults are 1.15 / 1.15 (off by default). No added dependencies or global patches. Krea 2, MOSS Image and Qwen 2.1 are experimental targets; Qwen img2img/reference workflows are skipped. Other models are unchanged. CPU tensor checks are not proof of Forge/GPU compatibility.

Test a fixed seed and prompt with the option off and on. Look for the "Active" console line. Disable/remove the external Creative Prompt Enhancer before comparing. No changes to the existing text worker.


## Soft and Strong
Soft is the unchanged first test implementation. Strong alters input conditioning before text projection, emphasizing distinctive tokens and (for Krea) progressively deeper encoder taps. For single-stream architectures it uses adaptive channel energy instead. The default mode is Soft; both sliders remain 1.15. Strong is a new independent algorithm, not a reproduction of Creative Prompt Enhancer. Test identical seed/prompt with disabled, Soft and Strong. Metadata includes the mode. CPU tests include tensor contrast, positive-only batch handling and temporary hook cleanup even after an exception.


## Krea 2 Strong revision
Krea Strong now computes two native TextFusion projections. It applies independently designed smooth depth weights at the projector input, after layerwise processing, and bounds the difference from the regular projection. Soft and Strong for other architectures remain unchanged. The extra TextFusion pass may add generation time. Console confirmation includes `dual projection / tap mixing` only after the projector hook actually modifies a tensor. No original third-party curve or implementation is copied. No GPU validation yet.


## Adaptive and Advanced (Krea 2)
Adaptive rebalances 12 encoder taps according to depth and measured feature energy, with token salience controlled by Object Focus. It preserves per-sample RMS at the projector input and output. Advanced exposes the 12 taps in native tensor order (Tap 01–12), with weights 0–5, step 0.05, all initially 1.0. Strength 1.0 applies the requested raw multipliers; other Strength values interpolate/extrapolate from 1.0, with nonnegative gains. Object Focus is ignored in Advanced so manual weights are independent. Preserve Conditioning RMS is on by default and can be turned off in Advanced. Reset Layer Weights sets all to 1.0; Load Strong Profile loads the rounded existing Strong depth curve (not an exact reproduction of Strong mode, which also modifies pre-projection features and uses a different output blend). All-neutral manual weights are a no-op. If RMS preservation is on, an all-zero candidate falls back to the reference. Both new modes skip other architectures and unexpected tap counts. Settings are written to generation metadata. Soft and Strong tensor functions remain unchanged. Runtime GPU behavior remains to be tested.
