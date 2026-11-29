# Experimental image generation enhancement

This branch adds optional positive conditioning feature contrast to AI Prompt, independent of text generation. It uses original tensor transformations and a temporary forward hook on the model's text projection inside Forge's sampling wrapper. It does not reproduce the third-party enhancer's algorithm or its calibrated gains. Defaults are 1.15 / 1.15 (off by default). No added dependencies or global patches. Krea 2, MOSS Image and Qwen 2.1 are experimental targets; Qwen img2img/reference workflows are skipped. Other models are unchanged. CPU tensor checks are not proof of Forge/GPU compatibility.

Test a fixed seed and prompt with the option off and on. Look for the "Active" console line. Disable/remove the external Creative Prompt Enhancer before comparing. No changes to the existing text worker.


## Soft and Strong
Soft is the unchanged first test implementation. Strong alters input conditioning before text projection, emphasizing distinctive tokens and (for Krea) progressively deeper encoder taps. For single-stream architectures it uses adaptive channel energy instead. The default mode is Soft; both sliders remain 1.15. Strong is a new independent algorithm, not a reproduction of Creative Prompt Enhancer. Test identical seed/prompt with disabled, Soft and Strong. Metadata includes the mode. CPU tests include tensor contrast, positive-only batch handling and temporary hook cleanup even after an exception.


## Krea 2 Strong revision
Krea Strong now computes two native TextFusion projections. It applies independently designed smooth depth weights at the projector input, after layerwise processing, and bounds the difference from the regular projection. Soft and Strong for other architectures remain unchanged. The extra TextFusion pass may add generation time. Console confirmation includes `dual projection / tap mixing` only after the projector hook actually modifies a tensor. No original third-party curve or implementation is copied. No GPU validation yet.
