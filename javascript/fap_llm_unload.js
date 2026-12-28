/* Update the manual Unsloth unload button from Forge's applied settings.
 * It remains a native Gradio button; no private server API is called by JS. */
(() => {
    "use strict";
    const ids = ["fap_llm_unload_llm_t2i", "fap_llm_unload_llm_i2i"];
    function syncUnloadButtons() {
        // Forge's ui.js sets opts and invokes onOptionsChanged on settings apply.
        if (typeof opts === "undefined" || !opts || !("fap_llm_unsloth_auto_unload" in opts)) return;
        const show = opts.fap_llm_provider === "Unsloth" && opts.fap_llm_unsloth_auto_unload === false;
        const root = typeof gradioApp === "function" ? gradioApp() : document;
        if (!root) return;
        for (const id of ids) {
            const node = root.getElementById?.(id) || root.querySelector?.("#" + id);
            if (!node) continue;
            const button = node.querySelector?.("button") || node;
            for (const attr of ["title", "aria-label"]) {
                if (button.getAttribute(attr) !== "Unload model from VRAM") {
                    button.setAttribute(attr, "Unload model from VRAM");
                }
            }
            const hidden = node.classList.contains("fap-llm-unload-hidden");
            if (hidden === show) node.classList.toggle("fap-llm-unload-hidden", !show);
        }
    }
    if (typeof onOptionsChanged === "function") onOptionsChanged(syncUnloadButtons);
    if (typeof onUiLoaded === "function") onUiLoaded(syncUnloadButtons);
    if (typeof onUiUpdate === "function") onUiUpdate(syncUnloadButtons);
    syncUnloadButtons();
})();
