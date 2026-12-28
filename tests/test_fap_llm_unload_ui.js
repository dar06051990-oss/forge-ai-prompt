const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const makeNode = () => {
    const classes = new Set(["fap-llm-unload-hidden"]);
    const attrs = new Map();
    return {getAttribute: name => attrs.get(name), setAttribute: (name, value) => attrs.set(name, value),
        classList: {contains: name => classes.has(name),
        toggle: (name, force) => force ? classes.add(name) : classes.delete(name)}};
};
const nodes = {
    fap_llm_unload_llm_t2i: makeNode(),
    fap_llm_unload_llm_i2i: makeNode()
};
let callback;
const ctx = {
    opts: {fap_llm_provider: "Unsloth", fap_llm_unsloth_auto_unload: true},
    gradioApp: () => ({getElementById: id => nodes[id]}),
    onOptionsChanged: cb => {callback = cb;},
    onUiLoaded: () => {}, onUiUpdate: () => {}
};
vm.runInNewContext(fs.readFileSync(path.join(__dirname, "../javascript/fap_llm_unload.js"), "utf8"), ctx);
const hidden = () => Object.values(nodes).every(n => n.classList.contains("fap-llm-unload-hidden"));
const shown = () => Object.values(nodes).every(n => !n.classList.contains("fap-llm-unload-hidden"));
assert(hidden());
for (const node of Object.values(nodes)) {
    assert.equal(node.getAttribute("title"), "Unload model from VRAM");
    assert.equal(node.getAttribute("aria-label"), "Unload model from VRAM");
}
ctx.opts.fap_llm_unsloth_auto_unload = false; callback(); assert(shown());
ctx.opts.fap_llm_provider = "LM Studio"; callback(); assert(hidden());
ctx.opts.fap_llm_provider = "Unsloth"; callback(); assert(shown());
ctx.opts.fap_llm_unsloth_auto_unload = true; callback(); assert(hidden());
console.log("Unload visibility test passed");
