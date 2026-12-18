/* Exercise the actual editor controls and delegated handlers without Forge. */
const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const source=fs.readFileSync(path.resolve(__dirname,'../javascript/fap_json_builder.js'),'utf8');
const slice=(a,b)=>{const i=source.indexOf(a),j=source.indexOf(b,i);assert(i>=0&&j>i);return source.slice(i,j);};
const el=value=>({value,checked:false,matches(s){return s===this.selector;},focus(){this.focused=true;},select(){this.selected=true;}});
const W=el(768),H=el(1360),preset=el(''),lock=el(''),refButton={disabled:false};
preset.selector='[data-size-preset]';lock.selector='[data-lock]';
const map={'[data-size-preset]':preset,'[data-lock]':lock,'[data-act=ref]':refButton};
const handlers={},sent=[],status=[];
const item={id:'a',caption:'blue sword',bbox:[200,150,700,600]};
const ctx=vm.createContext({W,H,items:[item],selected:0,ratio:768/1360,refSize:null,
 clamp:(v,a,b)=>Math.max(a,Math.min(b,v)),q:s=>map[s],status:s=>status.push(s),
 host:{addEventListener:(name,fn)=>handlers[name]=fn},transferToForge:mode=>sent.push(mode)});
vm.runInContext(slice(' const presets=',' host.innerHTML=')+
 slice(' const normalizeSize=',' let editorDialog=null;')+
 'function render(){syncResolutionControls();}'+
 slice(" host.addEventListener('change'"," q('[data-file]').onchange")+
 ';globalThis.render=render;globalThis.setResolution=setResolution;',ctx);
const dims=()=>[Number(W.value),Number(H.value)];
const change=(target,value)=>{target.value=value;handlers.change({target});};
const click=a=>handlers.click({target:{dataset:{act:a}},preventDefault(){}});
assert(!source.includes('data-act="apply"'));
assert(!source.includes('data-act="send"'));
assert(!source.includes('Apply Analysis'));
ctx.render();assert.equal(refButton.disabled,true);
change(preset,'1920x1080');assert.deepEqual(dims(),[1920,1080]);
click('swap');assert.deepEqual(dims(),[1080,1920]);assert.equal(preset.value,'1080x1920');
lock.checked=true;change(lock,'on');
change(W,720);assert.deepEqual(dims(),[720,1280]);assert.equal(preset.value,'720x1280');
change(H,1600);assert.deepEqual(dims(),[900,1600]);assert.equal(preset.value,'');
change(W,16384);assert.deepEqual(dims(),[9216,16384]);
change(preset,'1024x1024');change(W,1536);assert.deepEqual(dims(),[1536,1536]);
change(preset,'3840x2160');change(H,1080);assert.deepEqual(dims(),[1920,1080]);
change(W,64);assert.deepEqual(dims(),[114,64]); // lock respects minimum on both axes
lock.checked=false;change(lock,'off');
change(H,1024);assert.deepEqual(dims(),[114,1024]);
change(W,999.7);assert.deepEqual(dims(),[1000,1024]);assert.equal(preset.value,'');
change(preset,'');assert(W.focused&&W.selected);
click('ref');assert.match(status.at(-1),/Load a reference/);
ctx.refSize=[1920,1080];ctx.render();assert.equal(refButton.disabled,false);
click('ref');assert.deepEqual(dims(),[1920,1080]);assert.equal(preset.value,'1920x1080');
click('get');assert.deepEqual(sent,['get']); // actual native transfer is unchanged
ctx.setResolution(768,768);ctx.render();assert.equal(preset.value,'768x768');
click('prompt');assert.deepEqual(sent,['get','prompt']);
assert.deepEqual(item.bbox,[200,150,700,600]);assert.equal(item.caption,'blue sword');
console.log('PASS: size toolbar, presets, swap, lock, bounded ratio, manual edit, reference, Forge dispatch and region preservation');
