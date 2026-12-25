const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const source=fs.readFileSync(path.resolve(__dirname,'../javascript/fap_json_builder.js'),'utf8');
const start=source.indexOf(' let ratio=768/1360'),end=source.indexOf(' function render()',start);
assert(start>=0&&end>start);
assert.ok(!source.includes('data-auto'));
assert.ok(!source.includes('placeholder="sword, hair, kimono'));
assert.ok(source.includes("case'prompt':transferToForge('prompt')"));
const W={value:1920},H={value:1080},host={isConnected:true,dataset:{prompt:'txt2img_prompt'},getClientRects:()=>[{}]},events=[],statuses=[],timers=[];
const frames=[],scrolls=[],focuses=[],closed=[];
const element=(name)=>({isConnected:true,displayed:true,visibility:'visible',
 getClientRects(){return this.displayed?[{}]:[];},getBoundingClientRect:()=>({width:200,height:80}),
 scrollIntoView:opts=>scrolls.push([name,opts.block]),focus:opts=>focuses.push([name,opts.preventScroll])});
const field=element('txt2img textarea'),wrapper=element('txt2img wrapper'),parent=element('txt2img prompt area');
const i2iField=element('img2img textarea'),i2iWrapper=element('img2img wrapper');
wrapper.parentElement=parent; wrapper.matches=()=>false;wrapper.querySelector=()=>field;
i2iWrapper.matches=()=>false;i2iWrapper.querySelector=()=>i2iField;
const flushFrames=()=>{while(frames.length)frames.shift()();};
const fields={'[data-layout]':{value:'single'},'[data-caption]':{value:'scene'},'[data-meta]':{value:''},'[data-extra]':{value:''}};
const button={matches:s=>s==='button',click:()=>events.push(JSON.parse(host.fapJBTransfer()))};
const ctx=vm.createContext({W,H,host,root:()=>({querySelector:selector=>selector.endsWith('_transfer')?button:selector==='#txt2img_prompt'?wrapper:selector==='#img2img_prompt'?i2iWrapper:null}),tab:'txt2img',key:'fap_json_t2i',mountToken:'test',
 refToken:'ref',dim:()=>[Number(W.value),Number(H.value)],q:k=>fields[k],status:s=>statuses.push(s),render(){},
 items:[{type:'object',caption:'sword',bbox:[250,250,750,750]}],
 editorDialog:null,closeEditor(){closed.push(true);ctx.editorDialog=null;},
 requestAnimationFrame:f=>frames.push(f),getComputedStyle:el=>({visibility:el.visibility}),
 setTimeout:f=>{timers.push(f);return timers.length-1;},clearTimeout:i=>timers[i]=null});
vm.runInContext(source.slice(start,end)+';globalThis.send=transferToForge;globalThis.receipt=onTransferReceipt;',ctx);
ctx.send('prompt');assert.equal(events.length,1);const request=events[0];
assert.equal(request.width,1920);assert.equal(request.height,1080);
assert.deepEqual(request.items[0].bbox,[250,250,750,750]);
assert.throws(()=>ctx.send('prompt'),/Waiting/);
ctx.receipt(JSON.stringify({id:'stale',ok:true,width:640,height:640}));
assert.equal(W.value,1920);assert.equal(H.value,1080);
assert.equal(frames.length,0);
ctx.receipt(JSON.stringify({id:request.id,ok:true,width:1920,height:1080}));
assert.match(statuses.at(-1),/JSON \+ resolution sent: 1920 × 1080/);
assert.equal(scrolls.length,0);flushFrames();
assert.deepEqual(scrolls,[['txt2img textarea','start']]);
assert.deepEqual(focuses,[['txt2img textarea',true]]);
ctx.receipt(JSON.stringify({id:request.id,ok:true,width:1920,height:1080}));
assert.equal(frames.length,0);
ctx.send('get');W.value=1024;
ctx.receipt(JSON.stringify({id:events.at(-1).id,ok:true,width:640,height:640}));
assert.equal(W.value,1024);assert.equal(H.value,1080);
ctx.send('get');ctx.receipt(JSON.stringify({id:events.at(-1).id,ok:true,width:640,height:640}));
assert.equal(W.value,640);assert.equal(H.value,640);
ctx.send('send');ctx.receipt(JSON.stringify({id:events.at(-1).id,ok:false,error:'test failure'}));
assert.match(statuses.at(-1),/test failure/);
assert.equal(frames.length,0);
ctx.send('prompt');timers.at(-1)();assert.match(statuses.at(-1),/timed out/);
ctx.receipt(JSON.stringify({id:events.at(-1).id,ok:true,width:640,height:640}));
assert.equal(frames.length,0);
ctx.send('prompt');assert.equal(events.length,6);
// A hidden native prompt (e.g. Prompt All-in-One) must not be focused.
field.displayed=false;wrapper.displayed=false;
ctx.receipt(JSON.stringify({id:events.at(-1).id,ok:true,width:640,height:640}));
flushFrames();assert.deepEqual(scrolls.at(-1),['txt2img prompt area','start']);
assert.equal(focuses.length,1);
// Expanded editor closes only after successful JSON transfer; target img2img.
ctx.tab='img2img';ctx.key='fap_json_i2i';host.dataset.prompt='img2img_prompt';
ctx.editorDialog={open:true};
ctx.send('prompt');ctx.receipt(JSON.stringify({id:events.at(-1).id,ok:false,error:'test failure'}));
assert.equal(closed.length,0);assert.equal(frames.length,0);
ctx.send('prompt');ctx.receipt(JSON.stringify({id:events.at(-1).id,ok:true,width:640,height:640}));
assert.equal(closed.length,1);flushFrames();
assert.deepEqual(scrolls.at(-1),['img2img textarea','start']);
assert.deepEqual(focuses.at(-1),['img2img textarea',true]);
// Switching tabs while the request runs must not jump to the hidden prompt.
ctx.send('prompt');ctx.receipt(JSON.stringify({id:events.at(-1).id,ok:true,width:640,height:640}));
host.getClientRects=()=>[];flushFrames();assert.equal(scrolls.length,3);
host.getClientRects=()=>[{}];
// Resolution-only success and ordinary updates never trigger navigation.
ctx.send('send');ctx.receipt(JSON.stringify({id:events.at(-1).id,ok:true,width:640,height:640}));
flushFrames();assert.equal(scrolls.length,3);
console.log('PASS: native transfer, matching receipts, prompt focus/scroll in both tabs, hidden prompt fallback, expanded editor, no navigation on read/size-only/failure/timeout');
