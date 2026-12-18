const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const source=fs.readFileSync(path.resolve(__dirname,'../javascript/fap_json_builder.js'),'utf8');
const start=source.indexOf(' let ratio=768/1360'),end=source.indexOf(' function render()',start);
assert(start>=0&&end>start);
assert.ok(!source.includes('data-auto'));
assert.ok(!source.includes('placeholder="sword, hair, kimono'));
assert.ok(source.includes("case'prompt':transferToForge('prompt')"));
const W={value:1920},H={value:1080},host={isConnected:true},events=[],statuses=[],timers=[];
const fields={'[data-layout]':{value:'single'},'[data-caption]':{value:'scene'},'[data-meta]':{value:''},'[data-extra]':{value:''}};
const button={matches:s=>s==='button',click:()=>events.push(JSON.parse(host.fapJBTransfer()))};
const ctx=vm.createContext({W,H,host,root:()=>({querySelector:selector=>selector.endsWith('_transfer')?button:null}),tab:'txt2img',key:'fap_json_t2i',mountToken:'test',
 refToken:'ref',dim:()=>[Number(W.value),Number(H.value)],q:k=>fields[k],status:s=>statuses.push(s),render(){},
 items:[{type:'object',caption:'sword',bbox:[250,250,750,750]}],
 setTimeout:f=>{timers.push(f);return timers.length-1;},clearTimeout:i=>timers[i]=null});
vm.runInContext(source.slice(start,end)+';globalThis.send=transferToForge;globalThis.receipt=onTransferReceipt;',ctx);
ctx.send('prompt');assert.equal(events.length,1);const request=events[0];
assert.equal(request.width,1920);assert.equal(request.height,1080);
assert.deepEqual(request.items[0].bbox,[250,250,750,750]);
assert.throws(()=>ctx.send('prompt'),/Waiting/);
ctx.receipt(JSON.stringify({id:'stale',ok:true,width:640,height:640}));
assert.equal(W.value,1920);assert.equal(H.value,1080);
ctx.receipt(JSON.stringify({id:request.id,ok:true,width:1920,height:1080}));
assert.match(statuses.at(-1),/JSON \+ resolution sent: 1920 × 1080/);
ctx.send('get');W.value=1024;
ctx.receipt(JSON.stringify({id:events.at(-1).id,ok:true,width:640,height:640}));
assert.equal(W.value,1024);assert.equal(H.value,1080);
ctx.send('get');ctx.receipt(JSON.stringify({id:events.at(-1).id,ok:true,width:640,height:640}));
assert.equal(W.value,640);assert.equal(H.value,640);
ctx.send('send');ctx.receipt(JSON.stringify({id:events.at(-1).id,ok:false,error:'test failure'}));
assert.match(statuses.at(-1),/test failure/);
ctx.send('prompt');timers.at(-1)();assert.match(statuses.at(-1),/timed out/);
ctx.send('prompt');assert.equal(events.length,6);
console.log('PASS: native Gradio button dispatch, normalized snapshot, receipt matching, no auto-sync, manual edit preservation, failure and timeout');
