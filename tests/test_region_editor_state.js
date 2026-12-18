/* Exercise the actual editor packet handlers in Node (no DOM/browser required). */
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const vm=require('node:vm');
const source=fs.readFileSync(path.resolve(__dirname,'../javascript/fap_json_builder.js'),'utf8');
const start=source.indexOf(' function sameBox('),end=source.indexOf(' function pos(',start);
assert(start>=0&&end>start);
const fields={'[data-caption]':{value:''},'[data-scene-tags]':{value:''}};
const ctx=vm.createContext({
  items:[],selected:-1,refToken:'img1',revisionNum:1,serial:0,
  q:k=>fields[k],statusMessage:'',renders:0,
  JSON,Math,Number,String,Array,Object,Error,
});
vm.runInContext(`
const revision=()=>String(revisionNum);
const newId=()=>String(++serial);
const remember=()=>revisionNum++;
const render=()=>renders++;
const status=s=>statusMessage=s;
const ingest=(layout)=>{items=layout.items;};
const apply=()=>{};
`+source.slice(start,end)+';globalThis.applyPacket=applyPacket;',ctx);
function emit(packet){ctx.applyPacket(JSON.parse(JSON.stringify(packet)));}
const snap=()=>JSON.parse(JSON.stringify(ctx.items));
emit({id:'1',kind:'detect',ref:'img1',revision:'1',items:[{type:'object',name:'sword',caption:'sword',bbox:[100,200,600,700]},{type:'character',name:'person',caption:'person',bbox:[500,100,900,900]}]});
assert.equal(ctx.items.length,2);
assert.notEqual(ctx.items[0].id,ctx.items[1].id);
ctx.items[0].bbox=[200,200,600,700];ctx.revisionNum++;
let old=snap()[0];
emit({kind:'captions',ref:'img1',updates:[{region:old,tags:'blue, sword',caption:'blue sword'}]});
assert.equal(ctx.items[0].caption,'blue sword');
assert.equal(ctx.items[0].tags,'blue, sword');
assert.deepEqual(snap()[0].bbox,[200,200,600,700]);
assert.equal(ctx.items[1].caption,'person');
old=snap()[0];ctx.items[0].bbox=[300,200,600,700];
emit({kind:'captions',ref:'img1',updates:[{region:old,caption:'WRONG'}]});
assert.equal(ctx.items[0].caption,'blue sword');
assert.deepEqual(snap()[0].bbox,[300,200,600,700]);
old=snap()[0];
emit({kind:'captions',ref:'img1',updates:[{region:old,caption:'An electric-blue blade.'}]});
assert.equal(ctx.items[0].caption,'An electric-blue blade.');
assert.equal(ctx.items[0].tags,'blue, sword');
old=snap()[0];ctx.items[0].caption='manual caption';
emit({kind:'captions',ref:'img1',updates:[{region:old,caption:'stale caption'}]});
assert.equal(ctx.items[0].caption,'manual caption');
emit({kind:'scene',ref:'img1',update:{old_caption:'',old_tags:'',caption:'Black background',tags:'black background'}});
assert.equal(fields['[data-caption]'].value,'Black background');
assert.equal(fields['[data-scene-tags]'].value,'black background');
assert.equal(ctx.items.length,2);
emit({kind:'detect',ref:'img1',append:true,items:[{type:'object',name:'sword',bbox:[300,200,600,700]},{type:'object',name:'tattoo',caption:'tattoo',bbox:[610,400,650,450]}]});
assert.equal(ctx.items.length,3);assert.equal(ctx.items[0].caption,'manual caption');assert.equal(ctx.items[2].name,'tattoo');
emit({kind:'detect',ref:'img1',revision:'stale',items:[{type:'object',name:'wrong',bbox:[1,1,100,100]}]});
assert.equal(ctx.items.length,3);
emit({kind:'captions',ref:'different',updates:[{region:snap()[0],caption:'WRONG'}]});
assert.equal(ctx.items[0].caption,'manual caption');
emit({kind:'detect',ref:'img1',revision:String(ctx.revisionNum),items:[]});
assert.equal(ctx.items.length,3);
console.log('PASS: actual JS packet handling: detect, selected/all descriptions, scene, stale region/scene protection, append, empty detection preservation');
