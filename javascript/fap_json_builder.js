(()=>{'use strict';
const root=()=>typeof gradioApp==='function'?gradioApp():document;
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
function mount(host){
 if(host.dataset.ready)return;host.dataset.ready='1';
 const suffix=host.dataset.suffix, tab=suffix==='i2i'?'img2img':'txt2img', key='fap_json_'+suffix;
 let items=[],selected=-1,lastResult='',lastPreview='',history=[],future=[],bg='',drag=null,refToken='',revisionNum=0,drawMode=false;
 const mountToken=Date.now().toString(36)+Math.random().toString(36).slice(2), revision=()=>mountToken+':'+revisionNum;
 let serial=0;const newId=()=>mountToken+':region:'+(++serial);
 const presets=[
   ['Landscape', [['HD',1280,720],['FHD',1920,1080],['2K',2560,1440],['4K',3840,2160]]],
   ['Portrait', [['HD',720,1280],['FHD',1080,1920],['2K',1440,2560],['4K',2160,3840]]],
   ['Square', [['',512,512],['',768,768],['',1024,1024],['',1536,1536],['',2048,2048]]]
 ];
 const presetOptions='<option value="">Custom</option>'+presets.map(([group,values])=>
   `<optgroup label="${group}">${values.map(([label,w,h])=>`<option value="${w}x${h}">${label?label+' — ':''}${w} × ${h}</option>`).join('')}</optgroup>`).join('');
 host.innerHTML=`<style data-jb-resolution>
 .fap-jb .jb-resolution {display:flex;flex-wrap:wrap;align-items:center;gap:6px;max-width:100%;margin-bottom:6px;}
 .fap-jb .jb-resolution .jb-size-fields,.fap-jb .jb-resolution .jb-size-sources {display:flex;flex-wrap:wrap;align-items:center;gap:5px;max-width:100%;}
 .fap-jb .jb-resolution label {display:flex;align-items:center;gap:5px;white-space:nowrap;min-width:0;}
 .fap-jb .jb-resolution input[type=number] {width:76px;min-width:0;box-sizing:border-box;}
 .fap-jb .jb-resolution select {width:196px;max-width:100%;min-width:0;box-sizing:border-box;padding:6px 8px;color:var(--body-text-color,inherit);background:var(--input-background-fill,var(--block-background-fill,#172331));border:1px solid var(--input-border-color,var(--border-color-primary,#64748b));border-radius:var(--radius-sm,5px);font-size:inherit;min-height:32px;}
 .fap-jb .jb-resolution button {flex:0 0 auto;min-width:0;white-space:nowrap;}
 .fap-jb .jb-resolution [data-act="swap"] {width:34px;padding-inline:0;text-align:center;font-size:16px;line-height:1;}
 .fap-jb .jb-resolution button:disabled {opacity:.5;cursor:default;}
 </style><div class="jb-tools jb-resolution"><div class="jb-size-fields"><label>W <input data-w type="number" min="64" max="16384" step="1" value="768" aria-label="Width"></label><button type="button" data-act="swap" title="Swap width and height" aria-label="Swap width and height">⇄</button><label>H <input data-h type="number" min="64" max="16384" step="1" value="1360" aria-label="Height"></label><label title="Keep aspect ratio while editing width or height"><input data-lock type="checkbox"> Lock AR</label></div><select data-size-preset aria-label="Resolution preset" title="Resolution preset">${presetOptions}</select><div class="jb-size-sources"><button type="button" data-act="ref" title="Use the original reference image size">From Reference</button><button type="button" data-act="get" title="Read current Forge generation size">From Forge</button></div></div><div class="jb-tools"><button data-act="add">+ Item</button><button data-act="draw">Draw</button><button data-act="dup">Duplicate</button><button data-act="del">Delete</button><button data-act="undo">Undo</button><button data-act="redo">Redo</button><button data-act="clear">Clear</button><label><input data-bg type="checkbox" checked> Reference</label><button type="button" data-act="expand" aria-haspopup="dialog" title="Open larger editor">Expand</button></div><div class="jb-main"><div class="jb-stage"><svg viewBox="0 0 1000 1000" preserveAspectRatio="none"></svg></div><div class="jb-side"><label>Global caption<textarea data-caption rows="3"></textarea></label><details><summary>Scene tags</summary><textarea data-scene-tags rows="3"></textarea></details><label>Layout<select data-layout><option>single</option><option>multi_panel</option><option>collage</option></select></label><label>Meta<input data-meta></label><label>Extra<input data-extra></label><div data-list></div><label>Object name<input data-name></label><label>Type<select data-type><option>object</option><option>character</option><option>text</option></select></label><label>Caption<textarea data-desc rows="3"></textarea></label><details><summary>Region tags / crop</summary><textarea data-tags rows="3"></textarea><svg data-crop viewBox="0 0 1000 1000" preserveAspectRatio="none" style="display:block;max-height:160px;max-width:100%;margin:4px auto"></svg></details><label data-text-row hidden>Text<input data-text></label><div class="jb-coords">${['X1','Y1','X2','Y2'].map((x,i)=>`<label>${x}<input type="number" data-c="${i}"></label>`).join('')}</div></div></div><div class="jb-tools"><button data-act="prompt">Send to Prompt</button><button data-act="loadprompt">Load from Prompt</button><button data-act="save">Save JSON</button><button data-act="load">Load JSON</button><input data-file type="file" accept=".json,application/json" hidden></div><details><summary>JSON preview (MOSS)</summary><textarea data-json rows="7" readonly></textarea></details><div data-status role="status"></div>`;
 const q=s=>host.querySelector(s), svg=q('svg'), W=q('[data-w]'),H=q('[data-h]'), status=t=>q('[data-status]').textContent=t;
 const normalizeSize=(value,fallback)=>String(value??'').trim()!==''&&Number.isFinite(Number(value))?clamp(Math.round(Number(value)),64,16384):fallback;
 const dim=()=>[normalizeSize(W.value,768),normalizeSize(H.value,1360)];
 const presetValues=new Set(presets.flatMap(([,values])=>values.map(([,w,h])=>w+'x'+h)));
 function syncResolutionControls(){
   const value=dim().join('x');
   q('[data-size-preset]').value=presetValues.has(value)?value:'';
   q('[data-act=ref]').disabled=!refSize;
 }
 function setResolution(w,h,updateRatio=true){
   const [oldW,oldH]=dim();
   W.value=normalizeSize(w,oldW);H.value=normalizeSize(h,oldH);
   if(updateRatio)ratio=Number(W.value)/Number(H.value);
 }
 function changeResolutionField(el){
   let [w,h]=dim();
   if(q('[data-lock]').checked){
     // Bound the edited axis as well as the derived axis so a limit does
     // not silently break the locked aspect ratio. Keep the original ratio.
     if(el===W){
       w=clamp(w,Math.max(64,Math.ceil(64*ratio)),Math.min(16384,Math.floor(16384*ratio)));
       h=Math.round(w/ratio);
     }else{
       h=clamp(h,Math.max(64,Math.ceil(64/ratio)),Math.min(16384,Math.floor(16384/ratio)));
       w=Math.round(h*ratio);
     }
     setResolution(w,h,false);
   }else setResolution(w,h);
 }
 function chooseSizePreset(value){
   if(!value){W.focus();W.select();return;}
   if(presetValues.has(value))setResolution(...value.split('x').map(Number));
 }
 function swapResolution(){const [w,h]=dim();setResolution(h,w);}
 function referenceResolution(){
   if(!refSize){status('Load a reference image first.');return;}
   setResolution(...refSize);
 }
 let editorDialog=null;
 // Move the existing controls, not their data or copies. Keeping the dialog
 // inside the host also preserves the Gradio bridge and delegated handlers.
 const modalCSS=`
 .fap-jb-dialog[open] {
   position:fixed !important; inset:0 !important; margin:auto !important;
   width:min(96vw,2000px) !important; height:94vh !important;
   max-width:96vw !important; max-height:94vh !important;
   box-sizing:border-box !important; padding:14px !important;
   display:flex !important; flex-direction:column !important; gap:8px;
   background:var(--body-background-fill,var(--block-background-fill,#172331)) !important;
   color:var(--body-text-color,inherit) !important;
   border:1px solid var(--border-color-primary,#64748b) !important;
   border-radius:10px; overflow:hidden; box-shadow:0 12px 50px #0008;
 }
 .fap-jb-dialog::backdrop {background:rgba(0,0,0,.68);}
 .fap-jb-dialog .jb-tools {flex:0 0 auto; display:flex; flex-wrap:wrap; gap:6px; align-items:center;}
 .fap-jb-dialog [data-act="expand"] {margin-inline-start:auto; min-width:64px;}
 .fap-jb-dialog .jb-main {
   display:grid !important; grid-template-columns:minmax(0,1fr) minmax(330px,28%) !important;
   flex:1 1 0 !important; min-height:0 !important; min-width:0 !important; gap:12px !important;
   align-items:stretch !important; overflow:hidden;
 }
 .fap-jb-dialog .jb-stage {
   display:flex !important; align-items:center !important; justify-content:center !important;
   width:100% !important; height:100% !important; max-width:none !important;
   max-height:none !important; min-width:0 !important; min-height:0 !important;
   box-sizing:border-box; overflow:hidden; padding:4px;
 }
 .fap-jb-dialog .jb-stage svg {flex:none; max-width:none !important; max-height:none !important; touch-action:none;}
 .fap-jb-dialog .jb-side {
   width:auto !important; max-width:none !important; min-width:0 !important;
   max-height:none !important; overflow:auto !important; padding-right:6px; box-sizing:border-box;
 }
 .fap-jb-dialog [data-list] {max-height:30vh !important; overflow:auto;}
 .fap-jb-dialog .jb-side label {min-width:0;}
 .fap-jb-dialog .jb-side textarea {max-width:100%; box-sizing:border-box;}
 .fap-jb-dialog > details {flex:0 1 auto; max-height:22vh; overflow:auto;}
 .fap-jb-dialog > [data-status] {flex:0 0 auto; max-height:12vh; overflow:auto;}
 @media(max-width:850px) {
   .fap-jb-dialog[open] {overflow:auto;}
   .fap-jb-dialog .jb-main {display:flex !important; flex-direction:column; flex:none !important; overflow:visible;}
   .fap-jb-dialog .jb-stage {height:48vh !important; min-height:180px !important;}
   .fap-jb-dialog .jb-side {overflow:visible !important; padding-right:0;}
 }
 @media(max-height:500px) and (min-width:851px) {
   .fap-jb-dialog[open] {overflow:auto;}
   .fap-jb-dialog .jb-main {min-height:240px !important;}
 }
 `;
 function closeEditor(){
   const dialog=editorDialog;
   if(!dialog)return;
   editorDialog=null;
   if(dialog.open)dialog.close();
   dialog.querySelector('style[data-jb-modal]')?.remove();
   // Only the wrapper disappears; all live input and SVG nodes survive.
   host.replaceChildren(...dialog.childNodes);
   const button=q('[data-act=expand]');
   button.textContent='Expand';button.title='Open larger editor';
   button.setAttribute('aria-haspopup','dialog');
   fitCanvas();requestAnimationFrame(()=>{if(host.isConnected)fitCanvas();});
   button.focus({preventScroll:true});
 }
 function toggleEditor(){
   if(editorDialog){closeEditor();return;}
   const dialog=document.createElement('dialog');
   if(typeof dialog.showModal!=='function')throw Error('Expanded editor requires a browser with dialog support.');
   dialog.className='fap-jb-dialog';dialog.setAttribute('aria-label','JSON Builder editor');
   const style=document.createElement('style');style.dataset.jbModal='1';style.textContent=modalCSS;
   dialog.append(style,...host.childNodes);host.append(dialog);editorDialog=dialog;
   const button=q('[data-act=expand]');button.textContent='Close';button.title='Return to the normal editor (Esc)';
   button.removeAttribute('aria-haspopup');
   dialog.addEventListener('cancel',e=>{e.preventDefault();closeEditor();});
   dialog.addEventListener('close',()=>{if(editorDialog===dialog)closeEditor();});
   try{dialog.showModal();}catch(e){closeEditor();throw e;}
   button.focus({preventScroll:true});
   fitCanvas();requestAnimationFrame(()=>{if(host.isConnected)fitCanvas();});
 }
 function fitCanvas(){
   const [w,h]=dim(),ar=w/h,stage=q('.jb-stage');
   const available=Math.max(1,stage.clientWidth-8);
   const maxHeight=editorDialog?Math.max(1,stage.clientHeight-8):680;
   const sw=Math.min(available,maxHeight*ar);
   svg.style.aspectRatio=String(ar);svg.style.width=sw+'px';svg.style.height=sw/ar+'px';svg.style.minWidth='0';
   const fontSize=Math.max(20,13*1000/Math.max(1,svg.getBoundingClientRect().width));
   svg.querySelectorAll('text').forEach(t=>t.setAttribute('font-size',fontSize));
 }

 const snapshot=()=>JSON.stringify({items,selected,caption:q('[data-caption]').value,sceneTags:q('[data-scene-tags]').value});
 const remember=()=>{history.push(snapshot());if(history.length>60)history.shift();future=[];revisionNum++;};
 const restore=s=>{let o=JSON.parse(s);items=o.items;selected=o.selected;q('[data-caption]').value=o.caption;q('[data-scene-tags]').value=o.sceneTags||'';revisionNum++;render();};
 const idleSnapshot=()=>({ref:refToken,revision:revision(),selected:items[selected]?.id||'',caption:q('[data-caption]').value,scene_tags:q('[data-scene-tags]').value,items:items.map(o=>({id:o.id,name:o.name||o.type,type:o.type,caption:o.caption||'',tags:o.tags||'',bbox:[...o.bbox]}))});
 host.fapJBRequest=()=>JSON.stringify(idleSnapshot());
 let ratio=768/1360,refSize=null,transferPending=null,transferSerial=0,lastTransferReceipt='';
 host.fapJBTransfer=()=>transferPending?.raw||'';
 function transferToForge(mode){
   if(transferPending)throw Error('Waiting for the previous Forge transfer');
   const wrapper=root().querySelector('#'+key+'_transfer');
   const button=wrapper?.matches('button')?wrapper:wrapper?.querySelector('button');
   if(!button)throw Error('Native transfer button missing. Restart Forge and refresh the browser.');
   const [width,height]=dim(),id=mountToken+':send:'+(++transferSerial);
   const payload={id,mode,width,height,summary:exported().summary,
     items:items.map(o=>({type:o.type,caption:o.caption,bbox:[...o.bbox],text:o.text}))};
   const pending={id,mode,width,height,ref:refToken,raw:JSON.stringify(payload)};
   transferPending=pending;
   pending.timeout=setTimeout(()=>{
     if(transferPending===pending){
       transferPending=null;
       status('Forge transfer timed out. Check the console for Native Gradio transfer bound.');
     }
   },15000);
   status(mode==='get'?'Reading Forge resolution...':'Sending to Forge...');
   // This invokes a real Gradio event, not synthetic slider input events.
   try{button.click();}catch(err){clearTimeout(pending.timeout);transferPending=null;throw err;}
 }
 function scrollToForgePrompt(){
   // The successful native transfer has already updated the prompt. Leave the
   // modal before focusing/scrolling, otherwise the page behind it is inert.
   if(editorDialog)closeEditor();
   const serial=transferSerial;
   const visible=el=>{
     if(!el?.isConnected||!el.getClientRects().length)return false;
     const rect=el.getBoundingClientRect();
     return rect.width>0&&rect.height>0&&getComputedStyle(el).visibility!=='hidden';
   };
   requestAnimationFrame(()=>requestAnimationFrame(()=>{
     // Never jump to an inactive tab or act on an older transfer.
     if(!host.isConnected||!host.getClientRects().length||transferSerial!==serial)return;
     const prompt=root().querySelector('#'+(host.dataset.prompt||tab+'_prompt'));
     if(!prompt)return;
     const field=prompt.matches('textarea')?prompt:prompt.querySelector('textarea');
     // Prompt All-in-One may hide the native input. Scroll to its visible
     // containing prompt area instead of focusing an invisible control.
     let anchor=visible(field)?field:prompt;
     while(anchor&&!visible(anchor))anchor=anchor.parentElement;
     if(!anchor)return;
     if(anchor===field){
       try{field.focus({preventScroll:true});}catch{field.focus();}
     }
     anchor.scrollIntoView({behavior:'smooth',block:'start',inline:'nearest'});
   }));
 }
 function onTransferReceipt(raw){
   if(!raw||raw===lastTransferReceipt)return;
   lastTransferReceipt=raw;
   let result;try{result=JSON.parse(raw);}catch{return;}
   const pending=transferPending;
   if(!pending||result.id!==pending.id)return;
   clearTimeout(pending.timeout);transferPending=null;
   if(!result.ok){status('Forge transfer failed: '+(result.error||'Unknown error'));return;}
   const d=[Number(result.width),Number(result.height)];
   if(d.some(v=>!Number.isFinite(v)||v<64)) {status('Invalid resolution returned by Forge');return;}
   // Do not overwrite any new reference or manual size edited while waiting.
   if(refToken===pending.ref&&dim()[0]===pending.width&&dim()[1]===pending.height){
     [W.value,H.value]=d;ratio=d[0]/d[1];render();
   }
   const size=d.join(' × ');
   status((pending.mode==='get'?'Resolution read: ':pending.mode==='prompt'?'JSON + resolution sent: ':'Resolution sent: ')+size+(result.adjusted?' (adjusted to Forge limits)':''));
   if(pending.mode==='prompt')scrollToForgePrompt();
   // Diagnostic only. Another Forge extension may overwrite the output.
   // Do not write to sliders or launch any background synchronization.
   if(pending.mode!=='get'){
     const serial=transferSerial;
     setTimeout(()=>{
       if(!host.isConnected||transferSerial!==serial)return;
       const fields=['width','height'].map(n=>{
         const box=root().querySelector('#'+tab+'_'+n);
         return box?.querySelector('input[type=number]')||box?.querySelector('input[type=range]');
       });
       if(fields.every(Boolean)&&fields.some((el,i)=>Number(el.value)!==d[i])){
         const actual=fields.map(el=>el.value).join(' × ');
         status('Forge returned '+size+'; UI now shows '+actual+'. Check other resolution extensions.');
         console.warn('[JSON Builder] Native transfer returned',size,'but visible Forge controls show',actual);
       }
     },600);
   }
 }
 function exported(){let [w,h]=dim();let summary={canvas:q('[data-layout]').value,caption:q('[data-caption]').value};let meta=q('[data-meta]').value.split(',').map(s=>s.trim()).filter(Boolean),extra=q('[data-extra]').value;if(meta.length)summary.meta=meta;if(extra)summary.extra=extra;return {summary,items:items.map(o=>{let [x,y,r,b]=o.bbox;let item={label:o.type,caption:o.caption,bbox:[Math.round(y*h/1000-h/2),Math.round(x*w/1000-w/2),Math.round(b*h/1000-h/2),Math.round(r*w/1000-w/2)]};if(o.type==='text')item.text=o.text??o.caption;return item;}),bbox_coord_space:'abs_centralized',bbox_format:'yxyx'};}
 function render(){syncResolutionControls();let [w,h]=dim();fitCanvas();svg.style.backgroundSize='100% 100%';svg.style.backgroundPosition='center';svg.style.backgroundImage=bg&&q('[data-bg]').checked?`url(${bg})`:'';svg.replaceChildren();let ns='http://www.w3.org/2000/svg';const node=(tag,attrs)=>{let n=document.createElementNS(ns,tag);for(let [k,v] of Object.entries(attrs))n.setAttribute(k,v);return n;};
 items.forEach((o,i)=>{let [x,y,r,b]=o.bbox,c={object:'#60a5fa',character:'#f472b6',text:'#facc15'}[o.type]||'#60a5fa';let rect=node('rect',{x,y,width:r-x,height:b-y,fill:c,'fill-opacity':'.19',stroke:c,'stroke-width':i===selected?5:2,'data-i':i});svg.append(rect);let t=node('text',{x:x+8,y:y+25,fill:c,'font-size':Math.max(20, 13*1000/Math.max(1,svg.getBoundingClientRect().width)), 'font-weight':600, 'paint-order':'stroke',stroke:'#101827','stroke-width':3,'pointer-events':'none'});t.textContent=`${i+1}. ${o.name||o.type}`;svg.append(t);if(i===selected)svg.append(node('rect',{x:r-13,y:b-13,width:26,height:26,fill:c,'data-i':i,'data-resize':'1'}));});
 let list=q('[data-list]');list.replaceChildren();items.forEach((o,i)=>{let b=document.createElement('button');b.textContent=(i+1)+'. '+(o.name||o.caption||o.type);b.title=o.caption;b.className=i===selected?'jb-selected':'';b.onclick=()=>{selected=i;render();};list.append(b);});let o=items[selected];q('[data-type]').value=o?.type||'object';q('[data-name]').value=o?.name||'';q('[data-desc]').value=o?.caption||'';q('[data-tags]').value=o?.tags||'';q('[data-text-row]').hidden=o?.type!=='text';q('[data-text]').value=o?.text??o?.caption??'';host.querySelectorAll('[data-c]').forEach((el,i)=>{el.value=o?Math.round(o.bbox[i]*(i%2?h:w)/1000):'';el.disabled=!o;});let crop=q('[data-crop]');crop.replaceChildren();if(bg&&o&&refSize){let [x,y,r,b]=o.bbox,ar2=((r-x)*refSize[0])/((b-y)*refSize[1]);crop.setAttribute('viewBox',`${x} ${y} ${r-x} ${b-y}`);crop.style.width=Math.min(240,150*ar2)+'px';crop.style.height=Math.min(150,240/ar2)+'px';crop.append(node('image',{href:bg,x:0,y:0,width:1000,height:1000,preserveAspectRatio:'none'}));}q('[data-json]').value=JSON.stringify(exported(),null,2);}
 function ingest(obj,normalized){let [w,h]=dim();if(!Array.isArray(obj.items))throw Error('Missing items');let next=obj.items.slice(0,100).map(o=>{if(!Array.isArray(o.bbox)||o.bbox.length!==4)throw Error('Invalid bbox');let raw=o.bbox;if(obj.bbox_coord_space==='abs_centralized'){if(obj.bbox_format==='yxyx')raw=[raw[1],raw[0],raw[3],raw[2]];raw=raw.map((v,i)=>Number(v)+(i%2?h:w)/2);normalized=false;}let b=raw.map((v,i)=>clamp(Number(v)*(normalized?1:1000/(i%2?h:w)),0,1000));if(b.some(v=>!Number.isFinite(v))||b[2]<=b[0]||b[3]<=b[1])throw Error('Invalid coordinates');return {id:newId(),type:['object','character','text'].includes(o.label||o.type)?(o.label||o.type):'object',name:String(o.name||o.caption||o.label||o.type||'object').slice(0,200),caption:String(o.caption||''),tags:String(o.tags||''),text:o.text,bbox:b};});remember();items=next;selected=items.length?0:-1;q('[data-caption]').value=obj.caption??obj.summary?.caption??'';q('[data-scene-tags]').value='';if(obj.summary){q('[data-layout]').value=obj.summary.canvas||obj.summary.type||'single';q('[data-meta]').value=Array.isArray(obj.summary.meta)?obj.summary.meta.join(', '):obj.summary.meta||'';q('[data-extra]').value=obj.summary.extra||'';}render();}
 const bridge=n=>root().querySelector(`#${key}_${n} textarea, #${key}_${n} input`);
 function apply(raw){try{const obj=JSON.parse(raw);if(!Array.isArray(obj.items))throw Error('This result only updates descriptions; it is applied automatically to matching regions.');ingest(obj,true);status('Analysis applied');}catch(e){status('Cannot apply: '+e.message);}}
 function sameBox(a,b){return Array.isArray(a)&&Array.isArray(b)&&a.length===4&&b.length===4&&a.every((v,i)=>Math.abs(v-b[i])<0.00001);}
 function iou(a,b){let w=Math.max(0,Math.min(a[2],b[2])-Math.max(a[0],b[0])),h=Math.max(0,Math.min(a[3],b[3])-Math.max(a[1],b[1])),inter=w*h;return inter/Math.max(1e-8,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter);}
 function validDetected(o){if(!o||!Array.isArray(o.bbox)||o.bbox.length!==4)return null;let b=o.bbox.map(Number);if(b.some(x=>!Number.isFinite(x)||x<0||x>1000)||b[2]<=b[0]||b[3]<=b[1])return null;return {id:newId(),type:['character','object','text'].includes(o.type)?o.type:'object',name:String(o.name||o.caption||o.type||'object').slice(0,200),caption:String(o.caption||o.name||''),tags:'',bbox:b};}
 function applyPacket(p){
   if(!p||typeof p!=='object')throw Error('Invalid analysis response');
   if(!p.kind){let v=p.result;if(typeof v==='string'&&v.trim().startsWith('{'))apply(v);else status(String(v||'Unknown result'));return;}
   if(p.kind==='error'){status(p.status||'Operation failed');return;}
   if(p.ref!==refToken){status('Reference changed while analysis was running. Result was not applied.');return;}
   if(p.kind==='detect'||p.kind==='layout'){
     if(p.revision!==revision() && !(p.kind==='detect'&&p.append)){status('Editor changed while analysis was running. Result not applied; run the analysis again if needed.');return;}
     if(p.kind==='layout'){ingest(p.layout,true);status(p.status||'Plan applied');return;}
     let next=(p.items||[]).map(validDetected).filter(Boolean);
     if(!next.length){status((p.status||'No objects found')+' Existing regions preserved.');return;}
     if(p.append){let fresh=[];for(let n of next){if(![...items,...fresh].some(o=>String(o.name||'').toLowerCase()===n.name.toLowerCase()&&iou(o.bbox,n.bbox)>.65))fresh.push(n);}next=fresh.slice(0,Math.max(0,100-items.length));if(next.length){remember();let hadSelection=selected>=0;items.push(...next);if(!hadSelection)selected=0;}render();status((p.status||'Detection complete')+' • added '+next.length+' new regions');return;}
     remember();items=next.slice(0,100);selected=items.length?0:-1;render();status(p.status||'Objects detected');return;
   }
   if(p.kind==='captions'){
     let changes=[],skipped=0;
     for(let u of p.updates||[]){let old=u.region,cur=items.find(x=>x.id===old?.id);
       if(!cur||!sameBox(cur.bbox,old.bbox)||(cur.name||cur.type)!==old.name||cur.type!==old.type){skipped++;continue;}
       let delta={},tagsUnchanged=(cur.tags||'')===old.tags;
       if(typeof u.tags==='string'&&tagsUnchanged)delta.tags=u.tags;
       if(typeof u.caption==='string'&&tagsUnchanged&&(cur.caption||'')===old.caption)delta.caption=u.caption;
       if(Object.keys(delta).length)changes.push([cur,delta]);else skipped++;
     }
     if(changes.length){remember();for(let [cur,delta] of changes)Object.assign(cur,delta);render();}
     status((p.status||'Descriptions ready')+' • applied '+changes.length+(skipped?' • skipped '+skipped+' changed/deleted region(s)':''));return;
   }
   if(p.kind==='scene'){
     let u=p.update||{},caption=q('[data-caption]'),tags=q('[data-scene-tags]'),unchanged=tags.value===u.old_tags,changed=false;
     let nextTags=typeof u.tags==='string'&&unchanged?u.tags:tags.value,nextCaption=typeof u.caption==='string'&&unchanged&&caption.value===u.old_caption?u.caption:caption.value;
     if(nextTags!==tags.value||nextCaption!==caption.value){remember();tags.value=nextTags;caption.value=nextCaption;changed=true;render();}
     status((p.status||'Scene analyzed')+(changed?'':' • no changes applied'));return;
   }
   status('Unknown operation result');
 }
 function pos(e){let r=svg.getBoundingClientRect();return [(e.clientX-r.left)*1000/r.width,(e.clientY-r.top)*1000/r.height];}
 svg.addEventListener('pointerdown',e=>{
   if(drawMode){if(items.length>=100){status('Maximum 100 regions');return;}let p=pos(e).map(x=>clamp(x,0,990));remember();items.push({id:newId(),type:'object',name:'object',caption:'',tags:'',bbox:[p[0],p[1],p[0]+10,p[1]+10]});selected=items.length-1;drag={p,draw:true};drawMode=false;svg.style.cursor='';q('[data-act=draw]').classList.remove('jb-selected');svg.setPointerCapture(e.pointerId);render();return;}
   let i=e.target.dataset.i;if(i===undefined)return;selected=+i;remember();drag={p:pos(e),b:[...items[selected].bbox],resize:!!e.target.dataset.resize};svg.setPointerCapture(e.pointerId);render();
 });
 svg.addEventListener('pointermove',e=>{if(!drag)return;let p=pos(e);if(drag.draw){let a=drag.p,xx=clamp(p[0],0,1000),yy=clamp(p[1],0,1000),x=Math.min(a[0],xx),y=Math.min(a[1],yy),r=Math.max(a[0],xx),b=Math.max(a[1],yy);items[selected].bbox=[Math.min(x,990),Math.min(y,990),Math.min(1000,Math.max(x+10,r)),Math.min(1000,Math.max(y+10,b))];render();return;}let [x,y,r,b]=drag.b,dx=p[0]-drag.p[0],dy=p[1]-drag.p[1];if(drag.resize)items[selected].bbox=[x,y,clamp(r+dx,x+10,1000),clamp(b+dy,y+10,1000)];else{dx=clamp(dx,-x,1000-r);dy=clamp(dy,-y,1000-b);items[selected].bbox=[x+dx,y+dy,r+dx,b+dy];}render();});['pointerup','pointercancel','lostpointercapture'].forEach(n=>svg.addEventListener(n,()=>drag=null));
 host.addEventListener('change',e=>{let el=e.target,o=items[selected];if(el===W||el===H){changeResolutionField(el);}else if(el.matches('[data-lock]')){ratio=dim()[0]/dim()[1];}else if(el.matches('[data-size-preset]')){chooseSizePreset(el.value);}else if(el.matches('[data-caption],[data-scene-tags]')){revisionNum++;}else if(o&&el.matches('[data-type],[data-name],[data-desc],[data-tags],[data-text],[data-c]')){remember();if(el.matches('[data-type]'))o.type=el.value;else if(el.matches('[data-name]'))o.name=el.value.trim().slice(0,200)||o.type;else if(el.matches('[data-desc]'))o.caption=el.value;else if(el.matches('[data-tags]'))o.tags=el.value;else if(el.matches('[data-text]'))o.text=el.value;else{let i=+el.dataset.c,b=[...o.bbox];b[i]=clamp(+el.value*1000/dim()[i%2],0,1000);if(b[2]>b[0]&&b[3]>b[1])o.bbox=b;}}render();});
 host.addEventListener('click',e=>{let a=e.target.dataset.act;if(!a)return;e.preventDefault();try{switch(a){case'expand':toggleEditor();return;case'draw':drawMode=!drawMode;svg.style.cursor=drawMode?'crosshair':'';q('[data-act=draw]').classList.toggle('jb-selected',drawMode);status(drawMode?'Drag on the reference to draw a new region.':'Drawing cancelled');break;case'get':transferToForge('get');return;case'swap':swapResolution();break;case'ref':referenceResolution();break;case'add':remember();if(items.length>=100)throw Error('Maximum 100 regions');items.push({id:newId(),type:'object',name:'object',caption:'',tags:'',bbox:[200,200,600,600]});selected=items.length-1;break;case'dup':if(items[selected]){remember();if(items.length>=100)throw Error('Maximum 100 regions');items.push({...JSON.parse(JSON.stringify(items[selected])),id:newId()});selected=items.length-1;}break;case'del':if(selected>=0){remember();items.splice(selected,1);selected=Math.min(selected,items.length-1);}break;case'clear':remember();items=[];selected=-1;break;case'undo':if(history.length){future.push(snapshot());restore(history.pop());}break;case'redo':if(future.length){history.push(snapshot());restore(future.pop());}break;case'prompt':transferToForge('prompt');return;case'loadprompt':ingest(JSON.parse(root().querySelector('#'+host.dataset.prompt+' textarea').value),false);break;case'save':{let blob=new Blob([JSON.stringify({...exported(),resolution:{width:dim()[0],height:dim()[1]}},null,2)],{type:'application/json'}),u=URL.createObjectURL(blob),link=document.createElement('a');link.href=u;link.download='composition.json';link.click();setTimeout(()=>URL.revokeObjectURL(u),1000);break;}case'load':q('[data-file]').click();break;}render();}catch(err){status(err.message);}});
 q('[data-file]').onchange=async e=>{try{let o=JSON.parse(await e.target.files[0].text());if(o.resolution){setResolution(o.resolution.width,o.resolution.height);}ingest(o,false);}catch(err){status(err.message);}e.target.value='';};
 const timer=setInterval(()=>{if(!host.isConnected){clearInterval(timer);if(transferPending)clearTimeout(transferPending.timeout);return;}onTransferReceipt(bridge('transfer_result')?.value||'');let p=bridge('preview')?.value||'';if(p!==lastPreview){lastPreview=p;try{let o=JSON.parse(p);bg=o.url;refToken=o.ref||'';refSize=[o.width,o.height];setResolution(...refSize);}catch{bg='';refSize=null;refToken='';}render();}let r=bridge('completion')?.value||'';if(r&&r!==lastResult){lastResult=r;try{applyPacket(JSON.parse(r));}catch(e){status(e.message);}}},350);let stageSize='';const observer=new ResizeObserver(()=>{if(!host.isConnected){observer.disconnect();return;}let stage=q('.jb-stage'),size=stage.clientWidth+':'+(editorDialog?stage.clientHeight:0);if(size!==stageSize){stageSize=size;fitCanvas();}});observer.observe(q('.jb-stage'));render();
}
function scan(){root().querySelectorAll('.fap-jb').forEach(mount);}if(typeof onUiUpdate==='function')onUiUpdate(scan);setInterval(scan,1000);
})();
