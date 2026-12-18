/* Exercise the real expand/close and sizing code with live-node identity mocks. */
const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const source=fs.readFileSync(path.resolve(__dirname,'../javascript/fap_json_builder.js'),'utf8');
const start=source.indexOf(' let editorDialog=null;'),end=source.indexOf(' const snapshot=',start);
assert(start>=0&&end>start);
class Node {
 constructor(tag){this.tag=tag;this.childNodes=[];this.parent=null;this.dataset={};this.style={};this.attrs={};this.listeners={};this.open=false;}
 append(...nodes){for(const node of nodes){node.remove();this.childNodes.push(node);node.parent=this;}}
 remove(){if(this.parent){this.parent.childNodes.splice(this.parent.childNodes.indexOf(this),1);this.parent=null;}}
 replaceChildren(...nodes){for(const node of [...this.childNodes])node.remove();this.append(...nodes);}
 setAttribute(k,v){this.attrs[k]=v;}
 removeAttribute(k){delete this.attrs[k];}
 focus(){this.focused=true;}
 addEventListener(k,f){this.listeners[k]=f;}
 showModal(){this.open=true;}
 close(){this.open=false;}
 querySelector(k){for(const n of this.childNodes){if(k==='style[data-jb-modal]'&&n.tag==='style'&&n.dataset.jbModal)return n;const v=n.querySelector(k);if(v)return v;}return null;}
}
const host=new Node('host');host.isConnected=true;
const button=new Node('button'),stage=new Node('stage'),svg=new Node('svg'),caption=new Node('textarea'),label=new Node('text');
caption.value='manual description';host.append(button,stage,caption);stage.append(svg);svg.append(label);
svg.getBoundingClientRect=()=>({width:parseFloat(svg.style.width)||0});
svg.querySelectorAll=()=>[label];
const findDialog=()=>host.childNodes.find(x=>x.tag==='dialog');
Object.defineProperties(stage,{clientWidth:{get:()=>findDialog()?.open?1240:480},clientHeight:{get:()=>findDialog()?.open?720:270}});
const env=vm.createContext({host,svg,dim:()=>[1920,1080],q:s=>s==='.jb-stage'?stage:button,document:{createElement:t=>new Node(t)},requestAnimationFrame:f=>f(),Math,Error});
vm.runInContext(source.slice(start,end)+';globalThis.toggleEditor=toggleEditor;globalThis.closeEditor=closeEditor;globalThis.fitCanvas=fitCanvas;',env);
env.fitCanvas();assert.equal(svg.style.width,'472px');
env.toggleEditor();let dialog=findDialog();assert.ok(dialog.open);assert.equal(button.textContent,'Close');
assert.equal(dialog.childNodes[1],button);assert.equal(dialog.childNodes[2],stage);assert.equal(dialog.childNodes[3],caption);
assert.equal(svg.style.width,'1232px');assert.equal(caption.value,'manual description');
caption.value='edited in dialog';dialog.listeners.cancel({preventDefault(){}});
assert.equal(findDialog(),undefined);assert.equal(host.childNodes[0],button);assert.equal(host.childNodes[1],stage);assert.equal(host.childNodes[2],caption);
assert.equal(button.textContent,'Expand');assert.equal(caption.value,'edited in dialog');assert.equal(svg.style.width,'472px');
env.toggleEditor();env.toggleEditor();assert.equal(findDialog(),undefined);
env.toggleEditor();dialog=findDialog();dialog.open=false;dialog.listeners.close();assert.equal(findDialog(),undefined);
assert.equal(caption.value,'edited in dialog');
console.log('PASS: expand/collapse, same live controls, Escape, native close, input preservation, aspect-ratio sizing');
