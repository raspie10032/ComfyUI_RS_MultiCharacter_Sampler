const fs=require('fs'),vm=require('vm'),assert=require('node:assert/strict');
const {randomUUID}=require('crypto');
class Element{
 constructor(tag){this.tag=tag;this.style={};this.children=[];this.files=[];this.width=240;}
 append(...children){this.children.push(...children);}setAttribute(){}focus(){this.focused=true;}click(){this.clicked=true;}remove(){this.removed=true;}
 dispatchEvent(event){this.lastEvent=event;}
 getContext(){return {clearRect(){},fillRect(){},fillText(){}};}
}
let extension,uploadCalls=0,queueCalls=0,historyCalls=0,removedListeners=0,queued,history,preview;
const listeners=new Map(),windowListeners=new Map();
const sandbox={Blob,FormData,URL,URLSearchParams,AbortController,DOMException,CustomEvent,Uint8Array,crypto:{randomUUID},
 location:{origin:'http://localhost:8188'},
 notifyLayoutPreview:graph=>graph?.setDirtyCanvas(true,true),
 app:{registerExtension:e=>extension=e,extensionManager:{setting:{get:()=> 'en'}}},
 api:{addEventListener:(type,fn)=>listeners.set(type,fn),removeEventListener:()=>{removedListeners++;listeners.clear();},
 async queuePrompt(n,p){queueCalls++;assert.equal(n,-1);assert.deepEqual(Object.values(p.output).map(x=>x.class_type),['LoadImage','RSImageToPose3D']);queued=p;return {prompt_id:'my-import'};},
 async fetchApi(path,options){
  if(path==='/upload/image'){uploadCalls++;return {ok:true,json:async()=>({name:'person.png',subfolder:'RS_PoseImports'})};}
  if(path.startsWith('/history/')){historyCalls++;return {ok:true,json:async()=>await history()};}
  if(path.endsWith('/preview'))return {ok:true,json:async()=>preview};
  throw Error(path);
 }},
 document:{createElement:tag=>new Element(tag),body:new Element('body')},
 window:{addEventListener:(t,f)=>windowListeners.set(t,f),removeEventListener:t=>windowListeners.delete(t)},
 setTimeout:()=>1,clearTimeout(){},
};
vm.createContext(sandbox);
let source=require('./ui_source.cjs')('web/pose3d.js').replace(/^import[^\n]*\n/gm,'').replaceAll('export function','function').replaceAll('import.meta.url',"'http://localhost:8188/extensions/rs/pose3d.js'");
vm.runInContext(source,sandbox);
for(const [setting, browser, expected] of [['ZH_hant_HK','en','zh-TW'],['zh-Hans-TW','en','zh'],['ja_JP','en','ja'],['  KO_KR  ','en','ko'],[undefined,'ko-KR','ko'],[undefined,'zh-MO','zh-TW'],['','ja_JP','ja'],['en','ko-KR','en'],['de','ko','en']]){
 sandbox.app.extensionManager.setting.get=()=>setting;sandbox.navigator={language:browser};
 assert.equal(vm.runInContext('locale()',sandbox),expected);
}
sandbox.app.extensionManager.setting.get=()=> 'en';

// Verify 3D editor iframe locale resolution matches canonical Chinese/ko/ja rules and navigator fallback.
const editorSrc=fs.readFileSync('web/pose3d/editor.mjs','utf8');
const resolveMatch=editorSrc.match(/function resolveLocale\([\s\S]*?\n\}/);
assert.ok(resolveMatch,'editor.mjs must define resolveLocale');
const editorSandbox={navigator:{language:'en'}};
vm.runInNewContext(resolveMatch[0],editorSandbox);
for(const [incoming, browser, expected] of [['ZH_hant_HK','en','zh-TW'],['zh-MO','en','zh-TW'],['zh-Hans-TW','en','zh'],['KO_KR','en','ko'],['JA_JP','en','ja'],['','ko_KR','ko'],[undefined,'zh-HK','zh-TW'],['fr','ja_JP','en']]){
 editorSandbox.navigator={language:browser};
 assert.equal(editorSandbox.resolveLocale(incoming),expected);
}
const editorBundle=fs.readFileSync('web/pose3d/editor.bundle.mjs','utf8');
assert.match(editorBundle,/hant\|tw\|hk\|mo/);
assert.match(editorBundle,/includes\(["']hans["']\)/);

class Node{
 constructor(){this.widgets=[{name:'scene_json',value:JSON.stringify({version:2,people:[{id:1}],camera:{original:true}})}, {name:'scene_wildcard',value:''}, {name:'scene_seed',value:-1}];this.inputs=[];this.graph={change:()=>this.changed=true,setDirtyCanvas(){}};}
 addWidget(type,name,value,callback){const w={type,name,value,callback};this.widgets.push(w);return w;}
 addDOMWidget(name,type,element){const w={name,type,element};this.widgets.push(w);return w;}
}
// The host imports and stores scene IDs verbatim; only rendered labels vary.
sandbox.app.extensionManager.setting.get=()=> 'zh-Hant';
assert.equal(vm.runInContext("notice('title')",sandbox),'RS 3D 姿勢遮罩');
for (const [loc, expectedFailed, expectedType] of [
 ['ko_KR', '이미지 → 3D 변환에 실패했습니다.', '20MB 이하의 PNG'],
 ['JA_JP', '画像 → 3D の変換に失敗しました。', '20 MB 以下の PNG'],
 ['zh-Hans-TW', '图像转 3D 失败。', '20 MB 的 PNG'],
 ['zh-MO', '影像轉 3D 失敗。', '20 MB 的 PNG'],
]) {
 sandbox.app.extensionManager.setting.get=()=>loc;
 assert.equal(vm.runInContext('errorText({})',sandbox),expectedFailed);
 assert.ok(vm.runInContext("notice('imageType')",sandbox).includes(expectedType));
}
sandbox.app.extensionManager.setting.get=()=> 'en';
const file=new Blob(['test image'],{type:'image/png'}),imported={version:2,people:[{id:1,joints:{head:[1,2,3]}}],width:380,height:280,camera:{source:true}};
function goodHistory(){const id=Object.keys(queued.output).find(x=>x.startsWith('rs_pose_estimate_'));return {'my-import':{outputs:{[id]:{rs_pose_image:[{pose:{joints:{}},scene:imported}]}},status:{completed:true}}};}
async function run(){
 sandbox.workspaceText=(await import('../web/app_messages.js')).workspaceText;
 const bodyPickerSource=fs.readFileSync('web/pose3d/scene_wildcard.mjs','utf8').replaceAll('export function','function');
 vm.runInContext(bodyPickerSource,sandbox);
 await extension.beforeRegisterNodeDef(Node,{name:'RSMultiCharacterPose3D'});
 const node=new Node();node.onNodeCreated();assert(node.widgets.some(w=>w.name==='pose3d_import'&&w.serialize===false));
 history=goodHistory;await sandbox.importImage(node,file);
 assert.equal(node.changed,true);assert.deepEqual(JSON.parse(node.widgets[0].value),imported);assert.equal(sandbox.document.body.children.length,1);assert.equal(removedListeners,1);
 const modal=sandbox.document.body.children[0];const frame=modal.children[0].children[0];assert.equal(frame.tag,'iframe');assert.equal(new URL(frame.src).searchParams.get('lang'),'en');
 const posts=[];frame.contentWindow={postMessage:message=>posts.push(message)};
 const receive=windowListeners.get('message'),token=frame.src.split('#')[1];
 const event=data=>({source:frame.contentWindow,origin:'http://localhost:8188',data:{...data,token}});
 await receive(event({type:'rs-pose3d-ready'}));assert.equal(JSON.stringify(posts[0].scene),JSON.stringify(imported));
 const message={type:'rs-pose3d-image-request',requestId:randomUUID(),file};
 const beforeBad=queueCalls;await receive({...event(message),origin:'https://wrong.example'});assert.equal(queueCalls,beforeBad);
 await receive(event(message));assert.equal(posts.at(-1).type,'rs-pose3d-image-result');assert.equal(posts.at(-1).requestId,message.requestId);
 const wildcard=node.widgets.find(w=>w.name==='scene_wildcard');
 await receive(event({type:'rs-pose3d-wildcard',wildcard:'__pose/2/S__'}));
 assert.equal(wildcard.value,'__pose/2/S__');assert.deepEqual(JSON.parse(node.widgets[0].value),imported);
 const [form,hint]=node.widgets.find(w=>w.name==='pose3d_scene_picker').element.children;
 const [toggleLabel,filters,bodies]=form.children, [toggle]=toggleLabel.children;
 const [,people]=filters.children[0].children, [,rating]=filters.children[1].children;
 assert.equal(wildcard.hidden,true);assert.equal(toggle.checked,true);assert.equal(people.value,'2');assert.equal(rating.value,'S');
 assert.match(hint.textContent,/Each generation/);
 people.value='3';people.onchange();rating.value='all';rating.onchange();
 assert.equal(wildcard.value,'__pose/3/all__');
 const bodySelects=bodies.children.map(row=>row.children[1]);
 assert.deepEqual(bodySelects.map(select=>select.value),['preset','preset','preset']);
 assert.deepEqual(bodies.children.map(row=>row.hidden),[false,false,false]);
 bodySelects[0].value='adult';bodySelects[1].value='teen';bodySelects[2].value='child';bodies.onchange();
 assert.equal(wildcard.value,'__pose/3/all/adult,teen,child__');
 const restored=new Node();restored.onNodeCreated();restored.widgets[1].value=wildcard.value;restored.onGraphConfigured();
 const restoredBodies=restored.widgets.find(w=>w.name==='pose3d_scene_picker').element.children[0].children[2];
 assert.deepEqual(restoredBodies.children.map(row=>row.children[1].value),['adult','teen','child']);
 people.value='1';people.onchange();
 assert.equal(wildcard.value,'__pose/1/all/adult__');
 assert.deepEqual(bodies.children.map(row=>row.hidden),[false,true,true]);
 toggle.checked=false;toggle.onchange();
 assert.equal(wildcard.value,'');assert.equal(filters.hidden,true);assert.equal(bodies.hidden,true);
 toggle.checked=true;toggle.onchange();assert.equal(wildcard.value,'__pose/1/all/adult__');
 wildcard.value='__POSE/2/s__';
 const sceneSeed=node.widgets.find(w=>w.name==='scene_seed');sceneSeed.value=8;
 node.onGraphConfigured();assert.equal(people.value,'2');assert.equal(rating.value,'S');assert.match(hint.textContent,/fixed scene seed/);
 node.inputs.push({name:'scene_wildcard',link:5});node.onConnectionsChange();
 assert.equal(form.disabled,true);assert.equal(filters.hidden,true);assert.match(hint.textContent,/connected node/);
 node.inputs.pop();node.onConnectionsChange();assert.equal(form.disabled,false);
 assert.equal(wildcard.value,'__POSE/2/s__');
 await receive(event({type:'rs-pose3d-wildcard',wildcard:'__pose/2/S/teen__'}));
 assert.equal(wildcard.value,'__POSE/2/s__');
 await receive(event({type:'rs-pose3d-wildcard',wildcard:'__pose/2/S/teen,preset__'}));
 assert.equal(wildcard.value,'__pose/2/S/teen,preset__');
 assert.deepEqual(bodySelects.map(select=>select.value),['teen','preset','preset']);
 const wildcardPreview=node.widgets.find(w=>w.name==='pose3d_status').element;
 node.onExecuted({pose3d:[{wildcard:'__pose/2/S__',masks:[]}]});assert.match(wildcardPreview.textContent,/Queue a generation/);
 node.onExecuted({pose3d:[{wildcard:'__pose/2/S/teen,preset__',preset:{name:'Scene 2',rating:'S'},masks:[]}]});assert.match(wildcardPreview.textContent,/\[S\] Scene 2/);
 const applied={...imported,width:512};await receive(event({type:'rs-pose3d-apply',scene:applied}));assert.equal(JSON.parse(node.widgets[0].value).width,512);
 assert.equal(wildcard.value,'');
 const second=new Node();second.onNodeCreated();let complete;
 history=()=>new Promise(resolve=>complete=resolve);
 const pending=sandbox.importImage(second,file);await new Promise(setImmediate);
 const oldCalls=queueCalls;await sandbox.importImage(second,file);assert.equal(queueCalls,oldCalls,'duplicate import blocked');
 second.widgets[0].value='edited';complete(goodHistory());await pending;
 assert.equal(second.widgets[0].value,'edited');assert(second.widgets.find(w=>w.name==='pose3d_status').element.textContent.includes('Scene changed'));
 const linked=new Node();linked.inputs=[{name:'scene_json',link:5}];linked.onNodeCreated();await sandbox.importImage(linked,file);assert.equal(queueCalls,oldCalls);
 const failed=new Node();failed.onNodeCreated();history=()=>({'my-import':{status:{messages:[['execution_error',{exception_message:'No person detected'}]]}}});
 await sandbox.importImage(failed,file);assert(failed.widgets.find(w=>w.name==='pose3d_status').element.textContent.includes('No person detected'));assert.equal(failed.changed,undefined);
 await sandbox.importImage(failed,new Blob(['no'],{type:'text/plain'}));assert(failed.widgets.find(w=>w.name==='pose3d_status').element.textContent.includes('PNG/JPEG/WebP'));
 const removed=new Node();removed.onNodeCreated();history=()=>new Promise(resolve=>complete=resolve);
 const finishing=sandbox.importImage(removed,file);await new Promise(setImmediate);removed.onRemoved();complete(goodHistory());await finishing;assert.equal(removed.changed,undefined);
 assert.equal(vm.runInContext("errorText({response:{error:{message:'Node is unavailable'}}})",sandbox),'Node is unavailable');
 assert.equal(listeners.size,0,'progress listeners cleaned after success, failure, stale import and removal');
 const drop=node.widgets.find(w=>w.name==='pose3d_import').element;let prevented=0;drop.ondragover({preventDefault:()=>prevented++,stopPropagation:()=>prevented++,dataTransfer:{}});assert.equal(prevented,2);
 console.log('Pose 3D UI: auto import, source camera, duplicate/stale/linked/error/removal, progress cleanup and drop checks passed');
}
run().catch(error=>{console.error(error);process.exitCode=1;});
