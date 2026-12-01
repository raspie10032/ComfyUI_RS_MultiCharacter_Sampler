const fs=require('fs'),vm=require('vm'),assert=require('node:assert/strict');
let extension;
const src=require("./ui_source.cjs")('web/character_builder.js').replace(/^import[^\n]*\n/gm,'').replaceAll('export function','function');
const sandbox={queueMicrotask,poseSupports:node=>({masks:node.testPose??[],unknown:false}),maskPreview:node=>node.testMask??null,rememberMaskPreview(){},app:{registerExtension(e){extension=e;}}};vm.runInNewContext(src,sandbox);
sandbox.pose3dSupports = node => ({masks: node.testPose ?? [], unknown: !node.testPose});
const previewSandbox={app:{},api:{apiURL:s=>s},URLSearchParams};
vm.runInNewContext(require("./ui_source.cjs")('web/mask_preview.js').replace(/^import[^\n]*\n/gm,'').replaceAll('export function','function'),previewSandbox);
sandbox.placedSupport=previewSandbox.placedSupport;
const cameraSandbox={app:{registerExtension(){}}};
vm.runInNewContext(fs.readFileSync('web/camera_control.js','utf8').replace(/^import[^\n]*\n/gm,'').replaceAll('export function','function')
 .replaceAll('import.meta.url', 'undefined'),cameraSandbox);
const regionSandbox={projectLayout:cameraSandbox.projectLayout,randomCamera:cameraSandbox.randomCamera};
vm.runInNewContext(fs.readFileSync('web/camera_regions.js','utf8').replace(/^import[^\n]*\n/gm,'').replaceAll('export function','function'),regionSandbox);
sandbox.cameraSlots=regionSandbox.cameraSlots;
const {collectSlots,centersFor}=sandbox;
function make(type,settings,upstream=null){return {type,widgets:Object.entries(settings).map(([name,value])=>({name,value})),inputs:[{name:'building_pipe'},{name:'character1'},{name:'character2'}],getInputNode(i){return i===0?upstream:type==='RSMultiCharacterPrompt'?{}:null;}};}
const actions=[['RSMultiCharacterPrompt',{character_count:2}],['RSMultiCharacterPosition',{character_count:2,character1_x:.25,character2_x:.75}],['RSMultiCharacterLoRA',{character_count:2}]];
const build=list=>list.reduce((node,[type,settings])=>make(type,settings,node),null);
assert.deepEqual(JSON.parse(JSON.stringify(collectSlots(build(actions)))),JSON.parse(JSON.stringify(collectSlots(build([...actions].reverse())))));
assert.equal(JSON.stringify(centersFor(collectSlots(build([actions[0]])).slots)),JSON.stringify([[.25,.5],[.75,.5]]));
const root=build(actions),bypass=make('RSMultiCharacterPosition',{character_count:1,character1_x:.9},root);bypass.mode=4;
assert.equal(collectSlots(bypass).slots[0].x,.25);
assert.equal(collectSlots(make('RSMultiCharacterPrompt',{character_count:1},root)).slots.length,1);
assert.equal(collectSlots(make('RSMultiCharacterPrompt',{character_count:2,character2_enable:false},root)).slots.length,1);
const mask=make('RSMultiCharacterMask',{character_id:1,enabled:true},build([actions[0]]));
const masked=collectSlots(mask);
assert.equal(masked.slots[0].masked,true);assert.equal(masked.unknown,false);
mask.testMask={width:2,height:2,data:[1,0,1,0],center:[.25,.5]};
assert.equal(collectSlots(mask).slots[0].maskSupport,mask.testMask);
assert.equal(JSON.stringify(centersFor(collectSlots(mask).slots)),JSON.stringify([[.25,.5],[.5,.5]]));
assert.equal(JSON.stringify(centersFor(masked.slots)),JSON.stringify([[.5,.5],[.5,.5]]));
const cleared=collectSlots(make('RSMultiCharacterMask',{character_id:1,enabled:false},mask));
assert.equal(cleared.slots[0].masked,false);
assert.equal(JSON.stringify(centersFor(cleared.slots)),JSON.stringify([[.25,.5],[.75,.5]]));
const positioned=make('RSMultiCharacterPosition',{character_count:2,mask_transforms:'{"1":[0.5,0,1]}'},mask);
assert.deepEqual(Array.from(collectSlots(positioned).slots[0].maskSupport.data),[0,1,0,1]);
assert.equal(collectSlots(positioned).slots[0].maskSupport,collectSlots(positioned).slots[0].maskSupport); // Cached raster, not per-frame allocation.
assert.equal(collectSlots(positioned).slots[0].maskOriginal,mask.testMask);
const before=make('RSMultiCharacterMask',{character_id:1,enabled:true},make('RSMultiCharacterPosition',{character_count:2,mask_transforms:'{"1":[0.5,0,1]}'},build([actions[0]])));
before.testMask=mask.testMask;
assert.deepEqual(Array.from(collectSlots(before).slots[0].maskSupport.data),Array.from(collectSlots(positioned).slots[0].maskSupport.data));
// Each camera may start a pipeline (the reported graph) or transform a finalized one.
for(const type of ['RSCameraControl','NAICameraControl','RSAtelierSphereCameraControl']) {
 const start=make(type,{layout_sync:'perspective',azimuth:45});
 const p=make('RSMultiCharacterPosition',{character_count:2,character1_geometry:'box',character1_x:.3},make('RSMultiCharacterPrompt',{character_count:2},start));
 assert.equal(collectSlots(p).unknown,false);assert.equal(collectSlots(p).slots[0].x,.3);
 const camera=make(type,{layout_sync:'distance_and_roll',distance:1},make('RSMultiCharacterFinalize',{},root));
 const output=collectSlots(camera);assert.equal(output.unknown,false);assert.equal(output.slots[0].x,.375);
 const after=make('RSMultiCharacterPosition',{character_count:2,character1_x:.2},camera);
 assert.equal(collectSlots(after).slots[0].x,.2); // Downstream overrides camera coordinates.
 const legacy=make(type,{});legacy.inputs[0].name='context';legacy.getInputNode=i=>i===0?root:null;
 assert.equal(collectSlots(legacy).unknown,false);assert.equal(collectSlots(legacy).slots[0].x,.25);
 const maskCamera=make(type,{layout_sync:'distance_and_roll',distance:.75},make('RSMultiCharacterFinalize',{},positioned));
 const carried=collectSlots(maskCamera).slots[0];
 const next=make('RSMultiCharacterPosition',{character_count:2,mask_transforms:'{"1":[-.1,0,1]}'},maskCamera);
 assert.equal(collectSlots(next).slots[0].maskOriginal,carried.maskSupport);
 assert.deepEqual(Array.from(collectSlots(next).slots[0].maskSupport.data),Array.from(previewSandbox.placedSupport(carried.maskSupport,[-.1,0,1]).data));
 maskCamera.mode=4;
 const bypassed=collectSlots(make('RSMultiCharacterFinalize',{},positioned)).slots[0].maskSupport;
 assert.equal(collectSlots(next).slots[0].maskOriginal,bypassed);
 assert.deepEqual(Array.from(collectSlots(next).slots[0].maskSupport.data),Array.from(previewSandbox.placedSupport(bypassed,[-.1,0,1]).data));
 maskCamera.mode=0;
 const newMask=make('RSMultiCharacterMask',{character_id:1,enabled:true},maskCamera);newMask.testMask=mask.testMask;
 assert.equal(collectSlots(newMask).slots[0].maskSupport,mask.testMask); // No duplicate camera warp.
 camera.mode=4;assert.equal(collectSlots(camera).slots[0].x,.25);
 const native=make('CharacterPromptSelect',{character_count:2,character1_x:.3,character2_enable:true,character2_x:.7});
 assert.equal(collectSlots(make(type,{},native)).unknown,false);
 assert.equal(collectSlots(make(type,{},native)).slots.length,2);
}
const cameraSettings={layout_sync:'distance_and_roll',distance:1};
const mergeOnly=make('RSUnifiedCameraControl',cameraSettings,root);
assert.equal(collectSlots(mergeOnly).slots[0].x,.25);
assert.equal(sandbox.collectEditorSlots(mergeOnly).cameraPending,false);
const earlierCamera=make('RSCameraControl',cameraSettings,root);
const mergeAfter=make('RSUnifiedCameraControl',cameraSettings,earlierCamera);
assert.equal(collectSlots(mergeAfter).slots[0].x,.375);
assert.equal(sandbox.collectEditorSlots(mergeAfter).cameraPending,true);
for(const camera_mode of ['camera_and_lora','prompt_only']){
 const unified=make('RSUnifiedCameraControl',{...cameraSettings,camera_mode},root);
 assert.equal(collectSlots(unified).slots[0].x,.375);
 assert.equal(sandbox.collectEditorSlots(unified).cameraPending,true);
 const finalizedUnified=make('RSUnifiedCameraControl',{...cameraSettings,camera_mode},make('RSMultiCharacterFinalize',{},root));
 assert.equal(collectSlots(finalizedUnified).unknown,false);
 assert.equal(collectSlots(finalizedUnified).slots[0].x,.375);
}
const mergedStart=make('RSUnifiedCameraControl',{layout_sync:'perspective',azimuth:45});
const mergedPrompt=make('RSMultiCharacterPrompt',{character_count:2},mergedStart);
assert.equal(sandbox.collectEditorSlots(mergedPrompt).cameraPending,false);
const mergedFinal=make('RSUnifiedCameraControl',{layout_sync:'perspective',azimuth:90,distance:1},make('RSMultiCharacterFinalize',{},root));
assert.equal(collectSlots(mergedFinal).unknown,false);
assert.equal(collectSlots(mergedFinal).slots[0].x,.25);
const mergedNative=make('RSUnifiedCameraControl',{layout_sync:'perspective',azimuth:90},make('CharacterPromptSelect',{character_count:2,character1_x:.3,character2_enable:true,character2_x:.7}));
assert.equal(collectSlots(mergedNative).unknown,false);
assert.equal(collectSlots(mergedNative).slots[0].x,.3);
const linkedModeUnified=make('RSUnifiedCameraControl',{layout_sync:'fixed'},root);
linkedModeUnified.inputs.push({name:'camera_mode',link:9});
assert.equal(collectSlots(linkedModeUnified).unknown,true);
const mutedMerged=make('RSUnifiedCameraControl',{camera_mode:'merged_lora_only'},root);
mutedMerged.mode=2;
assert.equal(collectSlots(mutedMerged).unknown,true);
mutedMerged.mode=4;
assert.equal(collectSlots(mutedMerged).unknown,false);
const manual2=make('RSMultiCharacterMask',{character_id:2,enabled:true},root);manual2.testMask=mask.testMask;
const pose1=make('RSMultiCharacterPoseMasks',{},manual2);pose1.testPose=[mask.testMask];
assert.equal(collectSlots(pose1).slots[1].maskSupport,mask.testMask); // A smaller pose preserves a manual mask.
const pose2=make('RSMultiCharacterPoseMasks',{},root);pose2.testPose=[mask.testMask,mask.testMask];
const smallerPose=make('RSMultiCharacterPoseMasks',{},pose2);smallerPose.testPose=[mask.testMask];
assert.equal(collectSlots(smallerPose).slots[1].masked,false); // Old pose-owned masks are cleared.
const loop=make('RSCameraControl',{});loop.getInputNode=()=>loop;
assert.equal(collectSlots(loop).unknown,true);
assert.equal(collectSlots(make('UnknownPipe',{})).unknown,true);

function layoutSwitch(onFalse, onTrue, enabled = false) {
 const node = make('ComfySwitchNode', {switch:enabled});
 node.inputs = ['on_false', 'on_true', 'switch'].map(name => ({name,link:null}));
 node.getInputNode = index => [onFalse,onTrue][index] ?? null;
 return node;
}
// The all-in-one workflow routes its fallback through a chain of native switches.
const prompt = make('RSMultiCharacterPrompt', {character_count:2,character2_enable:false}, layoutSwitch(null,make('UnknownPipe',{})));
const pose = make('RSMultiCharacterPoseMasks',{},prompt);pose.testPose=[mask.testMask];
const usePose = layoutSwitch(prompt,pose);
const pose3d = make('RSMultiCharacterPose3D',{},usePose);
const use3d = layoutSwitch(usePose,pose3d);
const useExternal = layoutSwitch(use3d,make('UnknownPipe',{}));
const fallback = make('RSMultiCharacterPosition',{character_count:2,character1_geometry:'box',character1_x:.35},useExternal);
let preview = sandbox.collectEditorSlots(fallback);
assert.equal(preview.unknown,false);
assert.deepEqual(Array.from(preview.slots,slot=>[slot.id,slot.geometry,slot.x]),[[1,'box',.35]]);
usePose.widgets[0].value=true;
preview=sandbox.collectEditorSlots(fallback);
assert.equal(preview.unknown,false);
assert.equal(preview.slots[0].maskOriginal,mask.testMask);
usePose.widgets[0].value=false;
use3d.widgets[0].value=true;
preview = sandbox.collectEditorSlots(fallback);
assert.equal(preview.posePending,true);
assert.equal(preview.unknown,false); // The pending silhouette does not lock local box coordinates.
assert.deepEqual(Array.from(preview.slots,slot=>[slot.id,slot.geometry,slot.x,!!slot.masked]),[[1,'box',.35,false]]);
const final = make('RSMultiCharacterFinalize',{},fallback);
assert.equal(collectSlots(final).unknown,true);
const camera = make('RSCameraControl',{layout_sync:'distance_and_roll'},fallback);
fallback.getOutputNodes = () => [camera];
preview = sandbox.collectEditorSlots(fallback);
assert.equal(preview.posePending,true);
assert.equal(preview.cameraPending,true);
assert.equal(preview.unknown,false);
delete fallback.getOutputNodes;
fallback.widgets.find(widget=>widget.name==='character1_x').value=.55;
pose3d.testPose=[mask.testMask];
preview = sandbox.collectEditorSlots(fallback);
assert.equal(preview.posePending,false);
assert.equal(preview.slots[0].maskOriginal,mask.testMask);
assert.equal(collectSlots(final).unknown,false);
use3d.widgets[0].value=false;
assert.equal(sandbox.collectEditorSlots(fallback).slots[0].x,.55); // Saved fallback survives mask preview.
usePose.inputs[2].link=42;
assert.equal(sandbox.collectEditorSlots(fallback).unknown,true);

// All independent role permutations must produce the same effective diagram.
function* permutations(items) {
 if (!items.length) { yield []; return; }
 for (let i=0;i<items.length;i++) for(const tail of permutations(items.filter((_,j)=>i!==j))) yield [items[i],...tail];
}
for(const cameraType of ['RSCameraControl','NAICameraControl','RSAtelierSphereCameraControl']) {
 const factories=[
  up=>make('RSMultiCharacterPrompt',{character_count:3,character2_enable:false,character3_kind:'text'},up),
  up=>make('RSMultiCharacterLoRA',{character_count:2},up),
  up=>make('RSMultiCharacterPosition',{character_count:3,mask_transforms:'{"1":[0.125,0,1]}',character3_geometry:'box',character3_x:.6,character3_width:.4,character3_height:.1},up),
  up=>{const m=make('RSMultiCharacterMask',{character_id:1,enabled:true},up);m.testMask=mask.testMask;return m;},
  up=>make('RSMultiCharacterReference',{character_id:1},up),
  up=>make('RSMultiCharacterInteraction',{preset:'delay6'},up),
  up=>make(cameraType,{layout_sync:'perspective',distance:.65,roll:12,azimuth:25,elevation:15},up),
 ];
 function snapshot(order){const last=order.reduce((up,f)=>f(up),null);const result=collectSlots(make('RSMultiCharacterFinalize',{},last));assert.equal(result.unknown,false);return JSON.parse(JSON.stringify(result));}
 const expected=snapshot(factories);let total=0;
 for(const order of permutations(factories)){assert.deepEqual(snapshot(order),expected,cameraType+' role order '+total);total++;}
 assert.equal(total,5040);
 // A Position placed before Prompt/Mask can edit the same assembled source.
 const pos=make('RSMultiCharacterPosition',{character_count:2},null);
 const ref=make('RSMultiCharacterReference',{character_id:1},pos);
 const pending=make(cameraType,{layout_sync:'perspective',distance:.8},ref);
 const laterMask=make('RSMultiCharacterMask',{character_id:1,enabled:true},pending);laterMask.testMask=mask.testMask;
 const prompt=make('RSMultiCharacterPrompt',{character_count:2},laterMask);
 const final=make('RSMultiCharacterFinalize',{},prompt);
 for(const [a,b] of [[pos,ref],[ref,pending],[pending,laterMask],[laterMask,prompt],[prompt,final]]) a.getOutputNodes=()=>[b];
 const editor=sandbox.collectEditorSlots(pos);
 assert.equal(editor.unknown,false);assert.equal(editor.slots[0].maskSupport,mask.testMask);
 assert.equal(collectSlots(final).slots[0].maskSupport.width,2);
 const other=make(cameraType,{layout_sync:'fixed'},pending);
 assert.deepEqual(collectSlots(other).slots,collectSlots(ref).slots); // Latest draft camera replaces its predecessor.
 pos.getOutputNodes=()=>[ref,make('RSMultiCharacterPrompt',{},pos)];
 assert.equal(sandbox.editorSource(pos),pos); // An ambiguous fork stays on its own branch.
}
class Node {
 constructor(type='RSMultiCharacterPosition') {this.type=type;this.inputs=[];this.widgets=[{name:'character_count',value:2},...Array.from({length:10},(_,i)=>['geometry','x','y','width','height'].map(name=>({name:`character${i+1}_${name}`,value:name==='geometry'?'point':.5}))).flat()].map(w=>({...w,type:'number',computeSize:()=>[300,20]}));this.size=[340,200];}
 addCustomWidget(w){this.widgets.push(w);}computeSize(){return[340,200];}setSize(s){this.size=s;}setDirtyCanvas(){}addInput(name,type){this.inputs.push({name,type,link:null});}removeInput(i){this.inputs.splice(i,1);}
}
(async()=>{
 await extension.beforeRegisterNodeDef(Node,{name:'RSMultiCharacterPosition'});
 const n=new Node();n.onNodeCreated();
 const get=name=>n.widgets.find(w=>w.name===name);
 assert.equal(get('character1_width').hidden,true);assert.equal(get('character2_x').hidden,undefined);assert.equal(get('character3_x').hidden,true);
 get('character2_geometry').value='box';get('character2_geometry').callback();assert.equal(get('character2_width').type,'number');assert.equal(get('character1_width').hidden,true);
 get('character_count').value=5;get('character_count').callback();assert.equal(get('character5_x').type,'number');
 assert.equal(get('rs_mc_build_layout').serializeValue(),undefined);
 let redrawnX;
 n.rsRefreshPositionEditor=()=>{redrawnX=get('character1_x').value;};
 get('character1_x').value=.6;
 get('character1_x').callback(.6);
 assert.equal(redrawnX,.6); // Refresh without a graph canvas draw or selection change.
 class LoRA extends Node {constructor(){super('RSMultiCharacterLoRA');this.widgets=[{name:'character_count',value:2},{name:'lora_application_mode',value:'normal'},...Array.from({length:10},(_,i)=>({name:`character${i+1}_lora`,value:'None'}))];}}
 await extension.beforeRegisterNodeDef(LoRA,{name:'RSMultiCharacterLoRA'});
 const lora=new LoRA();lora.onNodeCreated();
 const help=lora.widgets.find(w=>w.name==='rs_mc_lora_mode_help');
 assert.ok(help);assert.equal(lora.widgets.at(-1),help);
 assert.equal(help.serialize,false);assert.equal(help.options.serialize,false);
 assert.equal(help.serializeValue(),undefined);
 let locale='en';sandbox.app.extensionManager={setting:{get:()=>locale}};
 for(const [language,normal,precision] of [['en','Normal','Precision'],['ko','일반 적용','정밀 적용'],['ja','通常適用','精密適用'],['zh','普通应用','精确应用'],['zh-TW','一般套用','精確套用']]) {
  locale=language;
  for(const [mode,heading] of [['normal',normal],['precision',precision]]) {
   lora.widgets[1].value=mode;lora.widgets[1].callback();
   const lines=[];
   const ctx={save(){},restore(){},fillRect(){},fillText(text,x,y,maxWidth){lines.push({text,x,y,maxWidth});}};
   const height=help.computeSize(340)[1];
   help.draw(ctx,lora,340,0);
   assert.ok(lines[0].text.startsWith(heading));
   assert.ok(lines.every(line=>line.y<height && line.x>=0 && line.maxWidth===308));
   assert.ok(sandbox.loraModeHelp(lora).some(line=>/Detailer|디테일러|细节|細節/.test(line)));
   assert.ok(help.computeSize(600)[1]<=height);
  }
 }
 lora.widgets[1].value='normal';
 for(const count of [1,10,2]) {
  lora.widgets[0].value=count;lora.widgets[0].callback();
  assert.equal(lora.widgets[1].value,'normal');
  assert.equal(lora.widgets[1].hidden,undefined);
 }
 class Prompt extends Node {constructor(){super('RSMultiCharacterPrompt');this.widgets=[{name:'character_count',value:2},...Array.from({length:10},(_,i)=>({name:`character${i+1}_kind`,value:'character'}))];this.inputs=[{name:'building_pipe',link:null},...Array.from({length:10},(_,i)=>['','_text'].map(suffix=>({name:`character${i+1}${suffix}`,type:'STRING',link:null}))).flat()];}}
 await extension.beforeRegisterNodeDef(Prompt,{name:'RSMultiCharacterPrompt'});
 const p=new Prompt();p.onNodeCreated();assert.equal(p.inputs.filter(i=>i.type==='STRING').length,2);
 const shared=p.inputs.find(i=>i.name==='character2');shared.link=100;
 const kind=p.widgets.find(w=>w.name==='character2_kind');
 for(const value of ['text','character','text','character']) {
  kind.value=value;kind.callback();
  assert.equal(p.inputs.filter(i=>i.type==='STRING').length,2);
  assert.equal(p.inputs.find(i=>i.name==='character2'),shared);
  assert.equal(shared.link,100);
  assert.equal(p.inputs.some(i=>i.name.endsWith('_text')),false);
 }
 p.inputs.find(i=>i.name==='character2').link=100;p.widgets[0].value=1;p.widgets[0].callback();
 assert.equal(p.inputs.find(i=>i.name==='character2').link,100); // Never destroy a saved connection.
 p.widgets[0].value=5;p.widgets[0].callback();assert.equal(p.inputs.filter(i=>i.type==='STRING').length,5);
 // A saved old two-input row keeps the literal word connection after migration.
 const old=new Prompt();old.widgets.find(w=>w.name==='character2_kind').value='text';
 old.inputs.find(i=>i.name==='character2').link=17;
 old.inputs.find(i=>i.name==='character2_text').link=18;
 old.graph={links:{18:{origin_id:42,origin_slot:0}},getNodeById(id){assert.equal(id,42);return {connect(slot,target,index){assert.equal(slot,0);target.inputs[index].link=19;}};}};
 old.onConfigure();old.onGraphConfigured();await Promise.resolve();
 assert.equal(old.inputs.filter(i=>i.type==='STRING').length,2);
 assert.equal(old.inputs.find(i=>i.name==='character2').link,19);
 assert.equal(old.inputs.some(i=>i.name.endsWith('_text')),false);
 console.log('Role tables, one shared STRING across kind changes, legacy migration, inactive slots and preview controls passed');
})();
