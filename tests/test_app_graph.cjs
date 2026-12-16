const fs = require('fs'), vm = require('vm'), assert = require('node:assert/strict');
const presets = JSON.parse(fs.readFileSync('web/model_presets.json'));
const messages = require('./ui_source.cjs')('web/app_messages.js').replace(/^import .*$/gm,'').replaceAll('export ', '');
const source = messages + '\n' + fs.readFileSync('web/app_graph.js','utf8').replace(/^import .*$/gm, '').replaceAll('export ','') + '\nthis.subject={Workspace,widget,setValue,ancestorPrompt,executionNodes};';
const context = {structuredClone}; vm.createContext(context); vm.runInContext(source,context);
const {Workspace,widget,setValue,ancestorPrompt,executionNodes} = context.subject;
class Graph {
  constructor(){this.extra={};this.nodes=[];this.links={};this.serial=0;this.next=0;}
  add(n){n.id=++this.next;n.graph=this;this.nodes.push(n);}
  getNodeById(id){return this.nodes.find(n=>n.id===id);}
  change(){}
}
// Deliberately small node doubles test routing state, not native socket types.
// Typed closures are additionally checked against the installed /object_info.
function createNode(type) {
  const values = Object.assign({}, ...presets.map(p=>p.settings), {
    character_count:2,scene_json:'{"width":1024,"height":1024,"people":[]}',drawing:'{"version":1,"width":768,"height":1024,"layers":{}}',
    pose_control:'auto',pose_strength:1,pose_start:0,pose_end:1,layout_method:'auto',width:1024,height:1024,cfg:4,filename_prefix:'ComfyUI',prompt:'keep common prompt',value:'',lora_name:'None',name:'anima_3dpose_6200.safetensors'
  });
  if(type==='RSUnifiedCameraControl') values.camera_mode='merged_lora_only';
  if(['RSMultiCharacterSampler','RSMultiCharacterProgressiveSampler','RSMultiCharacterDetailer'].includes(type)) values.anima_boost=false;
  if(['RSMultiCharacterSampler','RSMultiCharacterProgressiveSampler'].includes(type)) Object.assign(values,{snapref_adapter:'auto',snapref_two_characters:false});
  if(type==='RSMultiCharacterLoRA') values.lora_application_mode='precision';
  if(type==='RSMultiCharacterReference') Object.assign(values,{anima_method:'reference_frame',moss_method:'native_edit',moss_fidelity:1,enabled:true,strength:1});
  if(type==='RSAnimaSnapRefStyle') Object.assign(values,{enabled:true,strength:.8});
  for(let i=1;i<=10;i++) Object.assign(values,{['character'+i+'_kind']:'character',['character'+i+'_enable']:true,['character'+i+'_lora']:'None',['character'+i+'_lora_strength']:1});
  const inputs=['building_pipe','base_prompt','model','clip','vae','images','image','scene_json','model_patch','character_pipe','detectors','tagger',...Array.from({length:10},(_,i)=>'character'+(i+1))];
  if(type==='RSMultiCharacterReference') inputs.push('pose_image','reference_mask');
  const options={name:['anima_3dpose_6200.safetensors'],snapref_adapter:['auto','v3','v3_fp8']};
  return {type,widgets:Object.entries(values).map(([name,value])=>({name,value,options:{values:options[name]}})),
    inputs:inputs.map(name=>({name,link:null})),outputs:(type==='RSUnifiedCameraControl'
      ? ['building_pipe','prompt','camera_prompt','model']
      : ['result','pose_image','scene_json','character_pipe']).map(name=>({name})),
    disconnectInput(i){delete this.graph.links[this.inputs[i].link];this.inputs[i].link=null;},
    connect(a,to,b){to.disconnectInput(b);const id=++this.graph.serial;this.graph.links[id]={origin_id:this.id,origin_slot:a,target_id:to.id,target_slot:b};to.inputs[b].link=id;}};
}
const graph=new Graph(),w=new Workspace(graph,createNode,presets).initialize();
assert.equal(w.node('camera').type,'RSUnifiedCameraControl');
assert.equal(widget(w.node('camera'),'camera_mode').value,'prompt_only');
setValue(w.node('camera'),'camera_mode','camera_and_lora');
w.initialize();assert.equal(widget(w.node('camera'),'camera_mode').value,'camera_and_lora');
const legacyGraph=new Graph(),legacyWorkspace=new Workspace(legacyGraph,createNode,presets);
const legacyCamera=legacyWorkspace.node('camera','RSCameraControl');
legacyWorkspace.initialize(); assert.equal(legacyWorkspace.node('camera'),legacyCamera);
const brokenGraph=new Graph(),brokenWorkspace=new Workspace(brokenGraph,createNode,presets);
brokenWorkspace.node('camera','SaveImage');
assert.throws(()=>brokenWorkspace.initialize(),/replaced/);
function model(profile,preset,pose){return {id:profile,name:profile,profile,preset,category:'checkpoints',missing:[],capabilities:{family:profile,reference:true,layout:profile==='moss'?'moss_native':'regional',pose,pose_reference:false,pose_progressive:false}};}
const anima=model('anima','anima_points','lllite'),moss=model('moss','moss_base','scene_adapter'),krea=model('krea2','krea2','scene_adapter');
function closure(){const prompt={};for(const n of graph.nodes){const inputs=Object.fromEntries(n.widgets.map(w=>[w.name,w.value]));for(const input of n.inputs)if(input.link!=null){const l=graph.links[input.link];inputs[input.name]=[String(l.origin_id),l.origin_slot];}prompt[n.id]={class_type:n.type,inputs};}return ancestorPrompt(prompt,w.node('save').id);}
w.select(anima);w.state.globalLora=true;setValue(w.sample(),'cfg',3.75);const scene=widget(w.node('pose'),'scene_json').value;
setValue(w.sample(),'anima_boost',true);
w.switchSampler(true);assert.equal(widget(w.sample(),'anima_boost').value,true);
w.switchSampler(false);
w.state.camera=true;w.route();assert.equal(widget(w.node('common_prompt'),'value').value,widget(w.sample(),'prompt').value,'camera must receive the common scene caption');
const samplerModelLink = () => graph.links[w.sample().inputs.find(i=>i.name==='model').link];
assert.equal(samplerModelLink().origin_id,w.node('camera').id);
assert.equal(samplerModelLink().origin_slot,3);
w.state.camera=false;w.route();assert.equal(samplerModelLink().origin_id,w.node('checkpoint').id);
w.state.camera=true;w.route();
w.select(moss);assert.equal(w.state.globalLora,false);setValue(w.sample(),'cfg',1.5);
assert.equal(widget(w.sample(),'anima_boost').value,false);
setValue(w.sample(),'anima_boost',true);w.route();
assert.equal(widget(w.sample(),'layout_method').value,'moss_native','boost preserves the selected layout');
w.state.mossRegional=true;w.route();w.switchSampler(true);
assert.equal(closure()[w.sample().id].inputs.anima_boost,true);
assert.equal(closure()[w.sample().id].inputs.layout_method,'regional');
w.switchSampler(false);
w.select(anima);assert.equal(w.state.globalLora,true);assert.equal(widget(w.sample(),'cfg').value,3.75);assert.equal(widget(w.node('pose'),'scene_json').value,scene);
assert.equal(closure()[w.sample().id].inputs.anima_boost,true);
w.state.detail=true;w.route();assert(Object.values(closure()).some(n=>n.class_type==='RSMultiCharacterTaggerLoader'),'multiple characters automatically require matching');
assert.equal(closure()[w.node('detail').id].inputs.anima_boost,false,'sampler boost is independent of detailer boost');
setValue(w.node('detail'),'anima_boost',true);
setValue(w.node('detail'),'cfg',3.5);w.select(moss);assert.equal(widget(w.node('detail'),'cfg').value,presets.find(p=>p.id===moss.preset).settings.cfg);
assert.equal(widget(w.sample(),'anima_boost').value,true);
assert.equal(widget(w.sample(),'layout_method').value,'regional');
w.state.mossRegional=false;w.route();
assert.equal(closure()[w.node('detail').id].inputs.anima_boost,false);
w.select(anima);assert.equal(widget(w.node('detail'),'cfg').value,3.5,'detail settings restore for their model');
assert.equal(closure()[w.node('detail').id].inputs.anima_boost,true);
setValue(w.node('prompt'),'character_count',1);w.route();assert(!Object.values(closure()).some(n=>n.class_type==='RSMultiCharacterTaggerLoader'),'unused matching is excluded from one-character execution');
w.state.detail=false;w.state.refs={3:true};w.route();assert(!Object.values(closure()).some(n=>n.class_type==='RSMultiCharacterReference'),'hidden slots must not execute');
assert.equal(executionNodes(graph,w.node('save').id).length,Object.keys(closure()).length,'widget callbacks follow only active ancestors');
w.state.refs={1:true};w.state.pose=true;
setValue(w.node('prompt'),'character_count',2);
for (const profile of [krea,moss]) {
  w.select(profile);
  const ref=w.node('ref1'), pose=w.node('pose');
  setValue(pose,'pose_control','auto');
  assert.match(w.issues()[0],new RegExp(`${profile.profile}:.*masks_only.*turn off image references`));
  assert.doesNotMatch(w.issues()[0],/Anima|SnapRef|Reference Frame v2/);
  assert(w.state.refs[1] && w.state.pose,'conflicting user work must remain available');
  assert.equal(widget(w.sample(),'layout_method').value,'regional');
  setValue(ref,'strength',0); w.route(); assert.equal(w.issues().length,0);
  assert.equal(widget(w.sample(),'layout_method').value,profile.capabilities.layout);
  setValue(ref,'strength',1); w.route();
  setValue(ref,'enabled',false); assert.equal(w.issues().length,0);
  setValue(ref,'enabled',true);
  setValue(w.node('prompt'),'character1_enable',false); assert.equal(w.issues().length,0);
  setValue(w.node('prompt'),'character1_enable',true);
  setValue(pose,'pose_control','masks_only'); assert.equal(w.issues().length,0);
  setValue(ref,'anima_method','snapref'); assert.match(w.issues()[0],/anima_method.*reference_frame/);
  setValue(ref,'anima_method','reference_frame'); assert.equal(w.issues().length,0);
  setValue(pose,'pose_control','auto');
}
w.select(moss);
w.state.refs={1:true, 2:true};w.route();
const mossRef1=w.node('ref1'), mossRef2=w.node('ref2');
setValue(w.node('pose'),'pose_control','masks_only');
setValue(mossRef1,'moss_method','snapref_moss');w.route();
assert.match(w.issues()[0],/same method/);
setValue(mossRef2,'moss_method','snapref_moss');
setValue(mossRef1,'moss_fidelity',0.75);w.route();
assert.equal(w.issues().length,0);
assert.equal(widget(w.sample(),'layout_method').value,'regional');
assert.deepEqual(closure()[mossRef1.id].inputs.reference_mask,[String(w.node('image1').id), 1]);
setValue(w.node('pose'),'pose_control','auto');w.route();
assert.equal(widget(w.sample(),'layout_method').value,'moss_native');
assert.equal(w.issues().length,0);
const loras=w.node('loras'), characterPrompt=w.node('prompt');
setValue(loras,'lora_application_mode','token');w.route();
assert.equal(widget(w.sample(),'layout_method').value,'moss_native');
setValue(loras,'character1_lora','character.safetensors');w.route();
assert.equal(widget(w.sample(),'layout_method').value,'regional');
assert.equal(w.issues().length,0);
assert.equal(closure()[loras.id].inputs.lora_application_mode,'token');
setValue(loras,'character1_lora_strength',0);w.route();
assert.equal(widget(w.sample(),'layout_method').value,'moss_native');
setValue(loras,'character1_lora_strength',1);
setValue(characterPrompt,'character1_enable',false);w.route();
assert.equal(widget(w.sample(),'layout_method').value,'moss_native');
setValue(characterPrompt,'character1_enable',true);
const freshModel={...anima,id:'fresh-anima'};
w.select(freshModel);
assert.equal(widget(loras,'lora_application_mode').value,'precision');
w.select(moss);
assert.equal(widget(loras,'lora_application_mode').value,'token');
assert.equal(widget(w.sample(),'layout_method').value,'regional');
setValue(loras,'lora_application_mode','precision');w.route();
assert.equal(widget(w.sample(),'layout_method').value,'moss_native');
w.select(anima);
assert.equal(widget(mossRef1,'moss_method').value,'native_edit');
assert.equal(closure()[mossRef1.id].inputs.reference_mask,undefined);
w.select(moss);
assert.equal(widget(mossRef1,'moss_method').value,'snapref_moss');
assert.equal(widget(mossRef1,'moss_fidelity').value,0.75);
w.state.refs={};w.state.progressive=true;w.route();assert(w.issues().length);
setValue(w.node('pose'),'pose_control','masks_only');assert(!w.issues().length,'masks-only permits progressive sampling');
w.state.progressive=false;w.state.refs={};w.select(anima);w.state.pose=true;w.route();
const poseClosure=Object.values(closure()).map(n=>n.class_type);
assert(poseClosure.includes('RSMultiCharacterPose3D'));
for(const type of ['AnimaLLLiteApply','ModelPatchLoader','RS3DPoseAdapter'])assert(!poseClosure.includes(type),'no external pose MODEL nodes: '+type);
assert.equal(poseClosure.filter(n=>n==='RSMultiCharacterPose3D').length,1);
w.state.refs={1:true};
setValue(w.node('pose'),'pose_control','auto');w.route();
assert(w.issues().length,'the pilot reference and LLLite conflict');
for (const method of ['snapref','snapref_char','reference_frame_v2']) {
  setValue(w.node('ref1'),'anima_method',method);
  assert.deepEqual(Array.from(w.issues()),[],method+' can use LLLite');
}
setValue(w.node('ref1'),'anima_method','role_kv_v3');
w.state.referencePoses={1:true};w.route();
const poseInput=() => closure()[w.node('ref1').id].inputs.pose_image;
assert.equal(poseInput()[0],String(w.node('referencePose1').id));
setValue(w.node('ref1'),'anima_method','snapref');w.route();
assert.equal(poseInput(),undefined);
setValue(w.node('ref1'),'anima_method','role_kv_v3');w.route();
assert.equal(poseInput()[0],String(w.node('referencePose1').id));
w.state.refs={};w.route();
w.state.snaprefStyle=true; w.route();
const sharedStyle = w.node('snapref_style');
assert.equal(closure()[sharedStyle.id].inputs.image[0], String(w.node('snapref_style_image').id));
assert.equal(closure()[w.node('finalize').id].inputs.building_pipe[0], String(sharedStyle.id));
assert.equal(w.issues().length, 0, 'style alone needs no character reference');
w.state.refs={1:true}; w.route();
assert.match(w.issues()[0], /set every active character reference/);
setValue(w.node('ref1'),'anima_method','snapref_char'); w.route();
assert.equal(w.issues().length, 0, 'Mix can use Anima 2B LLLite');
w.state.refs={}; w.select(moss);
assert.equal(closure()[sharedStyle.id], undefined, 'the Anima style node is excluded from other model routes');
w.select(anima);
assert.ok(closure()[sharedStyle.id], 'switching back retains the reference');
w.state.snaprefStyle=false; w.route();
assert.equal(closure()[sharedStyle.id], undefined);
w.state.pose=false;w.state.progressive=false;w.state.masks=true;
const korean = (key, values) => context.workspaceText(key, values, 'ko-KR');
setValue(w.node('masks'), 'drawing', '{"layers":{}}');
assert.match(w.issues()[0], /Select a character number and paint/);
assert.match(w.issues(korean)[0], /영역을 그리/);
setValue(w.node('masks'), 'drawing', 'broken');
assert.match(w.issues()[0], /Could not read the mask drawing/);
assert.match(w.issues(korean)[0], /드로잉 데이터를 확인/);
setValue(w.node('masks'), 'drawing', '{"layers":{}}');
setValue(w.node('save'),'filename_prefix','My_Custom_Output');
w.initialize();assert.equal(widget(w.node('save'),'filename_prefix').value,'My_Custom_Output','reopening must retain the custom output prefix');
const persisted=graph.extra.rs_workspace;assert.equal(new Workspace(graph,createNode,presets).state,persisted);
// Frontends/extensions can expose serializable widget values through Vue Proxy.
// Native structuredClone rejects a Proxy even when its contents are plain JSON.
const reactiveSettings=new Proxy({selected:['a', 'b'], nested:new Proxy({enabled:true},{})},{});
assert.throws(()=>structuredClone(reactiveSettings),{name:'DataCloneError'});
w.sample().widgets.push({name:'extension_settings',value:reactiveSettings});
w.remember();
const snapshot=w.state.perModel[w.state.modelId].sampler.extension_settings;
assert.equal(JSON.stringify(snapshot),JSON.stringify(reactiveSettings));
reactiveSettings.selected.push('c');
assert.equal(snapshot.selected.length,2,'saved model settings must not alias reactive widgets');
w.select(moss);w.select(anima);
assert.equal(widget(w.sample(),'extension_settings').value.selected.length,3,'model switches retain JSON widget contents');
const workspacePanel = fs.readFileSync('web/app_workspace.js','utf8')
  .replace(/^import .*$/gm,'').replaceAll('import.meta.url', "'https://example.test/workspace.js'");
// Keep the canvas controls accessible even when the minimap is open.
{
  let extension, locale = 'ko';
  const body = [];
  vm.runInNewContext(workspacePanel, {
    app:{registerExtension(ext){extension=ext;}, extensionManager:{setting:{get:()=>locale}}},
    api:{addEventListener(){}}, URL, workspaceText:context.workspaceText,
    document:{createElement:()=>({}), head:{append(){}}, body:{append:node=>body.push(node)}},
  });
  extension.setup();
  assert.equal(body.length,0,'Workspace must not mount a floating launcher');
  const command = extension.commands.find(c=>c.id==='rs-model-workspace');
  assert.ok(extension.menuCommands.some(m=>m.path[0]==='Edit' && m.commands.includes(command.id)));
  for (locale of ['ko','en','ja','zh','zh-TW']) {
    const items = extension.getCanvasMenuItems();
    assert.equal(items.length,1);
    assert.equal(items[0].content,context.workspaceText('menuTitle',{},locale));
    assert.equal(items[0].content,command.label());
    assert.equal(items[0].callback,command.function);
  }
}
const panelContext = {app:{registerExtension(){}}, widget, workspaceText:context.workspaceText};
vm.runInNewContext(workspacePanel + `
  section = (title, panel) => panel;
  fields = (node, panel, names) => { panel.names = names; };
  mountEditor = (node, name, panel) => panel.editors.push(name);
  this.controls = cameraControls;`, panelContext);
const cameraPanelNode = {type:'RSUnifiedCameraControl',widgets:[
  {name:'camera_mode',value:'merged_lora_only'}, {name:'azimuth',value:60},
  {name:'lora_strength',value:.8}, {name:'rs_camera_editor',element:{}}]};
const compactPanel = {editors:[]}; panelContext.controls(cameraPanelNode, compactPanel);
assert.deepEqual(Array.from(compactPanel.names),['camera_mode','enabled','lora_strength']);
assert.equal(compactPanel.editors.length,0);
cameraPanelNode.widgets[0].value = 'prompt_only'; cameraPanelNode.widgets[2].hidden = true;
const promptPanel = {editors:[]}; panelContext.controls(cameraPanelNode, promptPanel);
assert(promptPanel.names.includes('azimuth') && !promptPanel.names.includes('lora_strength'));
assert.deepEqual(promptPanel.editors,['rs_camera_editor']);

// Exercise the actual Workspace controls and inspect what the sampler receives.
const controls = [], snapPanel = {
  app:{graph,registerExtension(){}},widget,setValue,workspaceText:context.workspaceText,owner:w,
  document:{createElement(tag) {
    const element = {tag,children:[],dataset:{},append(child){this.children.push(child);},
      setAttribute(){},addEventListener(key,callback){this[key]=callback;}};
    controls.push(element); return element;
  }},
};
vm.runInNewContext(workspacePanel + '\nworkspace = owner; this.draw = snapRefControls;',snapPanel);
function snapControls() {
  controls.length = 0; snapPanel.draw();
  return Object.fromEntries(controls.filter(c=>c.dataset.widget).map(c=>[c.dataset.widget,c]));
}
const samplerInputs = () => closure()[w.sample().id].inputs;
w.state.masks=false; w.state.snaprefStyle=true; w.state.refs={}; w.route();
const styleOnly = snapControls();
assert.deepEqual(styleOnly.snapref_adapter.children.map(o=>o.value),['auto','v3','v3_fp8']);
assert.equal(styleOnly.snapref_two_characters,undefined);
styleOnly.snapref_adapter.value='v3'; styleOnly.snapref_adapter.change();
setValue(w.sample(),'snapref_two_characters',true); w.route();
assert.equal(samplerInputs().snapref_adapter,'v3','Style can use v3 without a character picture');
assert.equal(samplerInputs().snapref_two_characters,false,'Style ignores stale two-character settings');
w.state.refs={1:true}; setValue(characterPrompt,'character_count',3); w.route();
const oneRef=snapControls();
assert.ok(controls.some(c=>c.textContent?.includes('2girls')));
oneRef.snapref_adapter.value='auto'; oneRef.snapref_adapter.change();
oneRef.snapref_two_characters.checked=true; oneRef.snapref_two_characters.change(); w.route();
assert.equal(samplerInputs().snapref_adapter,'auto');
assert.equal(samplerInputs().snapref_two_characters,true,'one reference and extra prompt-only slots are allowed');
w.state.refs[2]=true; setValue(w.node('ref2'),'anima_method','snapref'); w.route();
assert.equal(samplerInputs().snapref_two_characters,true,'Mix excludes the shared style from the reference count');
assert.ok(closure()[sharedStyle.id]);
setValue(w.sample(),'snapref_adapter','v3_fp8'); w.switchSampler(true);
assert.equal(samplerInputs().snapref_adapter,'v3_fp8');
assert.equal(snapControls().snapref_two_characters.checked,true);
w.switchSampler(false); w.select(moss);
assert.deepEqual(snapControls(),{});
assert.equal(samplerInputs().snapref_adapter,'auto');
assert.equal(samplerInputs().snapref_two_characters,false);
w.select(model('anima29','anima_points',null));
assert.equal(snapControls().snapref_two_characters.checked,false);
assert.equal(samplerInputs().snapref_adapter,'auto');
w.select(anima);
assert.equal(samplerInputs().snapref_adapter,'v3_fp8');
assert.equal(samplerInputs().snapref_two_characters,true,'returning to Anima restores its choices');
w.state.refs[3]=true; w.route();
setValue(w.node('ref3'),'anima_method','snapref'); setValue(w.sample(),'snapref_two_characters',true); w.route();
assert.equal(snapControls().snapref_two_characters,undefined);
assert.ok(controls.some(c=>c.textContent?.includes('3 active character images')));
assert.equal(samplerInputs().snapref_two_characters,false);
assert.equal(samplerInputs().snapref_adapter,'v3_fp8','large scenes can still use the v3 adapter');
for (const [node,name,off,on] of [[w.node('ref3'),'strength',0,1],[w.node('ref3'),'enabled',false,true],
    [characterPrompt,'character3_enable',false,true],[characterPrompt,'character3_kind','text','character'],
    [characterPrompt,'character_count',2,3]]) {
  setValue(node,name,off); w.route(); assert.ok(snapControls().snapref_two_characters,name);
  if (off==='text') assert.equal(closure()[w.node('ref3').id],undefined);
  setValue(node,name,on);
}
w.state.refs={1:true,2:true}; setValue(w.node('ref2'),'anima_method','reference_frame'); w.route();
assert.equal(snapControls().snapref_two_characters,undefined,'mixed reference backends cannot use two-character mode');
console.log('App graph: model restoration, mandatory tagger, inactive-slot exclusion, combination gates and persistence passed.');
