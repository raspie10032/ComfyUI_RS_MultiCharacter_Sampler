const fs = require('fs'), vm = require('vm'), assert = require('node:assert/strict');
const source = require("./ui_source.cjs")('web/detailer.js').replace(/^import [^\r\n]*\r?\n/gm, '');
let extension;
vm.runInNewContext(source, {
  app: { registerExtension(e) { extension = e; }, ui: { settings: { getSettingValue() { return 'en'; } } } },
  ComfyWidgets: { STRING(node, name) { const widget = {name, type:'text', options:{}, inputEl:{}}; node.widgets.push(widget); return {widget}; } }
});
function nodeClass(values) { return class {
  constructor() { this.widgets = Object.entries(values).map(([name,value]) => ({name,value,type:'combo', computeSize:()=>[300,30],inputEl:{hidden:false}})); this.size=[400,500]; this.inputs=[]; }
  computeSize() { return [400,100]; } setSize(size) { this.size=size; } setDirtyCanvas() {}
}; }
(async () => {
  const Detail = nodeClass({denoise:.35,seed:1,control_after_generate:'fixed',autosave:true,
    show_advanced:false,steps:20,crop_factor:3,save_format:'PNG',webp_quality:90,
    close_up_i2i:false,close_up_width:768,close_up_height:768,close_up_refine_prompt:true,
    auto_detector_prompt:false,detector_prompt_overrides:'',anima_boost:false});
  Detail.prototype.addOutput = function (name, type) { this.outputs.push({name, type}); };
  await extension.beforeRegisterNodeDef(Detail,{name:'RSMultiCharacterDetailer'});
  const detail = new Detail(); detail.onNodeCreated(); const widget = name=>detail.widgets.find(w=>w.name===name);
  assert.equal(widget('denoise').type,'combo'); assert.equal(widget('steps').hidden,true);
  assert.equal(widget('anima_boost').hidden,undefined);
  widget('show_advanced').value=true; widget('show_advanced').callback(); assert.equal(widget('steps').type,'combo'); assert.equal(widget('webp_quality').hidden,true);
  widget('save_format').value='WebP lossy'; widget('save_format').callback(); assert.equal(widget('webp_quality').type,'combo');
  widget('show_advanced').value=false; detail.onConfigure(); assert.equal(widget('steps').value,20); assert.equal(widget('steps').hidden,true);
  assert.equal(widget('close_up_i2i').hidden,undefined);
  assert.equal(widget('close_up_width').hidden,true);
  widget('close_up_i2i').value=true; widget('close_up_i2i').callback();
  for (const name of ['close_up_width','close_up_height','close_up_refine_prompt','crop_factor']) {
    assert.equal(widget(name).type,'combo');
  }
  detail.outputs=[{name:'image'},{name:'edited_mask'},{name:'character_pipe'},{name:'region_report'}];
  const interimValues = detail.widgets.slice(0,10).map(w=>w.value);
  detail.onConfigure({inputs:[{name:'anima_boost'}],widgets_values:interimValues});
  assert.equal(widget('close_up_i2i').value,false);
  assert.equal(widget('anima_boost').value,true);
  assert.equal(detail.outputs[4].name,'close_up');
  widget('close_up_i2i').value=true;
  widget('close_up_width').value=1024;
  detail.outputs[4].links=[100];
  detail.onConfigure({inputs:[{name:'close_up_i2i'}],widgets_values:detail.widgets.slice(0,15).map(w=>w.value)});
  assert.equal(widget('close_up_i2i').value,true);
  assert.equal(widget('close_up_width').value,1024);
  assert.deepEqual(detail.outputs[4].links,[100]);
  assert.equal(detail.outputs.length,5);
  const Loader=nodeClass({face_segm_model:'segm/face.pt',show_optional_models:false,face_bbox_model:'bbox/face.pt',sam_model:'sam.pt'});
  await extension.beforeRegisterNodeDef(Loader,{name:'RSMultiCharacterDetectionLoader'});
  const loader=new Loader(); loader.onNodeCreated(); const get=name=>loader.widgets.find(w=>w.name===name);
  assert.match(get('rs_detector_plan').value,/SEGM only/); assert.equal(get('face_bbox_model').hidden,true); assert.equal(get('face_bbox_model').value,'bbox/face.pt');
  get('face_segm_model').value='OFF'; get('face_segm_model').callback(); assert.match(get('rs_detector_plan').value,/BBOX \+ SAM/);
  get('sam_model').value='None'; loader.onConfigure(); assert.equal(get('sam_model').value,'OFF'); assert.match(get('rs_detector_plan').value,/rectangles/);
  loader.inputs.push({name:'face_segm_model',link:2}); loader.onConnectionsChange(); assert.match(get('rs_detector_plan').value,/resolved when/);
  assert.equal(get('rs_detector_plan').serializeValue(),undefined); assert.equal(loader.widgets.length,5);
  console.log('Detailer folds preserve values/order; loader precedence/off/link explanations and nonserialized status passed');
})().catch(e=>{console.error(e);process.exitCode=1;});
