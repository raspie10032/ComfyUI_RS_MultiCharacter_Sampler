const fs = require("node:fs"), vm = require("node:vm"), assert = require("node:assert/strict");
class Mix {}
vm.runInNewContext(fs.readFileSync("web/snapref_strengths.js", "utf8").replace(/^import .*$/m, ""), {
    app: {registerExtension(ext) {ext.beforeRegisterNodeDef(Mix, {name:"RSSnapRefMix"});}}
});
function load(mode, links=[], overrides={}) {
    const node = new Mix();
    const widgets = {};
    node.inputs = links.map((name,link)=>({name,link}));
    node.widgets = Object.entries({target:"moss_v4", moss_mode:mode, style_share:.35,
        character_strength:1, style_strength:1, role_1:"char", role_2:"style",
        weight_1:1, weight_2:1, ...overrides}).map(([name,value])=>widgets[name]={name,value,type:"number"});
    node.onNodeCreated();
    node.onConfigure();
    return [node,widgets];
}
const [node,w] = load("Character & Style");
assert.equal(w.style_share.value,-1);
assert.equal(w.style_share.hidden,true);
assert.equal(w.character_strength.value,.65);
assert.equal(w.style_strength.value,.35);
w.moss_mode.value="Style";
node.onWidgetChanged();
assert.equal(w.style_strength.hidden,true);
w.moss_mode.value="Mix";
node.onWidgetChanged();
assert.equal(w.style_strength.type,"number");
assert.equal(load("Mix",["image_1"])[1].character_strength.value,1);
assert.equal(load("Mix",["image_1","image_2"])[1].character_strength.value,.65);
assert.equal(load("Mix",["image_1","image_2"],{weight_2:0})[1].character_strength.value,1);
assert.equal(load("Mix",["image_1","role_1"])[1].style_share.value,.35);
assert.equal(load("Mix",["style_share"])[1].style_share.value,.35);
assert.equal(load("Mix",[],{style_share:-1,style_strength:1.8})[1].style_strength.value,1.8);
