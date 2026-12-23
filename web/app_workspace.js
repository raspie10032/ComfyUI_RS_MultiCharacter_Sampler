// SPDX-License-Identifier: GPL-3.0-only
import {workspaceText, WorkspaceError} from './app_messages.js';
import {modelCapabilityNote, wildcardErrorMessage} from './app_diagnostics.js';
import {app} from '../../scripts/app.js';
import {api} from '../../scripts/api.js';
import {Workspace, widget, setValue, ancestorPrompt, executionNodes} from './app_graph.js';
import {promptFields, restoreTemplates, resolvePrompts, expandedPrompt} from './app_wildcards.js';
import {attachAutocomplete, setWildcardNames, isPromptWidget} from './prompt_autocomplete.js';
import {poseSceneIsRandom} from './pose3d.js';

function t(key, values) {
    const locale = app.extensionManager?.setting?.get?.('Comfy.Locale') ?? globalThis.navigator?.language;
    return workspaceText(key, values, locale);
}

let overlay, workspace, models = [], currentTab = 'characters', mounted = [], activePrompt, busy = false, runningWorkspace;
let wildcardFiles = [], wildcardPreview, fieldDisposers = [];
const el = (tag, text, parent, cls) => {
    const node = document.createElement(tag); if (text != null) node.textContent = text;
    if (cls) node.className = cls; parent?.append(node); return node;
};
function button(text, parent, callback) {
    const b = el('button', text, parent); b.type = 'button';
    b.onclick = () => Promise.resolve().then(callback).catch(report); return b;
}
function report(error) {
    if (error?.stack) console.error('RS Workspace:', error);
    const message = error instanceof WorkspaceError ? t(error.key, error.values) : error?.message ?? String(error);
    if (overlay) overlay.querySelector('.rs-app-status').textContent = message;
    else app.extensionManager?.toast?.add({severity: 'error', summary: 'RS Workspace', detail: message, life: 10000});
}
function change(node, name, value) {
    app.graph.beforeChange?.();
    try { setValue(node, name, value); app.graph.change?.(); }
    finally { app.graph.afterChange?.(); }
}
function restoreDOM() {
    for (const dispose of fieldDisposers) dispose();
    fieldDisposers = [];
    for (const {element, marker, style, cleanup} of mounted) {
        cleanup?.();
        if (marker.parentNode) marker.replaceWith(element);
        if (style == null) element.removeAttribute('style'); else element.setAttribute('style', style);
    }
    mounted = [];
}
function mountEditor(node, name, parent, minHeight = 350) {
    const w = widget(node, name), element = w?.element;
    if (!element) { el('p', t('editorLoading'), parent); return; }
    const marker = document.createComment('RS workspace editor'); element.before(marker);
    mounted.push({element, marker, style: element.getAttribute('style')});
    const host = el('div', null, parent, 'rs-app-editor'); host.append(element);
    element.style.cssText = `position:relative!important;transform:none!important;width:100%!important;height:auto!important;min-height:${minHeight}px;display:block!important;visibility:visible!important;`;
}
function choices(w) { const values = w.options?.values; return typeof values === 'function' ? values() : values; }
function field(node, name, parent, label) {
    const w = widget(node, name); if (!w || w.serialize === false || w.type === 'button') return;
    const slot = node.inputs?.find(input => input.widget?.name === name || input.name === name);
    const fieldLabel = label ?? [w.label, slot?.label, slot?.localized_name].find(text => text && text !== name)
        ?? name.replaceAll('_', ' ');
    const row = el('label', null, parent, 'rs-app-field'); el('span', fieldLabel, row);
    const options = choices(w); let input;
    if (Array.isArray(options)) {
        input = el('select', null, row);
        let optionLabels;
        if (node.type === 'RSMultiCharacterPrompt' && /^character\d+_kind$/.test(name)) {
            optionLabels = {character: 'kindCharacter', text: 'kindText'};
        } else if (node.type === 'RSMultiCharacterLoRA' && name === 'lora_application_mode') {
            optionLabels = {normal: 'loraNormal', precision: 'loraPrecision', token: 'loraToken'};
        } else if (node.type === 'RSMultiCharacterReference' && name === 'moss_method') {
            optionLabels = {native_edit: 'mossNativeEdit', snapref_moss: 'snaprefMoss',
                snapref_moss_v4: 'snaprefMossV4', snapref_moss_v4_fp8: 'snaprefMossV4Fp8'};
        } else if (node.type === 'RSMultiCharacterReference' && name === 'anima_method') {
            optionLabels = {snapref: 'snapRefCharacterStyle', snapref_char: 'snapRefCharacter'};
        } else if (name === 'snapref_adapter') {
            optionLabels = {auto: 'snapRefAuto', v3: 'snapRefBF16', v3_fp8: 'snapRefFP8'};
        }
        for (const value of options) {
            const caption = optionLabels && Object.hasOwn(optionLabels, value) ? t(optionLabels[value]) : String(value);
            const option = el('option', caption, input);
            option.value = String(value);
        }
        input.value = String(w.value);
    } else if (typeof w.value === 'boolean') {
        input = el('input', null, row); input.type = 'checkbox'; input.checked = w.value;
    } else if (typeof w.value === 'number') {
        input = el('input', null, row); input.type = 'number'; input.value = w.value;
        input.step = 'any'; if (Number.isFinite(w.options?.min)) input.min = w.options.min;
        if (Number.isFinite(w.options?.max)) input.max = Math.min(w.options.max, Number.MAX_SAFE_INTEGER);
    } else if (typeof w.value === 'string') {
        // Retain listeners installed by Custom Scripts / Autocomplete-Plus.
        const original = w.inputEl ?? w.element;
        if (original?.tagName === 'TEXTAREA' && original.parentNode) {
            const marker = document.createComment('RS workspace prompt'); original.before(marker);
            mounted.push({element:original, marker, style:original.getAttribute('style')});
            input = original; row.append(input);
            input.style.cssText = 'position:relative!important;transform:none!important;width:100%!important;height:110px!important;display:block!important;visibility:visible!important;opacity:1!important;';
        } else input = el('textarea', null, row);
        input.value = w.value; input.rows = name === 'scene_json' || name === 'drawing' ? 5 : 3;
        if (name === 'prompt' || name === 'negative_prompt' || (name === 'value' && /^text\d+$/.test(node.properties?.rs_workspace_role ?? ''))) {
            const dispose = attachAutocomplete(input, {native:input === original, eligible:() => isPromptWidget(node, name)});
            if (input !== original && dispose) fieldDisposers.push(dispose);
        }
    } else { row.remove(); return; }
    input.dataset.widget = name; input.title = w.options?.tooltip ?? name;
    const onChange = () => {
        try {
            let value = input.type === 'checkbox' ? input.checked : input.type === 'number' ? Number(input.value) : input.value;
            if (input.type === 'number' && (!input.checkValidity() || !Number.isFinite(value))) throw Error(t('range', {name}));
            change(node, name, value); wildcardPreview=null;
            if (currentTab === 'wildcards') overlay?.querySelector('.rs-app-wildcard-preview')?.remove();
            if (name === 'character_count') { if (workspace.model) workspace.route(); else workspace.characters(); render(); }
            else if (name.endsWith('_enable') || name.endsWith('_kind') || ['pose_control', 'pose_strength', 'lora_application_mode'].includes(name) || (node.type === 'RSMultiCharacterReference' &&
                ['anima_method', 'moss_method', 'strength', 'enabled'].includes(name))) { workspace.route(); render(); }
            else if (workspace.model?.profile === 'moss' && node.type === 'RSMultiCharacterLoRA' &&
                /^character\d+_lora(?:_strength)?$/.test(name)) { workspace.route(); render(); }
            else if (name === 'camera_mode') render();
        } catch (error) { report(error); }
    };
    input.addEventListener('change', onChange);
    const mount = mounted.find(item => item.element === input);
    if (mount) mount.cleanup = () => input.removeEventListener('change', onChange);
    return input;
}
function fields(node, parent, names) { for (const name of names ?? (node.widgets ?? []).map(w => w.name)) field(node, name, parent); }
function section(title, parent) { const box = el('section', null, parent, 'rs-app-card'); el('h3', title, box); return box; }
function advanced(node, parent, omit = []) {
    const details = el('details', null, parent); el('summary', t('advanced'), details);
    fields(node, details, (node.widgets ?? []).map(w => w.name).filter(n => !omit.includes(n)));
    return details;
}
function toggle(key, label, parent) {
    const row = el('label', null, parent, 'rs-app-toggle'), box = el('input', null, row);
    box.type = 'checkbox'; box.checked = !!workspace.state[key]; el('span', label, row);
    box.onchange = () => {
        try {
            if (key === 'progressive') workspace.switchSampler(box.checked);
            else { workspace.state[key] = box.checked; workspace.route(); }
            render();
        } catch (error) { report(error); }
    };
}
function modelNotice(parent) {
    const cap = workspace.model?.capabilities;
    if (!cap) return;
    const pose = cap.pose === 'lllite' ? 'Anima LLLite' : cap.pose === 'scene_adapter' ? t('familyAdapter', {family: cap.family}) : t('regionGuidance');
    const reference = cap.reference ? (cap.reference_method === 'frame' ? 'Anima Reference Frame' : t('modelReference')) : t('noReference');
    const layout = widget(workspace.sample(), 'layout_method')?.value ?? cap.layout;
    const layoutKey = {regional: 'layoutRegional', moss_native: 'layoutMoss'}[layout];
    el('p', t('modelSummary', {family: cap.family, pose, layout: layoutKey ? t(layoutKey) : layout, reference}), parent, 'rs-app-hint');
    if (cap.note) el('p', modelCapabilityNote(cap, t), parent);
}
function refreshValidation() {
    const issues = workspace.issues(t);
    const list = overlay.querySelector('.rs-app-issues');
    if (list) {
        list.replaceChildren();
        for (const issue of issues) el('p', issue, list, 'rs-app-error');
    }
    overlay.querySelector('[data-action="generate"]').disabled = busy || issues.length > 0;
}
function cameraControls(node, panel) {
    const unified = node.type === 'RSUnifiedCameraControl';
    const linkedMode = node.inputs?.some(input => input.name === 'camera_mode' && input.link != null);
    const compact = unified && !linkedMode && widget(node, 'camera_mode')?.value === 'merged_lora_only';
    const box = section(compact ? t('mergedLora') : t('cameraSettings'), panel);
    if (compact) {
        fields(node, box, ['camera_mode', 'enabled', 'lora_strength']);
        return;
    }
    for (const w of node.widgets ?? []) if (w.element) mountEditor(node, w.name, box);
    const names = unified ? node.widgets.filter(w => !w.hidden).map(w => w.name) : undefined;
    fields(node, box, names);
}
function render() {
    restoreDOM();
    const content = overlay.querySelector('.rs-app-content'); content.replaceChildren();
    const side = el('aside', null, content), main = el('main', null, content);
    const model = section(t('model'), side), select = el('select', null, model);
    select.setAttribute('aria-label', t('model')); el('option', t('chooseModel'), select).value = '';
    for (const item of models) { const option = el('option', `[${item.capabilities.family}] ${item.name}`, select); option.value = item.id; }
    select.value = workspace.state.modelId;
    select.onchange = () => { try { const m = models.find(m => m.id === select.value); if (m) { workspace.select(m); render(); } } catch (error) { report(error); } };
    modelNotice(model);
    el('div', null, model, 'rs-app-issues');
    const controls = section(t('controls'), side);
    const controlLabels = {
        pose: 'pose', masks: 'drawMasks', camera: 'camera', interaction: 'interaction',
        progressive: 'progressive', detail: 'detailer', globalLora: 'globalLora',
    };
    for (const [key, label] of Object.entries(controlLabels)) toggle(key, t(label), controls);
    el('p', t('modelHint'), side, 'rs-app-hint');
    const tabs = el('nav', null, main, 'rs-app-tabs');
    for (const id of ['characters', 'wildcards', 'layout', 'pose', 'camera', 'settings', 'results']) {
        const b = button(t(id), tabs, () => { currentTab = id; render(); });
        b.classList.toggle('selected', id === currentTab);
    }
    const panel = el('div', null, main, 'rs-app-panel');
    if (currentTab === 'characters') characters(panel);
    if (currentTab === 'wildcards') wildcards(panel);
    if (currentTab === 'layout') {
        const position = section(t('positionHeading'), panel);
        mountEditor(workspace.node('position'), 'rs_mc_position_editor', position);
        advanced(workspace.node('position'), position);
        if (workspace.state.masks) {
            const draw = section(t('maskHeading'), panel);
            draw.addEventListener('rs-mask-drawing-change', refreshValidation);
            mountEditor(workspace.node('masks'), 'rs_mc_mask_editor', draw); field(workspace.node('masks'), 'margin', draw);
        }
        el('p', t('maskHint'), panel);
    }
    if (currentTab === 'pose') {
        workspace.route();
        const box = section(t('poseScene'), panel), node = workspace.node('pose');
        if (workspace.state.pose && widget(node, 'pose3d_scene_picker')) {
            mountEditor(node, 'pose3d_scene_picker', box, 0);
        }
        const open = node.widgets?.find(w => w.type === 'button');
        if (open) button(t('openPose'), box, () => {
            const canvas = document.createElement('canvas');
            if (!canvas.getContext('webgl2')) throw Error(t('webgl'));
            return open.callback?.();
        });
        mountEditor(node, 'pose3d_import', box); mountEditor(node, 'pose3d_preview', box); mountEditor(node, 'pose3d_status', box);
        if (workspace.state.pose) {
            for (const name of ['pose_control', 'pose_strength', 'pose_start', 'pose_end', 'anima_pose_model']) field(node, name, box);
        }
        const extra = advanced(node, box, ['scene_wildcard', 'scene_seed']);
        if (workspace.state.pose) field(node, 'scene_seed', extra, t('poseSceneSeed'));
    }
    if (currentTab === 'camera') {
        cameraControls(workspace.node('camera'), panel);
        if (workspace.state.interaction) fields(workspace.node('interaction'), section(t('interactionSettings'), panel));
    }
    if (currentTab === 'settings') {
        const sample = workspace.sample(), box = section(t('sampling'), panel);
        const primary = ['prompt','negative_prompt','width','height','seed','steps','cfg','sampler_name','scheduler', 'start_scale'];
        field(sample, 'prompt', box, t('globalPrompt'));
        if (workspace.state.pose) {
            const pose = workspace.node('pose');
            if (poseSceneIsRandom(pose)) el('p', t('poseWildcardTags'), box, 'rs-app-hint');
            else {
                let tags;
                try { tags = JSON.parse(widget(pose, 'scene_json')?.value).action_tags; }
                catch { /* The pose editor reports invalid scene JSON. */ }
                if (Array.isArray(tags) && tags.length) {
                    el('p', t('poseActionTags', {tags: tags.join(', ')}), box, 'rs-app-hint');
                }
            }
        }
        fields(sample, box, primary.slice(1));
        const profile = workspace.model?.profile;
        if (profile === 'moss') toggle('mossRegional', t('mossRegional'), box);
        if (widget(sample, 'anima_boost')) {
            field(sample, 'anima_boost', box, t('modelBoost'));
            el('p', t('modelBoostWarning'), box, 'rs-app-hint');
        }
        const hidden = [...primary, 'anima_boost', 'snapref_adapter', 'snapref_two_characters'];
        if (profile === 'moss') hidden.push('layout_method');
        advanced(sample, box, hidden);
        if (workspace.state.globalLora) fields(workspace.node('global_lora'), section(t('globalLora'), panel));
        if (workspace.state.detail) {
            const d = section(t('detailSettings'), panel);
            const detail = workspace.node('detail');
            if (profile === 'anima' && widget(detail, 'anima_boost')) {
                field(detail, 'anima_boost', d, t('animaBoost'));
                el('p', t('modelBoostWarning'), d, 'rs-app-hint');
            }
            fields(detail, d, (detail.widgets ?? []).map(w => w.name).filter(name => name !== 'anima_boost'));
            fields(workspace.node('detectors'), d);
            if (workspace.count() <= 1) toggle('tagger', t('matchFaces'), d);
            if (workspace.node('tagger') && workspace.node('detail').inputs.some(input => input.name === 'tagger' && input.link != null)) {
                el('p', t('taggerHint'), d);
                fields(workspace.node('tagger'), d);
            }
        }
        fields(workspace.node('save'), section(t('save'), panel));
    }
    if (currentTab === 'results') renderResults(panel);
    refreshValidation();
    for (const control of content.querySelectorAll('input,select,textarea,button')) control.disabled = busy;
}
function referenceImage(image, label, box) {
    field(image, 'image', box, label);
    const upload = el('input', null, box); upload.type = 'file'; upload.accept = 'image/png,image/jpeg,image/webp';
    upload.setAttribute('aria-label', t('upload', {label}));
    upload.onchange = async () => {
        try {
            const file = upload.files?.[0]; if (!file) return;
            const body = new FormData(); body.append('image', file); body.append('type', 'input'); body.append('subfolder', 'RS_Workspace');
            const response = await api.fetchApi('/upload/image', {method:'POST', body});
            if (!response.ok) throw Error(t('uploadError', {status: response.status}));
            const result = await response.json(), name = [result.subfolder, result.name].filter(Boolean).join('/');
            const w = widget(image,'image'); if (Array.isArray(w.options?.values) && !w.options.values.includes(name)) w.options.values.push(name);
            change(image,'image',name); render();
        } catch (error) { report(error); }
    };
}
function snapRefControls(parent) {
    if (!workspace.supportsSnapRefStyle()) return;
    const box = section('SnapRef', parent), sampler = workspace.sample();
    if (field(sampler, 'snapref_adapter', box, t('snapRefAdapter'))) {
        const refs = workspace.activeReferences();
        if (workspace.supportsSnapRefPair(refs)) {
            field(sampler, 'snapref_two_characters', box, t('snapRefPair'));
            el('p', t('snapRefPairHint'), box, 'rs-app-hint');
        } else if (refs.length > 2) {
            el('p', t('snapRefPairLimit', {count: refs.length}), box, 'rs-app-error');
        } else {
            el('p', t('snapRefPairRequirements'), box, 'rs-app-hint');
        }
    }
    toggle('snaprefStyle', t('useSnapRefStyle'), box);
    if (workspace.state.snaprefStyle) {
        referenceImage(workspace.node('snapref_style_image'), t('referenceImage'), box);
        fields(workspace.node('snapref_style'), box, ['resolution','strength']);
    }
}
function characters(parent) {
    el('p', t('characterHint'), parent, 'rs-app-hint');
    field(workspace.node('prompt'), 'character_count', parent, t('regionCount'));
    const loras = workspace.node('loras'); field(loras, 'lora_application_mode', parent, t('loraMode'));
    snapRefControls(parent);
    for (let i = 1; i <= workspace.count(); i++) {
        const box = section(t('region', {number: i}), parent), prompt = workspace.node('prompt');
        field(prompt, `character${i}_enable`, box, t('enabled')); field(prompt, `character${i}_kind`, box, t('regionKind'));
        field(workspace.node(`text${i}`), 'value', box, widget(prompt, `character${i}_kind`).value === 'text' ? t('literalText') : t('characterPrompt'));
        for (const name of [`character${i}_lora`,`character${i}_lora_strength`,`character${i}_lora_clip_strength`]) field(loras, name, box);
        if (widget(prompt, `character${i}_kind`).value === 'text') continue;
        const ref = el('label', null, box, 'rs-app-toggle'), check = el('input', null, ref); check.type = 'checkbox'; check.checked = !!workspace.state.refs[i]; el('span',t('useReference'),ref);
        check.onchange = () => { try { workspace.state.refs[i] = check.checked; workspace.route(); render(); } catch (error) { report(error); } };
        if (check.checked) {
            const refNode = workspace.node(`ref${i}`);
            referenceImage(workspace.node(`image${i}`), t('referenceImage'), box);
            fields(refNode, box, ['resolution','strength']);
            if (workspace.model?.profile === 'moss') {
                field(refNode, 'moss_method', box, t('mossReferenceMethod'));
                if (widget(refNode, 'moss_method')?.value?.startsWith('snapref_moss')) {
                    field(refNode, 'moss_fidelity', box, t('snaprefFidelity'));
                } else if (widget(refNode, 'anima_method')?.value !== 'reference_frame') {
                    field(refNode, 'anima_method', box);
                }
            } else {
                field(refNode, 'anima_method', box);
            }
            if (['anima', 'anima29'].includes(workspace.model?.profile) &&
                widget(refNode, 'anima_method')?.value === 'role_kv_v3' &&
                refNode.inputs?.some(input => input.name === 'pose_image')) {
                const poseLabel = el('label', null, box, 'rs-app-toggle'), pose = el('input', null, poseLabel);
                pose.type = 'checkbox'; pose.checked = !!workspace.state.referencePoses?.[i];
                el('span', t('usePose'), poseLabel);
                pose.onchange = () => {
                    try {
                        (workspace.state.referencePoses ??= {})[i] = pose.checked;
                        workspace.route(); render();
                    } catch (error) { report(error); }
                };
                if (pose.checked) referenceImage(workspace.node(`referencePose${i}`), t('poseImage'), box);
            }
        }
    }
}
async function loadWildcards() {
    const response = await api.fetchApi('/rs_mc/app/wildcards');
    if (!response.ok) {
        const failure = await response.json().catch(() => null);
        throw Error(wildcardErrorMessage(failure, t, t('inventoryError', {status: response.status})));
    }
    wildcardFiles = (await response.json()).files; setWildcardNames(wildcardFiles);
}
function wildcards(parent) {
    const box = section(t('wildcardHeading'), parent);
    const enabled = el('label', null, box, 'rs-app-toggle'), check = el('input', null, enabled);
    check.type='checkbox'; check.checked=workspace.state.wildcards !== false; el('span',t('expandWildcards'),enabled);
    check.onchange=()=>{workspace.state.wildcards=check.checked;wildcardPreview=null;workspace.graph.change?.();render();};
    el('p',t('wildcardHint'),box,'rs-app-hint');
    const search=el('input',null,box);search.type='search';search.placeholder=t('searchPlaceholder');search.setAttribute('aria-label',t('searchLabel'));
    const list=el('select',null,box);list.size=8;list.setAttribute('aria-label',t('wildcardFiles'));
    function fill() {
        list.replaceChildren();
        for(const name of wildcardFiles.filter(name=>name.toLowerCase().includes(search.value.toLowerCase()))) {
            const option=el('option',name,list);option.value=name;
        }
    }
    search.oninput=fill;fill();
    button(t('refreshWildcards'),box,async()=>{await loadWildcards();fill();report(t('wildcardCount', {count: wildcardFiles.length}));});
    const target=el('select',null,box);target.setAttribute('aria-label',t('targetPrompt'));
    const fields=promptFields(workspace, t);
    for(const field of fields) el('option',field.label,target).value=field.key;
    button(t('insertWildcard'),box,()=>{
        if(!list.value) throw Error(t('selectWildcard'));
        const field=fields.find(field=>field.key===target.value), old=String(widget(field.node,field.name).value);
        change(field.node,field.name,old+(old.trim()?', ':'')+`__${list.value}__`);wildcardPreview=null;render();
    });
    el('p',t('wildcardSources', {count: wildcardFiles.length}),box,'rs-app-hint');
    for(const item of fields) field(item.node,item.name,box,item.label);
    button(t('previewSeed'),box,async()=>{
        const owner=workspace, preview=await resolvePrompts(owner,api.fetchApi.bind(api), t);
        if(owner!==workspace)return;
        wildcardPreview=preview;render();
    });
    const preview=wildcardPreview??workspace.state.wildcardLast;
    if(preview) {
        const result=section(t('expandedPrompts', {source: wildcardPreview ? t('preview') : t('lastRequest'), seed: preview.seed}),parent);
        result.classList.add('rs-app-wildcard-preview');
        el('p',t('previewHint'),result,'rs-app-hint');
        for(const [key,text] of Object.entries(preview.texts)) {el('strong',fields.find(f=>f.key===key)?.label??key,result);el('pre',text,result);}
    }
}
function renderResults(parent) {
    const outputs = workspace.state.results ?? [];
    if (!outputs.length) el('p', t('emptyResults'), parent);
    for (const image of outputs) {
        const link = el('a', null, parent); link.href = api.apiURL('/view?'+new URLSearchParams(image)); link.target = '_blank';
        const img = el('img', null, link); img.src = link.href; img.alt = image.filename; img.style.maxWidth = 'min(100%, 700px)';
    }
}
async function generate() {
    if (busy) return;
    workspace.route(); const issues = workspace.issues(t); if (issues.length) throw Error(issues.join('\n'));
    busy = true; render(); report(t('submitting'));
    try {
        const nodes = executionNodes(workspace.graph, workspace.node('save').id);
        for (const node of nodes) for (const control of node.widgets ?? []) control.beforeQueued?.({isPartialExecution:true});
        workspace.route();
        const expansion = await resolvePrompts(workspace, api.fetchApi.bind(api), t);
        const full = await expandedPrompt(workspace, expansion, () => app.graphToPrompt());
        const output = ancestorPrompt(full.output, workspace.node('save').id);
        const queued = await api.queuePrompt(0, {output, workflow:full.workflow});
        if (!queued.prompt_id) throw Error(queued.error?.message ?? t('promptRejected'));
        activePrompt = queued.prompt_id; runningWorkspace = workspace; workspace.state.lastPrompt = activePrompt; report(t('queued', {id: activePrompt}));
        for (const node of nodes) for (const control of node.widgets ?? []) control.afterQueued?.({isPartialExecution:true});
        workspace.graph.change?.();
    } catch (error) { busy = false; render(); throw error; }
}
async function openWorkspace() {
    if (overlay) return;
    if (busy) throw Error(t('waitToReopen'));
    const response = await api.fetchApi('/rs_mc/app/models');
    if (!response.ok) throw Error(t('catalogError', {status: response.status}));
    models = (await response.json()).models;
    const presets = await (await fetch(new URL('./model_presets.json',import.meta.url))).json();
    // A workspace owns a dedicated graph tab. Let the frontend retain the
    // current workflow and its unsaved edits before initializing our nodes.
    if (!app.graph.extra?.rs_workspace && app.graph._nodes?.length) {
        if (!app.extensionManager?.command?.execute) throw Error(t('blankWorkflow'));
        await app.extensionManager.command.execute('Comfy.NewBlankWorkflow');
    }
    workspace = new Workspace(app.graph, type => LiteGraph.createNode(type), presets).initialize();
    const saved = models.find(m => m.id === workspace.state.modelId);
    if (saved) { workspace.model = saved; restoreTemplates(workspace); workspace.route(); }
    wildcardPreview=null;
    try { await loadWildcards(); } catch(error) { wildcardFiles=[]; console.warn('RS Workspace wildcards',error); }
    overlay = el('div', null, document.body, 'rs-app-workspace'); overlay.setAttribute('role','dialog'); overlay.setAttribute('aria-label', t('title'));
    const header = el('header', null, overlay); el('strong',t('title'),header);
    button(t('generate'),header,generate).dataset.action = 'generate';
    button(t('saveWorkflow'),header,async () => {
        workspace.remember(); const data = (await app.graphToPrompt()).workflow;
        const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
        const link=el('a');link.href=url;link.download='RS-Workspace.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
    });
    button(t('nodeGraph'),header,() => {restoreDOM();overlay.remove();overlay=null;});
    el('div',null,overlay,'rs-app-content'); el('p',t('welcome'),overlay,'rs-app-status'); render();
}
const launchWorkspace = () => openWorkspace().catch(report);
app.registerExtension({name:'RS.MultiCharacter.Workspace',
    commands:[{id:'rs-model-workspace',label:() => t('menuTitle'),function:launchWorkspace}],
    menuCommands:[{path:['Edit'],commands:['rs-model-workspace']}],
    getCanvasMenuItems() {
        return [{content: t('menuTitle'), callback: launchWorkspace}];
    },
    setup() {
        const link = el('link'); link.rel='stylesheet';link.href=new URL('./app_workspace.css',import.meta.url).href;document.head.append(link);
        api.addEventListener('progress', event => {if(busy && overlay) report(t('progress', {value: event.detail.value, max: event.detail.max}));});
        api.addEventListener('executed', event => {
            if (event.detail.prompt_id !== activePrompt || !runningWorkspace) return;
            if (String(event.detail.node) === String(runningWorkspace.node('save').id)) {
                runningWorkspace.state.results=[...(event.detail.output?.images ?? []),...(runningWorkspace.state.results??[])].slice(0,30);
                if (overlay && currentTab==='results') render();
            }
        });
        for (const type of ['execution_success','execution_error','execution_interrupted']) api.addEventListener(type,event=>{
            if(event.detail.prompt_id!==activePrompt)return;
            busy=false;activePrompt=null;runningWorkspace=null;if(overlay){render();report(type==='execution_success'?t('completed'):event.detail.exception_message??t('interrupted'));}
        });
    },
    beforeConfigureGraph() {
        if (overlay) { restoreDOM(); overlay.remove(); overlay = null; }
    },
});
