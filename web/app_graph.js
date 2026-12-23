// SPDX-License-Identifier: GPL-3.0-only
import {workspaceText, WorkspaceError} from './app_messages.js';
import {modelMissingMessages} from './app_diagnostics.js';
const isSnapRef = method => ['snapref', 'snapref_char'].includes(method);
// The graph is the document. This module only connects existing public nodes.
export const VERSION = 1;
// These values cross the workflow JSON boundary. Frontends may wrap otherwise
// serializable data in reactive Proxies, which native structuredClone rejects.
// Round-trip through the same representation used by workflow files and /prompt
// to detach nested values before temporary wildcard edits are restored.
export function cloneWorkflowData(value) {
    const json = JSON.stringify(value);
    return json === undefined ? undefined : JSON.parse(json);
}
export function widget(node, name) { return node?.widgets?.find(w => w.name === name); }
export function setValue(node, name, value) {
    const w = widget(node, name); if (!w) return false;
    w.value = value; w.callback?.(value); return true;
}
export function inputIndex(node, name) { return node.inputs?.findIndex(x => x.name === name) ?? -1; }
export function outputIndex(node, name) { return node.outputs?.findIndex(x => x.name === name) ?? -1; }
export function connect(from, output, to, input) {
    const a = typeof output === 'number' ? output : outputIndex(from, output), b = inputIndex(to, input);
    if (a < 0 || b < 0) throw new WorkspaceError('missingConnection', {from: `${from?.type}.${output}`, to: `${to?.type}.${input}`});
    from.connect(a, to, b);
}
export function disconnect(node, name) {
    const i = inputIndex(node, name); if (i >= 0 && node.inputs[i].link != null) node.disconnectInput(i);
}
export function ancestorPrompt(output, end) {
    const wanted = new Set();
    function visit(id) {
        id = String(id); if (wanted.has(id)) return;
        const node = output[id]; if (!node) throw new WorkspaceError('missingDependency', {id});
        wanted.add(id);
        for (const value of Object.values(node.inputs)) if (Array.isArray(value)) visit(value[0]);
    }
    visit(end);
    return Object.fromEntries([...wanted].map(id => [id, output[id]]));
}

export function executionNodes(graph, saveId) {
    const seen = new Set(), nodes = [];
    function visit(id) {
        if (seen.has(id)) return;
        seen.add(id); const node = graph.getNodeById(id); if (!node) return;
        for (const input of node.inputs ?? []) {
            const link = graph.links[input.link]; if (link) visit(link.origin_id);
        }
        nodes.push(node);
    }
    visit(saveId); return nodes;
}

export class Workspace {
    constructor(graph, createNode, presets) {
        this.graph = graph; this.createNode = createNode; this.presets = presets;
        graph.extra ??= {};
        const old = graph.extra.rs_workspace;
        if (old && old.version !== VERSION) throw new WorkspaceError('newerVersion');
        this.state = old ?? {version: VERSION, ids: {}, modelId: '', perModel: {},
            pose: false, camera: false, masks: false, interaction: false,
            progressive: false, detail: false, refs: {}};
        graph.extra.rs_workspace = this.state;
    }
    node(role, type) {
        const id = this.state.ids[role], node = id == null ? null : this.graph.getNodeById(id);
        if (node) {
            if (type && node.type !== type) throw new WorkspaceError('replacedNode', {role});
            return node;
        }
        if (!type) return null;
        const fresh = this.createNode(type); if (!fresh) throw new WorkspaceError('requiredNode', {type});
        fresh.title = `RS App · ${role}`;
        fresh.properties ??= {}; fresh.properties.rs_workspace_role = role;
        fresh.pos = [100 + (Object.keys(this.state.ids).length % 6) * 380, 100 + Math.floor(Object.keys(this.state.ids).length / 6) * 620];
        this.graph.add(fresh); this.state.ids[role] = fresh.id; return fresh;
    }
    initialize() {
        const first = !this.state.ids.prompt;
        this.node('prompt', 'RSMultiCharacterPrompt'); this.node('loras', 'RSMultiCharacterLoRA');
        this.node('position', 'RSMultiCharacterPosition'); this.node('finalize', 'RSMultiCharacterFinalize');
        this.node('sampler', 'RSMultiCharacterSampler'); this.node('progressive', 'RSMultiCharacterProgressiveSampler');
        this.node('masks', 'RSMultiCharacterMaskDraw'); this.node('pose', 'RSMultiCharacterPose3D');
        // Migrate only nodes owned by this workspace. Ordinary user graphs keep
        // their released MODEL adapters and stable output socket numbers.
        const oldPose = this.node('anima_pose') ?? this.node('pose_adapter');
        if (oldPose) {
            for (const [oldName, name] of [['strength','pose_strength'],['start_percent','pose_start'],['end_percent','pose_end']]) {
                const value = widget(oldPose, oldName)?.value;
                if (value !== undefined) setValue(this.node('pose'), name, value);
            }
            setValue(this.node('pose'), 'pose_control', 'auto');
        }
        for (const role of ['anima_pose', 'pose_patch', 'pose_adapter']) {
            const node = this.node(role);
            if (node?.properties?.rs_workspace_role === role) { this.graph.remove?.(node); delete this.state.ids[role]; }
        }
        const camera = this.node('camera');
        if (!camera) {
            setValue(this.node('camera', 'RSUnifiedCameraControl'), 'camera_mode', 'prompt_only');
        } else if (!['RSCameraControl', 'RSUnifiedCameraControl'].includes(camera.type)) {
            throw new WorkspaceError('replacedNode', {role: 'camera'});
        }
        this.node('interaction', 'RSMultiCharacterInteraction');
        this.node('global_lora', 'LoraLoader'); this.node('save', 'SaveImage');
        if (first) setValue(this.node('save'), 'filename_prefix', 'RS_Workspace');
        for (const role of ['sampler', 'progressive']) {
            const node = this.node(role); setValue(node, 'autosave', false);
            if (first) { setValue(node, 'prompt', 'anime illustration, 2girls, two adult women, walking together in a flowering garden, detailed background'); setValue(node, 'width', 1024); setValue(node, 'height', 1024); }
        }
        if (first) {
            setValue(this.node('prompt'), 'character_count', 2);
            for (let i = 1; i <= 2; i++) {
                const text = this.node(`text${i}`, 'PrimitiveStringMultiline');
                setValue(text, 'value', i === 1 ? 'adult woman, brown hair, blue dress' : 'adult woman, pink hair, white dress');
            }
        }
        this.characters(); return this;
    }
    count() { return Number(widget(this.node('prompt'), 'character_count').value); }
    characters() {
        const count = this.count();
        for (const role of ['loras', 'position']) setValue(this.node(role), 'character_count', count);
        for (let i = 1; i <= count; i++) connect(this.node(`text${i}`, 'PrimitiveStringMultiline'), 0, this.node('prompt'), `character${i}`);
    }
    sample() { return this.node(this.state.progressive ? 'progressive' : 'sampler'); }
    remember() {
        if (!this.state.modelId) return;
        const saved = Object.fromEntries(['sampler', 'progressive', 'loras', 'global_lora', 'camera', 'pose', 'detail', 'detectors', 'tagger'].map(role => [role,
            Object.fromEntries((this.node(role)?.widgets ?? []).filter(w => w.serialize !== false && !['button', 'rs_mc_display'].includes(w.type) && !(role === 'pose' && w.name === 'scene_json')).map(w => [w.name, cloneWorkflowData(w.value)]))]));
        for (let i = 1; i <= 10; i++) {
            const role = `ref${i}`;
            const method = widget(this.node(role), 'moss_method');
            if (method) saved[role] = {moss_method: method.value, moss_fidelity: widget(this.node(role), 'moss_fidelity')?.value ?? 1};
        }
        saved.globalEnabled = !!this.state.globalLora;
        if (this.model?.profile === 'moss') saved.mossRegional = !!this.state.mossRegional;
        this.state.perModel[this.state.modelId] = saved;
    }
    select(model) {
        this.remember(); this.state.modelId = model.id; this.model = model;
        const saved = this.state.perModel[model.id];
        this.state.mossRegional = model.profile === 'moss' && !!saved?.mossRegional;
        const preset = this.presets.find(p => p.id === model.preset);
        if (!preset) throw new WorkspaceError('missingPreset', {preset: model.preset});
        for (const role of ['sampler', 'progressive']) {
            const sampler = this.node(role);
            for (const [key, value] of Object.entries(preset.settings)) setValue(sampler, key, value);
            setValue(sampler, 'anima_boost', false);
            setValue(sampler, 'snapref_adapter', 'auto');
            setValue(sampler, 'snapref_two_characters', false);
        }
        const detail = this.node('detail');
        if (detail) {
            for (const key of ['steps','cfg','sampler_name','scheduler']) if (key in preset.settings) setValue(detail, key, preset.settings[key]);
            setValue(detail, 'anima_boost', false);
        }
        if (!saved) {
            setValue(this.node('global_lora'), 'strength_model', 1); setValue(this.node('global_lora'), 'strength_clip', 1);
            const loras = this.node('loras');
            for (let i = 1; i <= 10; i++) setValue(loras, `character${i}_lora`, 'None');
            setValue(loras, 'lora_application_mode', 'precision');
            this.state.globalLora = false;
        }
        for (let i = 1; i <= 10; i++) {
            const role = `ref${i}`, ref = this.node(role);
            if (saved?.[role]) continue;
            setValue(ref, 'moss_method', 'native_edit');
            setValue(ref, 'moss_fidelity', 1);
        }
        if (saved) for (const [role, values] of Object.entries(saved)) for (const [key, value] of Object.entries(values)) if (this.node(role)) setValue(this.node(role), key, value);
        if (saved) this.state.globalLora = !!saved.globalEnabled;
        this.route(); this.graph.change?.();
    }
    switchSampler(progressive) {
        const previous = this.sample(); this.state.progressive = progressive;
        const next = this.sample();
        for (const w of previous.widgets ?? []) if (w.serialize !== false && widget(next, w.name)) setValue(next, w.name, w.value);
        this.route();
    }
    activeReferences() {
        const prompt = this.node('prompt'), count = this.count();
        return Object.keys(this.state.refs)
            .filter(i => Number(i) <= count && this.state.refs[i] && widget(prompt, `character${i}_enable`)?.value !== false
                && widget(prompt, `character${i}_kind`)?.value !== 'text')
            .map(i => this.node(`ref${i}`))
            .filter(ref => widget(ref, 'enabled')?.value !== false && Number(widget(ref, 'strength')?.value ?? 1) > 0);
    }
    supportsSnapRefStyle() { return ['anima', 'anima29'].includes(this.model?.profile); }
    supportsSnapRefPair(refs = this.activeReferences()) {
        return this.supportsSnapRefStyle() && refs.length > 0 && refs.length <= 2 &&
            refs.every(ref => isSnapRef(widget(ref, 'anima_method')?.value));
    }
    issues(t = workspaceText) {
        if (!this.model) return [t('chooseInstalled')];
        const errors = modelMissingMessages(this.model, t), cap = this.model.capabilities;
        if (this.state.masks) {
            try {
                const drawing = JSON.parse(widget(this.node('masks'), 'drawing').value);
                if (!Object.values(drawing.layers ?? {}).some(layer => layer.strokes?.some(stroke => stroke.tool === 'brush' && stroke.points?.length))) errors.push(t('emptyMask'));
            } catch { errors.push(t('invalidMask')); }
        }
        const activeRefs = this.activeReferences();
        const methods = activeRefs.map(ref => widget(ref, 'anima_method')?.value ?? 'reference_frame');
        const style = this.node('snapref_style');
        const usesStyle = this.supportsSnapRefStyle() && this.state.snaprefStyle &&
            widget(style, 'enabled')?.value !== false && Number(widget(style, 'strength')?.value ?? 0) > 0;
        if (usesStyle && !methods.every(isSnapRef)) {
            errors.push(t('matchSnapRefStyle'));
        }
        const mossRefs = this.model.profile === 'moss'
            ? activeRefs.filter(ref => widget(ref, 'moss_method')?.value?.startsWith('snapref_moss')).length : 0;
        const refs = activeRefs.length > 0;
        if (refs && !cap.reference) errors.push(t('unsupportedReference'));
        if (this.model.profile === 'anima29' && methods.includes('role_kv')) errors.push(t('legacyRoleKV'));
        const learnedPose = this.state.pose && widget(this.node('pose'), 'pose_control')?.value !== 'masks_only' && Number(widget(this.node('pose'), 'pose_strength')?.value ?? 1) > 0;
        const animaRefPose = this.model.profile === 'anima' &&
            (methods.every(isSnapRef) ||
             methods.every(method => method === 'reference_frame_v2'));
        const mossRefPose = mossRefs > 0 && mossRefs === activeRefs.length;
        if (learnedPose && cap.pose && refs && !cap.pose_reference && !animaRefPose && !mossRefPose) {
            errors.push(cap.pose === 'scene_adapter'
                ? t('keepReference', {family: cap.family})
                : t('matchReferences', {family: cap.family}));
        } else if (!mossRefs && cap.pose === 'scene_adapter' && methods.some(method => method !== 'reference_frame')) {
            errors.push(t('referenceMethod', {family: cap.family}));
        }
        if (mossRefs && mossRefs !== activeRefs.length) errors.push(t('matchMossReferences'));
        if (learnedPose && cap.pose && this.state.progressive && !cap.pose_progressive) errors.push(t('poseProgressive', {family: cap.family}));
        return errors;
    }
    route() {
        if (!this.model) return;
        const model = this.model, cap = model.capabilities;
        this.characters();
        const scene = JSON.parse(widget(this.node('pose'), 'scene_json').value);
        scene.width = Number(widget(this.sample(), 'width').value); scene.height = Number(widget(this.sample(), 'height').value);
        setValue(this.node('pose'), 'scene_json', JSON.stringify(scene));
        setValue(this.node('camera'), 'canvas_aspect', scene.width / scene.height);
        let rawModel, clip, vae;
        if (model.category === 'checkpoints') {
            const loader = this.node('checkpoint', 'CheckpointLoaderSimple'); setValue(loader, 'ckpt_name', model.name);
            rawModel = [loader, 0]; clip = [loader, 1]; vae = [loader, 2];
        } else {
            const loader = this.node('unet', 'UNETLoader'), encoder = this.node('encoder', 'CLIPLoader'), decoder = this.node('vae', 'VAELoader');
            setValue(loader, 'unet_name', model.name); setValue(encoder, 'clip_name', model.encoder);
            setValue(encoder, 'type', model.clip_type); setValue(decoder, 'vae_name', model.vae);
            rawModel = [loader, 0]; clip = [encoder, 0]; vae = [decoder, 0];
        }
        let m = rawModel, c = clip;
        const global = this.node('global_lora');
        if (widget(global, 'lora_name')?.value && widget(global, 'lora_name').value !== 'None' && this.state.globalLora) {
            connect(...m, global, 'model'); connect(...c, global, 'clip'); m = [global, 0]; c = [global, 1];
        }
        const detailModel = m;
        // All pose configuration travels in the editor's building pipe. The
        // sampler owns matching weights, VAE use and native model patching.
        let pipe = null;
        const chain = node => { disconnect(node, 'building_pipe'); if (pipe) connect(pipe, 0, node, 'building_pipe'); pipe = node; };
        if (this.state.pose) chain(this.node('pose'));
        if (this.state.masks) chain(this.node('masks'));
        for (const role of ['prompt', 'loras', 'position']) chain(this.node(role));
        if (this.state.interaction) chain(this.node('interaction'));
        if (this.state.camera) {
            const camera = this.node('camera');
            const common = this.node('common_prompt', 'PrimitiveStringMultiline');
            setValue(common, 'value', widget(this.sample(), 'prompt').value);
            connect(common, 0, camera, 'base_prompt');
            chain(camera);
            if (camera.type === 'RSUnifiedCameraControl') {
                connect(...m, camera, 'model');
                m = [camera, 'model'];
            }
        }
        for (let i = 1; i <= this.count(); i++) if (this.state.refs[i]) {
            if (widget(this.node('prompt'), `character${i}_kind`)?.value === 'text') continue;
            const ref = this.node(`ref${i}`, 'RSMultiCharacterReference'), image = this.node(`image${i}`, 'LoadImage');
            setValue(ref, 'character_id', i); connect(image, 0, ref, 'image');
            const maskInput = inputIndex(ref, 'reference_mask');
            if (maskInput >= 0) {
                const link = this.graph.links[ref.inputs[maskInput].link];
                if (model.profile === 'moss' && widget(ref, 'moss_method')?.value?.startsWith('snapref_moss')) {
                    if (!link) connect(image, 1, ref, 'reference_mask');
                } else if (link?.origin_id === image.id && link.origin_slot === 1) {
                    disconnect(ref, 'reference_mask');
                }
            }
            const poseInput = inputIndex(ref, 'pose_image');
            if (poseInput >= 0) {
                const poseRole = `referencePose${i}`, savedPose = this.node(poseRole);
                const usePose = ['anima', 'anima29'].includes(model.profile) &&
                    widget(ref, 'anima_method')?.value === 'role_kv_v3' && this.state.referencePoses?.[i];
                if (usePose) connect(this.node(poseRole, 'LoadImage'), 0, ref, 'pose_image');
                else if (savedPose && this.graph.links[ref.inputs[poseInput].link]?.origin_id === savedPose.id) {
                    disconnect(ref, 'pose_image');
                }
            }
            chain(ref);
        }
        if (this.supportsSnapRefStyle() && this.state.snaprefStyle) {
            const style = this.node('snapref_style', 'RSAnimaSnapRefStyle');
            connect(this.node('snapref_style_image', 'LoadImage'), 0, style, 'image');
            chain(style);
        }
        connect(pipe, 0, this.node('finalize'), 'building_pipe');
        const sampler = this.sample();
        connect(...m, sampler, 'model'); connect(...c, sampler, 'clip'); connect(...vae, sampler, 'vae');
        connect(this.node('finalize'), 0, sampler, 'character_pipe');
        const refs = this.activeReferences();
        if (!this.supportsSnapRefStyle() && widget(sampler, 'snapref_adapter')?.value !== 'auto') {
            setValue(sampler, 'snapref_adapter', 'auto');
        }
        // Two characters is a v3 branch for character images. Keep the selected
        // adapter for Style or larger scenes, but never queue a hidden checkbox.
        if (widget(sampler, 'snapref_two_characters')?.value && !this.supportsSnapRefPair(refs)) {
            setValue(sampler, 'snapref_two_characters', false);
        }
        const snapRefPose = model.profile === 'moss' && this.state.pose &&
            widget(this.node('pose'), 'pose_control')?.value !== 'masks_only' &&
            Number(widget(this.node('pose'), 'pose_strength')?.value ?? 1) > 0 &&
            refs.every(ref => widget(ref, 'moss_method')?.value?.startsWith('snapref_moss'));
        const loras = this.node('loras'), prompt = this.node('prompt');
        const mossToken = model.profile === 'moss' && widget(loras, 'lora_application_mode')?.value === 'token' &&
            Array.from({length:this.count()}, (_, index) => index + 1).some(i => {
                const file = widget(loras, `character${i}_lora`)?.value;
                return widget(prompt, `character${i}_enable`)?.value !== false &&
                    widget(prompt, `character${i}_kind`)?.value !== 'text' &&
                    file && file !== 'None' && Number(widget(loras, `character${i}_lora_strength`)?.value);
            });
        const mossRegional = model.profile === 'moss' && this.state.mossRegional;
        setValue(sampler, 'layout_method', mossRegional || mossToken || (refs.length && !snapRefPose) ? 'regional' : cap.layout);
        let image = [sampler, 0];
        if (this.state.detail) {
            const firstDetail = !this.node('detail');
            const detail = this.node('detail', 'RSMultiCharacterDetailer'), detectors = this.node('detectors', 'RSMultiCharacterDetectionLoader');
            if (firstDetail) {
                const preset = this.presets.find(p => p.id === model.preset);
                for (const key of ['steps','cfg','sampler_name','scheduler']) if (key in preset.settings) setValue(detail, key, preset.settings[key]);
            }
            connect(...image, detail, 'image'); connect(...detailModel, detail, 'model'); connect(...c, detail, 'clip'); connect(...vae, detail, 'vae');
            connect(sampler, 'character_pipe', detail, 'character_pipe'); connect(detectors, 0, detail, 'detectors');
            // Multiple characters require matching even though this socket is
            // optional in the generic node schema.
            const characters = Array.from({length:this.count()}, (_, i) => i + 1)
                .filter(i => widget(this.node('prompt'), `character${i}_kind`)?.value !== 'text'
                    && widget(this.node('prompt'), `character${i}_enable`)?.value !== false);
            if (characters.length > 1 || this.state.tagger) connect(this.node('tagger', 'RSMultiCharacterTaggerLoader'), 0, detail, 'tagger'); else disconnect(detail, 'tagger');
            setValue(detail, 'autosave', false); image = [detail, 0];
        }
        connect(...image, this.node('save'), 'images');
        this.graph.change?.();
    }
}
