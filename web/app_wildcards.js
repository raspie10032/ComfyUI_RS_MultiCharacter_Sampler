// SPDX-License-Identifier: GPL-3.0-only
import {workspaceText} from './app_messages.js';
import {wildcardErrorMessage} from './app_diagnostics.js';
import {widget, setValue, cloneWorkflowData} from './app_graph.js';

export function promptFields(workspace, t = workspaceText) {
    const fields = [
        {key:'prompt', label:t('globalPrompt'), node:workspace.sample(), name:'prompt'},
        {key:'negative', label:t('negativePrompt'), node:workspace.sample(), name:'negative_prompt'},
    ];
    for (let i = 1; i <= workspace.count(); i++) {
        if (widget(workspace.node('prompt'), `character${i}_enable`)?.value === false
            || widget(workspace.node('prompt'), `character${i}_kind`)?.value === 'text') continue;
        fields.push({key:`character${i}`, label:t('character', {number: i}), node:workspace.node(`text${i}`), name:'value'});
    }
    return fields.map(field => ({...field, text:String(widget(field.node, field.name)?.value ?? '')}));
}

export function restoreTemplates(workspace) {
    const last = workspace.state.wildcardLast;
    if (!last) return;
    for (const {key, node, name, text} of promptFields(workspace)) {
        // Keep edits made in the node graph after loading a generated PNG.
        if (text === last.texts[key] && typeof last.templates[key] === 'string') setValue(node, name, last.templates[key]);
    }
}

export async function resolvePrompts(workspace, fetchApi, t = workspaceText) {
    const fields = promptFields(workspace), templates = Object.fromEntries(fields.map(f => [f.key, f.text]));
    const seed = Number(widget(workspace.sample(), 'seed').value);
    if (workspace.state.wildcards === false) return {seed, templates, texts:templates};
    const response = await fetchApi('/rs_mc/app/wildcards/resolve', {
        method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({texts:templates, seed}),
    });
    if (!response.ok) {
        const failure = await response.json().catch(() => null);
        throw Error(wildcardErrorMessage(failure, t, t('wildcardHttpError', {status: response.status})));
    }
    const result = await response.json();
    for (const key of Object.keys(templates)) if (typeof result.texts?.[key] !== 'string') throw Error(t('missingWildcardPrompt'));
    return {seed, templates, texts:result.texts};
}

export async function expandedPrompt(workspace, expansion, serialize) {
    const fields = promptFields(workspace);
    try {
        for (const field of fields) setValue(field.node, field.name, expansion.texts[field.key]);
        workspace.state.wildcardLast = cloneWorkflowData(expansion);
        workspace.route();
        // Store resolved node widgets as well as the original templates. A PNG
        // can replay its actual prompts in the graph without local wildcard files.
        return cloneWorkflowData(await serialize());
    } finally {
        for (const field of fields) setValue(field.node, field.name, field.text);
        workspace.route();
    }
}
