const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const test = require('node:test');

const source = fs.readFileSync('web/app_workspace.js', 'utf8');
const fieldSource = source.slice(source.indexOf('function choices('), source.indexOf('function fields('));

test('character form choices display translations and submit their original values', async () => {
    const {workspaceText} = await import('../web/app_messages.js');
    const cases = [
        ['RSMultiCharacterPrompt', 'character10_kind', ['character', 'text'], ['kindCharacter', 'kindText']],
        ['RSMultiCharacterLoRA', 'lora_application_mode', ['normal', 'precision', 'token'], ['loraNormal', 'loraPrecision', 'loraToken']],
        ['RSMultiCharacterLoRA', 'character1_lora', ['text', '日本語.safetensors'], []],
    ];
    for (const locale of ['en', 'ko', 'ja', 'zh', 'zh-TW']) {
        for (const [type, name, options, keys] of cases) {
            const nodeDefs = locale === 'en' ? {} : JSON.parse(fs.readFileSync(`locales/${locale}/nodeDefs.json`, 'utf8'));
            const nativeLabel = nodeDefs[type]?.inputs?.[name]?.name;
            const widget = {name, label: nativeLabel ?? name, options: {values: options, tooltip: 'External tooltip'}, value: options[0]};
            const context = {
                widget: () => widget,
                t: key => workspaceText(key, {}, locale),
                el(tag, text, parent) {
                    const element = {children: [], dataset: {}, addEventListener(event, fn) { this[event] = fn; }};
                    element.textContent = text;
                    parent?.children.push(element);
                    return element;
                },
                change(node, key, value) {
                    assert.equal(node.type, type);
                    assert.equal(key, name);
                    widget.value = value;
                },
                workspace: {route() {}},
                render() {},
                report(error) { throw error; },
                mounted: [],
                currentTab: 'characters',
            };
            const field = vm.runInNewContext(fieldSource + '\nfield', context);
            const node = {type};
            const panel = {children: []};
            const input = field(node, name, panel);
            assert.equal(panel.children[0].children[0].textContent, nativeLabel ?? name.replaceAll('_', ' '));
            assert.deepEqual(input.children.map(option => option.textContent), options.map((value, i) =>
                keys[i] ? workspaceText(keys[i], {}, locale) : value));
            assert.deepEqual(input.children.map(option => option.value), options);
            assert.equal(input.title, 'External tooltip');
            assert.equal(input.value, options[0]);
            input.value = options[1];
            input.change();
            assert.equal(widget.value, options[1]);

            widget.label = name;
            node.inputs = [{name, localized_name: 'Slot label'}];
            field(node, name, panel);
            field(node, name, panel, 'Workspace label');
            assert.equal(panel.children[1].children[0].textContent, 'Slot label');
            assert.equal(panel.children[2].children[0].textContent, 'Workspace label');
        }
    }
});
