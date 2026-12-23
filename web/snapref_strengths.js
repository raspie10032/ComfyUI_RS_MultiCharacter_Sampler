import { app } from "../../scripts/app.js";

const gains = ["character_strength", "style_strength"];
const blend = mode => ["Character & Style", "Mix"].includes(mode);
const widget = (node, name) => node.widgets?.find(w => w.name === name);
const linked = (node, name) => node.inputs?.some(i => i.name === name && i.link != null);

function migrate(node) {
    const get = name => widget(node, name)?.value;
    const share = get("style_share");
    if (!Number.isFinite(share) || share < 0 || share > 1 ||
        ["style_share", "moss_mode", "target", ...gains].some(name => linked(node, name))) return;
    const mode = get("moss_mode");
    let both = mode === "Character & Style";
    if (mode === "Mix") {
        let char = false, style = false;
        for (let i = 1; i <= 8; i++) {
            if (!linked(node, "image_" + i)) continue;
            // A graph-provided role or weight is only known at execution time.
            if (linked(node, "weight_" + i) || linked(node, "role_" + i)) return;
            if (get("weight_" + i) > 0) {
                char ||= get("role_" + i) !== "style";
                style ||= get("role_" + i) !== "char";
            }
        }
        both = char && style;
    }
    widget(node, gains[0]).value = both ? 1 - share : 1;
    widget(node, gains[1]).value = both ? share : 1;
    widget(node, "style_share").value = -1;
}

const original = new WeakMap();
function refresh(node) {
    const get = name => widget(node, name)?.value;
    const dual = (linked(node, "target") || ["moss_v4", "moss_v4_fp8"].includes(get("target"))) &&
        (linked(node, "moss_mode") || blend(get("moss_mode")));
    const legacy = linked(node, "style_share") || get("style_share") >= 0;
    for (const name of ["style_share", ...gains]) {
        const w = widget(node, name);
        if (!w || linked(node, name)) continue;
        const show = dual && (name === "style_share" ? legacy : !legacy);
        if (!show && !original.has(w)) {
            original.set(w, {type: w.type, computeSize: w.computeSize, hidden: w.hidden});
            Object.assign(w, {type: "hidden", computeSize: () => [0, -4], hidden: true});
        } else if (show && original.has(w)) {
            Object.assign(w, original.get(w));
            original.delete(w);
        }
    }
    const size = node.computeSize?.();
    if (size && node.size[1] < size[1]) node.setSize([node.size[0], size[1]]);
    node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
    name: "RS.SnapRefStrengths",
    async beforeRegisterNodeDef(type, data) {
        if (data.name !== "RSSnapRefMix") return;
        for (const hook of ["onNodeCreated", "onConfigure", "onWidgetChanged", "onConnectionsChange"]) {
            const previous = type.prototype[hook];
            type.prototype[hook] = function(...args) {
                const result = previous?.apply(this, args);
                if (gains.every(name => widget(this, name))) {
                    if (hook === "onConfigure") migrate(this);
                    refresh(this);
                }
                return result;
            };
        }
    },
});
