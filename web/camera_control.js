// SPDX-License-Identifier: GPL-3.0-only
import { app } from "../../scripts/app.js";
import { uiLocale } from "./i18n.js";

const defaults = {azimuth: 0, elevation: 0, distance: .5, roll: 0, strength: 1.2, enabled: true, layout_sync:"fixed", canvas_aspect:1};
const ranges = {azimuth: [-180, 180], elevation: [-90, 90], distance: [0, 1], roll: [-45, 45], strength: [0, 5]};
const clamp = (v, low, high) => Math.max(low, Math.min(high, v));
const widget = (node, name) => node.widgets?.find(w => w.name === name);
const linked = (node, name) => node.inputs?.some(i => i.name === name && i.link != null);

// Rename in place so old workflows keep socket indices and their link IDs.
export function migrateCameraPipe(node) {
    for (const slot of [...(node.inputs ?? []), ...(node.outputs ?? []).slice(0, 1)]) {
        if (slot.name === "context") {
            slot.name = "building_pipe";
            delete slot.label;
            delete slot.localized_name;
        }
    }
}
const text = (en, ko, ja, zh, tw = zh) => {
    const locale = uiLocale(app.extensionManager?.setting?.get?.("Comfy.Locale"));
    return {en, ko, ja, zh, "zh-TW": tw}[locale];
};
const radians = degrees => degrees * (Math.PI / 180);
const wrapAzimuth = degrees => ((degrees + 180) % 360 + 360) % 360 - 180;
const cameraSector = azimuth => ((Math.round(azimuth / 45) % 8) + 8) % 8;

function cameraDirection(azimuth, elevation) {
    const yaw = radians(azimuth), pitch = radians(elevation);
    const horizontal = Math.cos(pitch);
    return [horizontal * Math.sin(yaw), Math.sin(pitch), horizontal * Math.cos(yaw)];
}

let atelierViews;
function loadAtelierViews() {
    return atelierViews ??= fetch(new URL("./atelier_camera_views.json", import.meta.url))
        .then(response => {
            if (!response.ok) throw new Error(`Camera views: HTTP ${response.status}`);
            return response.json();
        })
        .then(rows => rows.map(([azimuth, elevation, tags]) => ({
            azimuth: azimuth === null ? null : wrapAzimuth(azimuth), elevation, tags,
            direction: cameraDirection(azimuth ?? 0, elevation),
        })))
        .catch(error => { atelierViews = undefined; throw error; });
}

function nearestAtelierView(views, {azimuth, elevation}) {
    const [x, y, z] = cameraDirection(azimuth, elevation);
    let nearest, best = -Infinity;
    for (const view of views) {
        const [vx, vy, vz] = view.direction;
        const score = x * vx + y * vy + z * vz;
        if (score > best) {
            nearest = view;
            best = score;
        }
    }
    return nearest;
}

export function blendStops(value, positions, labels) {
    for (let i = 0; i < positions.length-1; i++) {
        if (value <= positions[i+1]) {
            const t = Math.max(0, (value-positions[i])/(positions[i+1]-positions[i]));
            const mix = (1-Math.cos(Math.PI*t))/2;
            return [[labels[i], 1-mix], [labels[i+1], mix]];
        }
    }
    return [[labels.at(-1), 1]];
}

export function cameraWeights({azimuth=0, elevation=0, distance=.5, roll=0, strength=1.2} = {}) {
    const weights = {};
    const add = (tag, v) => weights[tag] = (weights[tag] ?? 0) + v*strength;
    const yawScale = Math.cos(elevation*Math.PI/180)**2;
    const side = azimuth < 0 ? "viewed from the left side" : "viewed from the right side";
    for (const [tag, v] of blendStops(Math.abs(azimuth), [0, 90, 180], ["from front", side, "from behind"])) add(tag, v*.85*yawScale);
    if (elevation) {
        for (const [tag, v] of blendStops(Math.abs(elevation), [0, 60, 90],
            ["eye level", elevation > 0 ? "from above" : "from below", elevation > 0 ? "overhead view" : "worm's-eye view"])) {
            if (tag !== "eye level") add(tag, v*.8);
        }
    }
    for (const [tag, v] of blendStops(distance, [0, .25, .5, .75, 1], ["extreme close-up", "close-up", "medium shot", "full body", "wide shot"])) add(tag, v);
    if (roll) add("dutch angle", .6*Math.abs(roll)/45);
    return Object.fromEntries(Object.entries(weights).filter(([, v]) => v > 1e-12));
}

const tagAxes = Object.fromEntries([
    ...["from front", "viewed from the left side", "viewed from the right side", "from behind"].map(t => [t, "azimuth"]),
    ...["from above", "from below", "overhead view", "worm's-eye view"].map(t => [t, "elevation"]),
    ...["extreme close-up", "close-up", "medium shot", "full body", "wide shot"].map(t => [t, "distance"]),
    ["dutch angle", "roll"],
]);

// Python rounds exact half-cent ties to even; JS toFixed rounds them upward.
// A binary float is an exact half-cent only at odd multiples of 1/8.
function captionNumber(value) {
    const cents = Math.floor(value * 100);
    const halfCent = Number.isInteger(value * 8) && !Number.isInteger(value * 4);
    return halfCent && cents % 2 === 0 ? cents / 100 : Number(value.toFixed(2));
}

export function cameraCaption(weights, syntax="ComfyUI", weighting="weighted") {
    const peaks = {};
    for (const [tag, value] of Object.entries(weights)) {
        const axis = tagAxes[tag] ?? tag;
        peaks[axis] = Math.max(peaks[axis] ?? 0, value);
    }
    return Object.entries(weights).filter(([tag, value]) => value >= .005 &&
        (weighting !== "plain" || value >= peaks[tagAxes[tag] ?? tag] * .5))
        .map(([tag, value]) => weighting === "plain" ? tag : syntax === "NovelAI" ?
            `${captionNumber(value)}::${tag}::` : `(${tag}:${captionNumber(value)})`).join(", ");
}

function values(node) {
    const v = Object.fromEntries(Object.entries(defaults).map(([k, v]) => [k, widget(node, k)?.value ?? v]));
    const mode = widget(node, "random_mode")?.value ?? "off";
    return v.enabled && v.strength && mode !== "off" ? {...v, ...randomCamera(mode, widget(node, "random_seed")?.value ?? 0)} : v;
}

export function randomCamera(mode, seed) {
    const ranges = {balanced:[[-90,90],[-35,35],[.25,.85],[-10,10]], full:[[-180,180],[-90,90],[0,1],[-45,45]]};
    if (!ranges[mode] || !Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) return {};
    let state = seed;
    return Object.fromEntries(["azimuth","elevation","distance","roll"].map((name,i) => {
        state = (Math.imul(1664525,state)+1013904223) >>> 0;
        const [low, high] = ranges[mode][i];
        return [name, low+(high-low)*(state/4294967296)];
    }));
}

export function projectLayout(x, y, distance, roll, aspect, azimuth=0, elevation=0, perspective=false) {
    const scale=2**(2*(.5-distance)), a=roll*Math.PI/180, co=Math.cos(a), si=Math.sin(a);
    x=(x-.5)*aspect;y-=.5;
    if (perspective) {
        const yaw=azimuth*Math.PI/180, pitch=elevation*Math.PI/180;
        const ca=Math.cos(yaw), sa=Math.sin(yaw), ce=Math.cos(pitch), se=Math.sin(pitch);
        const depth=1+(-sa*ce*x+se*y)/(2*Math.hypot(aspect,1)/scale);
        const u=ca*x, v=sa*se*x+ce*y;
        return [.5+scale*(co*u-si*v)/(aspect*depth),.5+scale*(si*u+co*v)/depth];
    }
    return [.5+scale*(co*x-si*y)/aspect,.5+scale*(si*x+co*y)];
}

export function setCameraValues(node, changes) {
    for (const [name, value] of Object.entries(changes)) {
        const w = widget(node, name);
        if (!w || linked(node, name)) continue;
        w.value = ranges[name] ? clamp(value, ...ranges[name]) : value;
        w.callback?.(w.value);
    }
    node.setDirtyCanvas?.(true, true);
}

// Separate bearing from height: raising a camera must not look like moving it behind the subject.
export function cameraDiagram({azimuth=0, elevation=0, distance=.5} = {}) {
    const yaw=azimuth*Math.PI/180, pitch=elevation*Math.PI/180, radius=65+35*distance;
    return {top:[164+radius*Math.sin(yaw),164+radius*Math.cos(yaw)],
        side:[456+radius*Math.cos(pitch),164-radius*Math.sin(pitch)],
        sector:cameraSector(azimuth)};
}

function cameraAngleLabel(v) {
    const sector = cameraSector(v.azimuth);
    const directions = [
        ["Front","정면","正面","正面"],["Front-right","우전방","右前方","右前方"],
        ["Right side","우측면","右側面","右侧面","右側面"],["Rear-right","우후방","右後方","右后方","右後方"],
        ["Behind","후면","背面","背面"],["Rear-left","좌후방","左後方","左后方","左後方"],
        ["Left side","좌측면","左側面","左侧面","左側面"],["Front-left","좌전방","左前方","左前方"],
    ];
    const height = v.elevation > 2 ? text("above","위에서","上から","俯视","俯視") :
        v.elevation < -2 ? text("below","아래에서","下から","仰视","仰視") : text("eye level","눈높이","目線","平视","平視");
    return `${text("Camera","카메라","カメラ","相机","相機")} · ${text(...directions[sector])} · ${height} (${v.azimuth.toFixed(0)}° / ${v.elevation.toFixed(0)}°)`;
}

// Canvas coordinates, independent of CSS size and graph zoom. The centre has no bearing.
export function cameraPointerAngle(axis, x, y) {
    const dx=x-(axis === "azimuth" ? 164 : 456), dy=y-164;
    if (Math.hypot(dx,dy) < 8) return {};
    return axis === "azimuth" ? {azimuth:Math.atan2(dx,dy)*180/Math.PI} :
        {elevation:clamp(Math.atan2(-dy,dx)*180/Math.PI,-90,90)};
}

function drawCameraDiagram(c, v) {
    c.clearRect(0,0,640,350);
    const label=(s,x,y,color="#dce7f4",size=19)=>{c.fillStyle=color;c.font=`${size}px sans-serif`;c.textAlign="center";c.fillText(s,x,y);};
    const line=(x,y,tx,ty,color="#526379")=>{c.strokeStyle=color;c.lineWidth=2;c.beginPath();c.moveTo(x,y);c.lineTo(tx,ty);c.stroke();};
    const arrow=(x,y,tx,ty,color)=>{
        line(x,y,tx,ty,color);const a=Math.atan2(ty-y,tx-x);
        c.fillStyle=color;c.beginPath();c.moveTo(tx,ty);c.lineTo(tx-10*Math.cos(a-.5),ty-10*Math.sin(a-.5));c.lineTo(tx-10*Math.cos(a+.5),ty-10*Math.sin(a+.5));c.closePath();c.fill();
    };
    const camera=(p,target)=>{
        const [x,y]=p,[tx,ty]=target,a=Math.atan2(ty-y,tx-x);
        // View cone and arrow explicitly point from the yellow camera to the blue subject.
        c.fillStyle="#ffca6a20";c.beginPath();c.moveTo(x,y);c.lineTo(tx+19*Math.sin(a),ty-19*Math.cos(a));c.lineTo(tx-19*Math.sin(a),ty+19*Math.cos(a));c.closePath();c.fill();
        arrow(x,y,x+(tx-x)*.7,y+(ty-y)*.7,"#ffca6a");
        c.save();c.translate(x,y);c.rotate(a);c.fillStyle="#ffca6a";c.fillRect(-13,-9,22,18);
        c.beginPath();c.moveTo(9,-5);c.lineTo(18,-11);c.lineTo(18,11);c.lineTo(9,5);c.closePath();c.fill();c.restore();
    };
    const {top,side}=cameraDiagram(v);
    label(text("TOP · direction","위에서 본 방향","上面・方向","俯视 · 方向","俯視 · 方向"),164,25);
    label(text("SIDE · height","옆에서 본 높이","側面・高さ","侧视 · 高度","側視 · 高度"),472,25);
    line(324,10,324,284);
    c.strokeStyle="#526379";c.lineWidth=2;c.beginPath();c.arc(164,164,100,0,Math.PI*2);c.stroke();
    line(64,164,264,164);line(164,64,164,264);
    label(text("FRONT","정면","正面","正面"),164,288);
    label(text("BACK","후면","背面","背面"),164,55);
    label(text("LEFT","좌측","左側","左侧","左側"),29,170);
    label(text("RIGHT","우측","右側","右侧","右側"),295,170);
    c.fillStyle="#7db6ce";c.beginPath();c.arc(164,164,16,0,Math.PI*2);c.fill();
    arrow(164,181,164,207,"#7db6ce");
    c.strokeStyle="#526379";c.beginPath();c.arc(456,164,100,-Math.PI/2,Math.PI/2);c.stroke();
    line(420,164,585,164);line(456,64,456,264);
    label(text("ABOVE","위에서","上から","俯视","俯視"),472,55);
    label(text("BELOW","아래에서","下から","仰视","仰視"),472,288);
    // The profile's head sits on the eye-level axis, independently of horizontal bearing.
    c.fillStyle="#7db6ce";c.beginPath();c.arc(456,164,14,0,Math.PI*2);c.fill();
    c.fillRect(445,183,22,29);line(456,212,445,237,"#7db6ce");line(456,212,467,237,"#7db6ce");
    camera(top,[164,164]);camera(side,[456,164]);
    label(cameraAngleLabel(v),320,318,"#ffca6a");
    label(text("Blue = subject, arrow = facing front · Yellow = camera aiming at subject",
        "파랑=인물, 화살표=정면 · 노랑=인물을 바라보는 카메라",
        "青=人物・矢印=正面方向 · 黄=人物に向くカメラ",
        "蓝色=人物，箭头=正面 · 黄色=朝向人物的相机",
        "藍色=人物，箭頭=正面 · 黃色=朝向人物的相機"),320,343,"#b7c6d9",17);
}

function drawCameraOrbit(c, v) {
    c.clearRect(0, 0, 640, 350);
    // View the subject from a fixed angle so its front stays identifiable during an orbit.
    const yaw = radians(35), pitch = radians(24);
    const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    const project = ([x, y, z]) => [
        320 + 113 * (x * cy - z * sy),
        154 + 113 * ((x * sy + z * cy) * sp - y * cp),
    ];
    const label = (value, x, y, color, size = 17) => {
        c.fillStyle = color; c.font = `${size}px sans-serif`; c.textAlign = "center";
        c.fillText(value, x, y);
    };
    const line = (points, color, width = 2) => {
        c.strokeStyle = color; c.lineWidth = width;
        c.beginPath();
        points.forEach((point, index) => {
            const [x, y] = project(point);
            if (index) c.lineTo(x, y);
            else c.moveTo(x, y);
        });
        c.stroke();
    };
    const angles = Array.from({length: 73}, (_, i) => i * 5);
    line(angles.map(angle => cameraDirection(angle, 0)), "#60758d");
    line(angles.map(angle => cameraDirection(v.azimuth, angle)), "#3e5064");
    line([[0, 0, -1], [0, 0, 1]], "#3e5064");
    line([[-1, 0, 0], [1, 0, 0]], "#3e5064");
    for (const [point, labels, dx, dy] of [
        [[0, 0, 1.12], ["Front", "정면", "正面", "正面"], 0, 18],
        [[0, 0, -1.12], ["Back", "후면", "背面", "背面"], 0, -10],
        [[-1.12, 0, 0], ["Left", "좌측", "左側", "左侧", "左側"], -14, 4],
        [[1.12, 0, 0], ["Right", "우측", "右側", "右侧", "右側"], 14, 4],
    ]) {
        const [x, y] = project(point);
        label(text(...labels), x + dx, y + dy, "#b7c6d9");
    }
    const radius = .91 + .23 * v.distance;
    const camera = cameraDirection(v.azimuth, v.elevation).map(axis => axis * radius);
    c.setLineDash([5, 4]);
    line([camera, [0, 0, 0]], "#ffca6a");
    c.setLineDash([]);
    // A forward arrow on the ground and a small standing subject mark the pivot.
    line([[0, -.36, 0], [0, -.36, .37]], "#7db6ce", 3);
    line([[-.055, -.36, .26], [0, -.36, .37], [.055, -.36, .26]], "#7db6ce", 3);
    line([[-.10, -.36, 0], [0, -.15, 0], [.10, -.36, 0]], "#7db6ce", 5);
    line([[0, -.15, 0], [0, .09, 0]], "#7db6ce", 7);
    line([[-.13, -.08, 0], [-.08, .06, 0], [.08, .06, 0], [.13, -.08, 0]], "#7db6ce", 4);
    const [headX, headY] = project([0, .19, 0]);
    c.fillStyle = "#7db6ce"; c.beginPath(); c.arc(headX, headY, 9, 0, 2 * Math.PI); c.fill();
    const [x, y] = project(camera);
    c.save(); c.translate(x, y); c.rotate(Math.atan2(154 - y, 320 - x));
    c.fillStyle = "#ffca6a"; c.fillRect(-11, -8, 17, 16);
    c.beginPath(); c.moveTo(6, -4); c.lineTo(13, -8); c.lineTo(13, 8); c.lineTo(6, 4); c.closePath(); c.fill();
    c.restore();
    label(cameraAngleLabel(v), 320, 318, "#ffca6a", 19);
    label(text("Blue = subject · Yellow = camera", "파랑 = 인물 · 노랑 = 카메라",
        "青＝人物・黄＝カメラ", "蓝色＝人物 · 黄色＝相机", "藍色＝人物 · 黃色＝相機"), 320, 343, "#b7c6d9");
}

export function addCameraEditor(node, mode = false) {
    if (node.rsCameraEditor) return;
    const unified = mode === "unified";
    const atelier = mode === true;
    const unifiedMergedWidgets = new Set(["camera_mode", "enabled", "lora_strength"]);
    const unifiedLoraOnlyWidgets = new Set(["lora_strength", "visible_details", "anima_lora"]);
    const cameraMode = () => widget(node, "camera_mode")?.value ?? "merged_lora_only";
    const modeLinked = () => unified && linked(node, "camera_mode");
    const isMergedOnly = () => unified && !modeLinked() && cameraMode() === "merged_lora_only";
    const isTrainedMode = () => atelier || (unified && !modeLinked() && cameraMode() === "camera_and_lora");
    const root = document.createElement("div");
    root.className = "rs-camera-editor";
    root.style.cssText = "height:100%;overflow:auto;background:#1e2530;color:#eee;padding:8px;box-sizing:border-box;font:12px sans-serif";
    const toolbar = document.createElement("div");
    toolbar.style.cssText = "display:flex;flex-wrap:wrap;gap:5px";
    const orbitMode = () => node.properties?.rs_camera_control_mode === "orbit";
    const buttonStyle = "color:#eee;background:#344257;border:1px solid #60758d;border-radius:3px;padding:4px 6px;cursor:pointer";
    const modeGroup = document.createElement("div");
    modeGroup.setAttribute("role", "group");
    modeGroup.style.cssText = "display:flex;gap:2px;margin:0 0 6px";
    const modeButtons = [
        [false, ["Dials", "다이얼", "ダイヤル", "转盘", "轉盤"]],
        [true, ["3D Orbit", "3D 오비트", "3Dオービット", "3D 环绕", "3D 環繞"]],
    ].map(([orbit, labels]) => {
        const button = document.createElement("button");
        button.type = "button";
        button.style.cssText = buttonStyle;
        button.onclick = () => {
            if (orbit === orbitMode()) return;
            if (drag && canvas.hasPointerCapture(drag.pointerId)) canvas.releasePointerCapture(drag.pointerId);
            drag = null;
            node.properties ??= {};
            if (orbit) node.properties.rs_camera_control_mode = "orbit";
            else delete node.properties.rs_camera_control_mode;
            node.setDirtyCanvas?.(true, true);
            render();
        };
        modeGroup.append(button);
        return [button, orbit, labels];
    });
    const presets = [
        [["Front", "정면", "正面", "正面"], {azimuth:0,elevation:0}],
        ...(atelier || unified ? [
            [["Face left", "화면 왼쪽", "画面左向き", "面向左侧", "面向左側"], {azimuth:-90,elevation:0}],
            [["Face right", "화면 오른쪽", "画面右向き", "面向右侧", "面向右側"], {azimuth:90,elevation:0}],
        ] : [[["Side", "측면", "側面", "侧面", "側面"], {azimuth:90,elevation:0}]]),
        [["Back", "후면", "背面", "背面"], {azimuth:180,elevation:0}],
        [["Above", "위에서", "上から", "俯视", "俯視"], {azimuth:0,elevation:60}],
        [["Below", "아래서", "下から", "仰视", "仰視"], {azimuth:0,elevation:-45}],
        [["Close", "가까이", "近く", "近景"], {distance:.25}],
        [["Wide", "멀리", "遠く", "远景", "遠景"], {distance:1}],
        [["Random", "랜덤 구도", "ランダム", "随机视角", "隨機視角"], null],
        [["Reset", "초기화", "リセット", "重置"], {...defaults,random_mode:"off",random_seed:0}],
    ];
    const buttons = [];
    for (const [labels, changes] of presets) {
        const b = document.createElement("button"); b.type = "button";
        b.style.cssText = buttonStyle;
        b.onclick = () => {
            editCamera(changes ? {...values(node),random_mode:"off", ...changes} : {
                random_mode: widget(node,"random_mode")?.value === "full" ? "full" : "balanced",
                random_seed: Math.floor(Math.random()*4294967296),
            });
        };
        buttons.push([b, labels]); toolbar.append(b);
    }
    const canvas = document.createElement("canvas");
    canvas.width = 640; canvas.height = 350; canvas.tabIndex = 0;
    canvas.setAttribute("aria-label", "Camera view control");
    canvas.style.cssText = "width:100%;height:auto;aspect-ratio:640/350;display:block;touch-action:none;cursor:crosshair";
    const notice = document.createElement("div"), output = document.createElement("pre");
    notice.style.cssText = "line-height:1.45;color:#bcc8d8";
    output.style.cssText = "white-space:pre-wrap;word-break:break-word;line-height:1.4;color:#99d4e8;margin:7px 0";
    root.append(modeGroup, toolbar, canvas, notice, output);
    const layoutNotice=document.createElement("div"), layoutCanvas=document.createElement("canvas");
    layoutNotice.style.cssText="line-height:1.45;color:#b8d8c8;margin-top:7px";
    layoutCanvas.width=640;layoutCanvas.height=360;
    layoutCanvas.setAttribute("aria-label","Camera character mask layout preview");
    layoutCanvas.style.cssText="display:block;width:100%;height:180px;object-fit:contain;background:#111820";
    root.append(layoutNotice,layoutCanvas);
    for (const event of ["pointerdown", "wheel", "keydown"]) root.addEventListener(event, e => e.stopPropagation());
    let executed = null, executedView = null, executedLayout=null, executedMode=null, resolvedSyntax=null, regions=[];
    let drag = null, editing = false, trainedViews, trainedViewsLoading = false, linkedView, lastUnifiedLayout = null;
    function ensureTrainedViews() {
        if (trainedViews || trainedViewsLoading) return;
        trainedViewsLoading = true;
        loadAtelierViews().then(
            views => { trainedViews = views; trainedViewsLoading = false; render(); },
            error => { trainedViewsLoading = false; console.warn(error); },
        );
    }
    function syncUnifiedLayout(forceResize = false) {
        if (!unified) return;
        const linkedMode = modeLinked(), modeName = cameraMode();
        const merged = !linkedMode && modeName === "merged_lora_only";
        const promptOnly = !linkedMode && modeName === "prompt_only";
        const layoutKey = linkedMode ? "linked" : modeName;
        for (const w of node.widgets ?? []) {
            if (w.name !== "control_after_generate" &&
                (w.serialize === false || w.options?.serialize === false || w.type === "rs_mc_display")) continue;
            if (w.type?.startsWith("converted-widget")) continue;
            const hide = merged ? !unifiedMergedWidgets.has(w.name) : promptOnly && unifiedLoraOnlyWidgets.has(w.name);
            if (hide && !w.rsCameraVisible) {
                w.rsCameraVisible = { type: w.type, computeSize: w.computeSize, hidden: w.hidden };
                w.type = "rs-camera-hidden";
                w.hidden = true;
                w.computeSize = () => [0, -4];
                if (w.inputEl) w.inputEl.hidden = true;
            } else if (!hide && w.rsCameraVisible) {
                if (w.type === "rs-camera-hidden") Object.assign(w, w.rsCameraVisible);
                delete w.rsCameraVisible;
                if (w.inputEl) w.inputEl.hidden = false;
            }
        }
        if (merged && drag) {
            if (canvas.hasPointerCapture(drag.pointerId)) canvas.releasePointerCapture(drag.pointerId);
            drag = null;
        }
        root.style.display = merged ? "none" : "";
        custom.hidden = merged;
        const changed = lastUnifiedLayout !== null && lastUnifiedLayout !== layoutKey;
        lastUnifiedLayout = layoutKey;
        if (changed || forceResize) {
            const size = node.computeSize?.();
            if (size) node.setSize?.([Math.max(380, node.size?.[0] ?? 0, size[0]), size[1]]);
            node.setDirtyCanvas?.(true, true);
        }
    }
    function displayedValues() {
        const view = {...values(node), ...executedView};
        for (const axis of ["azimuth", "elevation"]) {
            if (linked(node, axis) && linkedView?.[axis] !== undefined) view[axis] = linkedView[axis];
        }
        return view;
    }
    function editCamera(changes) {
        editing = true;
        try {
            setCameraValues(node, changes);
        } finally {
            editing = false;
        }
        render();
    }
    function render(forceResize = false) {
        syncUnifiedLayout(forceResize);
        const v = displayedValues();
        if (isMergedOnly()) return;
        const c = canvas.getContext("2d"), orbit = orbitMode();
        modeGroup.setAttribute("aria-label", text("Camera control mode", "카메라 조작 모드", "カメラ操作モード", "相机操作模式", "相機操作模式"));
        layoutCanvas.setAttribute("aria-label", text("Camera character mask layout preview", "카메라 캐릭터 마스크 배치 미리보기", "カメラ人物マスク配置プレビュー", "相机角色蒙版布局预览", "相機角色遮罩配置預覽"));
        for (const [b, activeInOrbit, labels] of modeButtons) {
            const active = activeInOrbit === orbit;
            b.textContent = text(...labels);
            b.setAttribute("aria-pressed", String(active));
            b.style.background = active ? "#315e70" : "#344257";
            b.style.borderColor = active ? "#8bd0e5" : "#60758d";
        }
        for (const [b, labels] of buttons) b.textContent = text(...labels);
        if (orbit) drawCameraOrbit(c, v);
        else drawCameraDiagram(c,v);
        canvas.style.cursor = orbit ? (drag ? "grabbing" : "grab") : "crosshair";
        const instructions = orbit ? text(
            "Drag to orbit. Wheel: distance · Shift+wheel: tilt.",
            "드래그: 인물 주위를 회전 · 휠: 거리 · Shift+휠: 기울기.",
            "ドラッグで周回。ホイール:距離・Shift:傾き。",
            "拖动环绕角色。滚轮：距离 · Shift+滚轮：倾斜。",
            "拖曳環繞角色。滾輪：距離 · Shift+滾輪：傾斜。") : text(
            "Click or drag from each centre: left sets direction, right sets height. Wheel: distance; Shift+wheel: tilt.",
            "각 중심에서 마우스 방향으로 클릭·드래그: 왼쪽은 방향, 오른쪽은 높이. 휠: 거리, Shift+휠: 기울기.",
            "各中心からマウス方向へクリック・ドラッグ。左:方向、右:高さ。ホイール:距離、Shift:傾き。",
            "从各中心朝鼠标方向点击或拖动。左:方向，右:高度。滚轮:距离，Shift+滚轮:倾斜。",
            "從各中心朝滑鼠方向點擊或拖曳。左:方向，右:高度。滾輪:距離，Shift+滾輪:傾斜。");
        canvas.setAttribute("aria-label", instructions);
        const links = [...(unified ? ["camera_mode"] : []), ...Object.keys(defaults), "random_mode", "random_seed"].filter(k => linked(node, k));
        notice.textContent = instructions;
        if (links.length) notice.textContent += " " + text(
            "Linked controls resolve on execution: ", "연결 항목은 실행 시 확정: ", "接続項目は実行時に確定: ",
            "连接项在执行时确定: ", "連接項在執行時確定: ") + links.join(", ");
        if ((widget(node,"random_mode")?.value ?? "off") !== "off") notice.textContent += " " + text(
            "Random view: fixed seed repeats; randomize changes each run. Drag/presets return to manual.",
            "랜덤 구도: fixed는 유지, randomize는 매번 변경. 드래그·프리셋은 수동으로 전환합니다.",
            "ランダム: fixedで再現、randomizeで毎回変更。ドラッグ・プリセットで手動に戻ります。",
            "随机视角: fixed重复，randomize每次改变。拖动或预设切回手动。",
            "隨機視角: fixed重複，randomize每次改變。拖曳或預設切回手動。");
        const syntax=linked(node,"building_pipe") && resolvedSyntax ? resolvedSyntax : widget(node,"prompt_syntax")?.value ?? "ComfyUI";
        const trained = isTrainedMode() || (modeLinked() && executedMode === "camera_and_lora");
        if (trained) ensureTrainedViews();
        if (modeLinked() && executedMode === "merged_lora_only") {
            output.textContent = text("Last run: merged LoRA only", "마지막 실행: 병합 LoRA 전용",
                "前回実行: 統合LoRAのみ", "上次执行：仅合并 LoRA", "上次執行：僅合併 LoRA");
        } else if (modeLinked() && !trained && executed === null) {
            output.textContent = text(
                "Camera mode resolves on execution.",
                "카메라 모드는 실행 시 확정됩니다.",
                "カメラモードは実行時に確定します。",
                "相机模式在执行时确定。",
                "相機模式在執行時確定。");
        } else if (trained) {
            const waiting = !executedView && links.some(name =>
                ["azimuth", "elevation"].includes(name) ? linkedView?.[name] === undefined :
                    ["enabled", "strength", "random_mode", "random_seed", "camera_mode"].includes(name));
            if (executed === "" || (executed === null && !waiting && (!v.enabled || !v.strength))) {
                output.textContent = text("Camera OFF", "카메라 꺼짐", "カメラOFF", "相机已关闭", "相機已關閉");
            } else {
                const applied = executed && trainedViews?.find(({tags}) => executed === tags || executed.startsWith(tags + ", "));
                const view = applied || (!waiting && trainedViews && nearestAtelierView(trainedViews, v));
                if (view) {
                    const azimuth = view.azimuth === null ? "—" : `${view.azimuth.toFixed(1)}°`;
                    const title = text("LoRA trained view", "LoRA 학습 시점", "LoRA学習視点", "LoRA 训练视角", "LoRA 訓練視角");
                    output.textContent = `${title} · ${azimuth} / ${view.elevation.toFixed(1)}°\n${executed ?? view.tags}`;
                } else {
                    output.textContent = executed ?? text(
                        "Run to see the nearest trained view.",
                        "실행하면 가장 가까운 학습 시점이 표시됩니다.",
                        "実行すると最も近い学習視点を表示します。",
                        "运行后显示最近训练视角。", "執行後顯示最接近的訓練視角。");
                }
            }
        } else {
            output.textContent = executed === "" || (executed === null && (!v.enabled || !v.strength)) ? text("Camera OFF", "카메라 꺼짐", "カメラOFF", "相机已关闭", "相機已關閉") :
                executed ?? cameraCaption(cameraWeights(v), syntax, widget(node,"weighting")?.value ?? "weighted");
        }
        if(linked(node,"building_pipe") && !resolvedSyntax) notice.textContent += " " + text(
            "Context syntax resolves on execution; this preview uses the selected syntax.",
            "컨텍스트 문법은 실행 시 확정됩니다. 현재 미리보기는 선택한 문법을 사용합니다.",
            "接続コンテキストの構文は実行時に確定。現在は選択した構文で表示。",
            "上下文语法在执行时确定；当前预览使用所选语法。",
            "上下文語法在執行時確定；目前預覽使用所選語法。");
        const mode=executedLayout?.mode??v.layout_sync, aspect=executedLayout?.aspect??v.canvas_aspect;
        const sync=v.enabled&&v.strength&&mode!=="fixed";
        const perspective=sync&&mode==="perspective";
        layoutNotice.textContent=regions.length ? text(
            "Last executed input regions · layout mode: ",
            "마지막 실행 입력의 영역 · 배치 연동: ",
            "直前の入力領域・配置モード: ",
            "上次执行的输入区域 · 布局模式: ",
            "上次執行的輸入區域 · 配置模式: ")+(!sync ? text("fixed","고정","固定","固定") : text("distance / tilt","거리 / 기울기","距離 / 傾き","距离 / 倾斜","距離 / 傾斜")) : text(
            "Run once to load input masks. Upstream edits need another run. Set aspect = output width / height.",
            "한 번 실행하면 입력 마스크를 표시합니다. 상위 배치를 바꾸면 다시 실행하세요. 화면 비율=생성 너비÷높이.",
            "一度実行してマスクを表示。上流の変更後は再実行。比率=出力幅÷高さ。",
            "执行一次以显示蒙版。上游编辑后需重新执行。比例=输出宽÷高。",
            "執行一次以顯示遮罩。上游編輯後需重新執行。比例=輸出寬÷高。");
        if(perspective) layoutNotice.textContent=text(
            "Flat-plane perspective: near side grows, far side shrinks. No 3D silhouette/occlusion. ±90° collapses the plane; change the angle. Text stays fixed.",
            "평면 원근: 가까운 쪽은 커지고 먼 쪽은 작아집니다. 입체 형상·가림은 복원하지 않습니다. ±90°에서는 선이 되므로 각도를 바꾸세요. 글자는 고정.",
            "平面の遠近変形。近側は拡大、遠側は縮小。立体形状・遮蔽は復元しません。±90°は線になるため角度を変更。文字枠は固定。",
            "平面透视：近大远小，不重建立体轮廓或遮挡。±90°会退化成线，请调整角度。文本固定。",
            "平面透視：近大遠小，不重建立體輪廓或遮擋。±90°會退化成線，請調整角度。文字固定。")+(regions.length?"":" "+text("Run once to load masks.","입력 마스크를 보려면 한 번 실행하세요.","マスク表示は一度実行。","执行一次以加载蒙版。","執行一次以載入遮罩。"));
        const lc=layoutCanvas.getContext("2d"), W=640,H=Math.max(64,Math.round(640/aspect));
        if(layoutCanvas.height!==H)layoutCanvas.height=H;
        lc.clearRect(0,0,W,H);lc.strokeStyle="#6b7b8b";lc.strokeRect(0,0,W,H);
        const point=(x,y,isText)=>sync&&!isText?projectLayout(x,y,v.distance,v.roll,aspect,v.azimuth,v.elevation,perspective):[x,y];
        const regionColors=["#ff8d91","#81bcff","#94dd9d","#ffd27f","#c3a0ff"];
        for(const region of regions){
            const isText=region.kind==="text";lc.fillStyle=regionColors[(region.id-1)%regionColors.length];lc.strokeStyle=lc.fillStyle;lc.globalAlpha=.45;
            if(region.mask){
                const mask=region.mask,bits=atob(mask.bits);
                if(perspective&&!isText){
                    for(let y=0;y<mask.height;y++)for(let x=0;x<mask.width;x++){
                        const i=y*mask.width+x;if(!(bits.charCodeAt(i>>3)&(128>>(i%8))))continue;
                        const ps=[[x,y],[x+1,y],[x+1,y+1],[x,y+1]].map(([a,b])=>point(a/mask.width,b/mask.height,false));
                        lc.beginPath();ps.forEach(([a,b],j)=>j?lc.lineTo(a*W,b*H):lc.moveTo(a*W,b*H));lc.closePath();lc.fill();
                    }
                }else{
                lc.save();
                lc.translate(W/2,H/2);if(sync){lc.rotate(v.roll*Math.PI/180);const scale=2**(2*(.5-v.distance));lc.scale(scale,scale);}lc.translate(-W/2,-H/2);
                for(let y=0;y<mask.height;y++)for(let x=0;x<mask.width;x++){const i=y*mask.width+x;if(bits.charCodeAt(i>>3)&(128>>(i%8)))lc.fillRect(x/mask.width*W,y/mask.height*H,W/mask.width,H/mask.height);}
                lc.restore();
                }
            }else if(region.box){
                const [l,t,r,b]=region.box,ps=[[l,t],[r,t],[l,b],[r,b]].map(([x,y])=>point(x,y,isText));
                const left=Math.max(0,Math.min(...ps.map(p=>p[0]))),right=Math.min(1,Math.max(...ps.map(p=>p[0]))),top=Math.max(0,Math.min(...ps.map(p=>p[1]))),bottom=Math.min(1,Math.max(...ps.map(p=>p[1])));
                if(right>left&&bottom>top)lc.fillRect(left*W,top*H,(right-left)*W,(bottom-top)*H);
            }
            lc.globalAlpha=1;const [cx,cy]=point(region.x,region.y,isText);lc.beginPath();lc.arc(cx*W,cy*H,5,0,Math.PI*2);lc.fill();lc.font="18px sans-serif";lc.fillText(String(region.id),cx*W+8,cy*H-8);
        }
    }
    function pointerPosition(e) {
        const r=canvas.getBoundingClientRect();
        if (!(r.width>0 && r.height>0)) return null;
        return [(e.clientX-r.left)*canvas.width/r.width,(e.clientY-r.top)*canvas.height/r.height];
    }
    function applyManual({azimuth, elevation, distance, roll}, change) {
        editCamera({random_mode:"off", azimuth, elevation, distance, roll, ...change});
    }
    function applyDialPointer(e,p) {
        const change=cameraPointerAngle(drag.axis,...p);
        if (Object.keys(change).length) applyManual(drag, change);
        e.preventDefault();
    }
    canvas.onpointerdown=e=>{
        if(e.button!==0 || drag)return;
        const p=pointerPosition(e);if(!p)return;
        if (orbitMode()) {
            if (linked(node, "azimuth") && linked(node, "elevation")) return;
            drag = {pointerId:e.pointerId, position:p};
            canvas.style.cursor = "grabbing";
            e.preventDefault();
        } else {
            const axis=p[0]<324 ? "azimuth" : "elevation", cx=axis === "azimuth" ? 164 : 456;
            if(Math.hypot(p[0]-cx,p[1]-164)>120)return;
            drag={axis,pointerId:e.pointerId,...values(node)};
            applyDialPointer(e,p);
        }
        canvas.setPointerCapture(e.pointerId);canvas.focus();
    };
    canvas.onpointermove=e=>{
        if(!drag || e.pointerId!==drag.pointerId)return;
        const p=pointerPosition(e);if(!p)return;
        if (drag.axis) {
            applyDialPointer(e,p);
        } else {
            const [x, y] = drag.position;
            const dx = p[0] - x, dy = y - p[1];
            drag.position = p;
            if ((!dx || linked(node, "azimuth")) && (!dy || linked(node, "elevation"))) return;
            const v = displayedValues();
            applyManual(v, {
                azimuth: dx ? wrapAzimuth(v.azimuth + dx * .65) : v.azimuth,
                elevation: v.elevation + dy * .65,
            });
            e.preventDefault();
        }
    };
    canvas.onpointerup=canvas.onpointercancel=canvas.onlostpointercapture=e=>{
        if(e.pointerId!==drag?.pointerId)return;
        drag=null;
        canvas.style.cursor = orbitMode() ? "grab" : "crosshair";
    };
    canvas.addEventListener("wheel",e=>{
        e.preventDefault();const v=orbitMode() ? displayedValues() : values(node),step=Math.sign(e.deltaY);
        applyManual(v, e.shiftKey ? {roll:v.roll+step*2} : {distance:v.distance+step*.025});
    },{passive:false});
    canvas.onkeydown=e=>{
        const v=orbitMode() ? displayedValues() : values(node);
        const change={ArrowLeft:{azimuth:v.azimuth-5},ArrowRight:{azimuth:v.azimuth+5},ArrowUp:{elevation:v.elevation+5},ArrowDown:{elevation:v.elevation-5}}[e.key];
        if(change){
            e.preventDefault();
            if (orbitMode() && change.azimuth !== undefined) change.azimuth = wrapAzimuth(change.azimuth);
            applyManual(v, change);
        }
    };
    for(const w of node.widgets ?? []){
        if(![...Object.keys(defaults),"weighting","prompt_syntax","scope","random_mode","random_seed","visible_details","camera_mode","lora_strength","anima_lora"].includes(w.name))continue;
        const previous=w.callback;
        w.callback=function(...args){const result=previous?.apply(this,args);executed=null;executedView=null;executedLayout=null;executedMode=null;if(!editing)render();return result;};
    }
    const custom=node.addDOMWidget("rs_camera_editor","rs_camera_editor",root,{serialize:false,hideOnZoom:false});
    custom.computeSize=()=>isMergedOnly() ? [0,-4] : [360,670];custom.serialize=false;
    const previous=node.onExecuted;
    node.onExecuted = function(message) {
        const result = previous?.apply(this, arguments);
        resolvedSyntax = message?.camera_syntax?.[0] ?? null;
        executed = message?.camera_caption?.[0] ?? null;
        executedView = message?.camera_values?.[0] ?? null;
        executedMode = message?.camera_mode?.[0] ?? null;
        const manualView = !linked(node, "random_mode") && (widget(node, "random_mode")?.value ?? "off") === "off";
        linkedView = manualView ? executedView : null;
        executedLayout = message?.camera_layout?.[0] ?? null;
        regions = message?.camera_regions?.[0] ?? [];
        render();
        return result;
    };
    const configured=node.onConfigure;
    node.onConfigure=function(){const result=configured?.apply(this,arguments);migrateCameraPipe(this);executed=null;linkedView=executedView=null;executedLayout=null;executedMode=null;resolvedSyntax=null;regions=[];render(true);return result;};
    const graphConfigured=node.onGraphConfigured;
    node.onGraphConfigured=function(){const result=graphConfigured?.apply(this,arguments);render(true);return result;};
    const connections=node.onConnectionsChange;
    node.onConnectionsChange=function(){const result=connections?.apply(this,arguments);executed=null;linkedView=executedView=null;executedLayout=null;executedMode=null;resolvedSyntax=null;regions=[];render(true);return result;};
    node.rsCameraEditor={root,render};render();
    if (atelier) ensureTrainedViews();
}

app.registerExtension({
    name:"RS.AtelierSphereCameraControl",
    async beforeRegisterNodeDef(nodeType,nodeData){
        if(nodeData.name!=="RSAtelierSphereCameraControl")return;
        registerCameraEditor(nodeType,nodeData,true);
    },
});

app.registerExtension({
    name:"RS.UnifiedCameraControl",
    async beforeRegisterNodeDef(nodeType,nodeData){
        if(nodeData.name!=="RSUnifiedCameraControl")return;
        registerCameraEditor(nodeType,nodeData,"unified");
    },
});

function registerCameraEditor(nodeType,nodeData,mode=false) {
    if(nodeData.input?.optional) delete nodeData.input.optional.context;
    const previous=nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated=function(){
        const result=previous?.apply(this,arguments);addCameraEditor(this,mode);
        this.setSize?.([Math.max(380,this.size[0]),this.computeSize()[1]]);return result;
    };
}

// The NAI editor can register the shared node first when both packages load.
// NAI can also supply this ID's backend definition. Set its menu metadata
// before LiteGraph and the Vue node library both consume the definitions.
app.registerExtension({
    name: "RS.LegacyCameraDefinition",
    addCustomNodeDefs(defs) {
        const shared = defs.RSCameraControl;
        if (shared) {
            shared.category = defs.RSAnimaCameraMultiLoRA?.category ?? "RS MultiCharacter/Legacy";
            shared.deprecated = true;
        }
    },
});

globalThis[Symbol.for("raspie.camera.addEditor")] = addCameraEditor;
if(!globalThis[Symbol.for("raspie.camera.editor")]){
    globalThis[Symbol.for("raspie.camera.editor")]=true;
    app.registerExtension({
        name:"RS.CameraControl",
        async beforeRegisterNodeDef(nodeType,nodeData){
            if(nodeData.name!=="RSCameraControl")return;
            registerCameraEditor(nodeType,nodeData);
        },
    });
}
