// SPDX-License-Identifier: GPL-3.0-only
import * as T from 'three';
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js';
import {TransformControls} from 'three/examples/jsm/controls/TransformControls.js';
import {JOINTS,defaultScene,mannequin as legacyMannequin,skeleton as legacySkeleton,rotation,mv,sub,mm} from './model.mjs';
import {initRig,rigControls,defaultRigScene,defaultPerson,preset,rigMannequin,rigSkeleton} from './mhr.mjs';
import {applyImagePose} from './image_scene.mjs';
import {addSceneBodyPicker, formatSceneWildcard, parseSceneWildcard} from './scene_wildcard.mjs';
const startupFailures = {
    en: 'Cannot start the 3D editor.', ko: '3D 편집기를 열 수 없습니다.',
    ja: '3D エディターを開けません。', zh: '无法打开 3D 编辑器。', 'zh-TW': '無法開啟 3D 編輯器。',
};
function resolveLocale(value) {
    const trimmed = typeof value === 'string' ? value.trim() : value;
    const raw = trimmed || globalThis.navigator?.language || 'en';
    const normalized = String(raw).trim().replaceAll('_', '-').toLowerCase();
    if (/^zh(?:-|$)/.test(normalized)) {
        if (normalized.split('-').includes('hans')) return 'zh';
        return /(?:^|-)(?:hant|tw|hk|mo)(?:-|$)/.test(normalized) ? 'zh-TW' : 'zh';
    }
    return /^ko(?:-|$)/.test(normalized) ? 'ko' : /^ja(?:-|$)/.test(normalized) ? 'ja' : 'en';
}
const requested = new URLSearchParams(location.search).get('lang');
const initialLocale = resolveLocale(requested);
async function startEditor(){
const bodyResponse=await fetch(new URL('./mhr-body.json.gz',import.meta.url));
if(!bodyResponse.ok)throw Error(`MHR (HTTP ${bodyResponse.status})`);
initRig(await new Response(bodyResponse.body.pipeThrough(new DecompressionStream('gzip'))).json());
const skeleton=p=>state.version===2?rigSkeleton(p):legacySkeleton(p);
const mannequin=p=>state.version===2?rigMannequin(p):legacyMannequin(p);
const jointNames=()=>state.version===2?(rigSkeleton(person()).visible.length?rigSkeleton(person()).visible:['head']):Object.keys(JOINTS);

const $=id=>document.getElementById(id),colors=[0xff8d91,0x81bcff,0x94dd9d,0xffd27f,0xc3a0ff];
const messages={
 ko:{intro:'3D 마네킹으로 캐릭터 영역 마스크를 만듭니다. 구도 유도용이며 정확한 포즈를 보장하지 않습니다.',character:'캐릭터',add:'추가',copy:'복제',remove:'삭제',number:'프롬프트 번호',joint:'관절',rotate:'관절 회전',move:'인물 이동',height:'키 배율',width:'몸통 너비',preset:'포즈',setPose:'포즈 적용',resetPerson:'선택한 인물 초기화',camera:'카메라 / 캔버스',front:'정면',side:'측면',back:'후면',masks:'파이프 마스크',clipping:'화면 밖으로 나간 마스크만 잘라냅니다. 완전히 가려지면 보이는 마스크가 빌 수 있습니다. 인물의 좌우 위치가 바뀌어도 번호는 유지됩니다.',undo:'실행 취소',redo:'다시 실행',save:'장면 저장',load:'장면 불러오기',apply:'노드에 적용',help:'빈 공간 드래그: 카메라 회전 · 우클릭 드래그: 이동 · 휠: 확대 · 관절 선택 후 회전 고리 드래그. 현재 카메라로 마스크를 만듭니다.',full:'전체 실루엣 (겹침 유지)',visible:'보이는 실루엣 (가림 제거)',applied:'장면을 노드에 적용했습니다.',ready:'편집 후 노드에 적용하세요.'},
 ja:{intro:'3Dマネキンから人物マスクを作ります。構図の目安で、正確なポーズを保証しません。',character:'人物',add:'追加',copy:'複製',remove:'削除',number:'プロンプト番号',joint:'関節',rotate:'関節を回転',move:'人物を移動',height:'身長倍率',width:'体の幅',preset:'ポーズ',setPose:'ポーズを適用',resetPerson:'選択人物をリセット',camera:'カメラ / キャンバス',front:'正面',side:'側面',back:'背面',masks:'パイプのマスク',clipping:'キャンバス外のみ切り取ります。完全に隠れると可視マスクは空になります。左右が入れ替わっても人物番号は固定です。',undo:'元に戻す',redo:'やり直す',save:'シーンを保存',load:'シーンを開く',apply:'ノードに適用',help:'空白をドラッグ: カメラ回転 · 右ドラッグ: 移動 · ホイール: ズーム · 関節を選びリングで回転。現在のカメラでマスクを作ります。',full:'全体シルエット（重複）',visible:'可視シルエット（遮蔽）',applied:'シーンをノードに適用しました。',ready:'編集後、ノードに適用してください。'},
 zh:{intro:'使用3D人体生成角色区域遮罩。仅引导构图，不保证精确姿势。',character:'角色',add:'添加',copy:'复制',remove:'删除',number:'提示词编号',joint:'关节',rotate:'旋转关节',move:'移动人物',height:'身高倍率',width:'身体宽度',preset:'姿势',setPose:'应用姿势',resetPerson:'重置所选人物',camera:'相机 / 画布',front:'正面',side:'侧面',back:'背面',masks:'管道遮罩',clipping:'只裁剪画布之外的遮罩。完全遮挡时可见遮罩可能为空。人物交换左右位置也保持编号。',undo:'撤销',redo:'重做',save:'保存场景',load:'加载场景',apply:'应用到节点',help:'拖动空白：旋转相机 · 右键拖动：平移 · 滚轮：缩放 · 选择关节后拖动旋转环。使用当前相机生成遮罩。',full:'完整轮廓（保留重叠）',visible:'可见轮廓（排除遮挡）',applied:'已应用到节点。',ready:'编辑后应用到节点。'},
 'zh-TW':{intro:'使用3D人體產生角色區域遮罩。僅引導構圖，不保證精確姿勢。',character:'角色',add:'新增',copy:'複製',remove:'刪除',number:'提示詞編號',joint:'關節',rotate:'旋轉關節',move:'移動人物',height:'身高倍率',width:'身體寬度',preset:'姿勢',setPose:'套用姿勢',resetPerson:'重設所選人物',camera:'相機 / 畫布',front:'正面',side:'側面',back:'背面',masks:'管線遮罩',clipping:'只裁剪畫布外的遮罩。完全遮擋時可見遮罩可能為空。人物交換左右位置也保持編號。',undo:'復原',redo:'重做',save:'儲存場景',load:'載入場景',apply:'套用到節點',help:'拖動空白：旋轉相機 · 右鍵拖動：平移 · 滾輪：縮放 · 選取關節後拖動旋轉環。使用目前相機產生遮罩。',full:'完整輪廓（保留重疊）',visible:'可見輪廓（排除遮擋）',applied:'已套用到節點。',ready:'編輯後套用到節點。'},
};
let state=defaultRigScene(),selected=1,joint='left_elbow',mode='rotate',locale=initialLocale,history=[],future=[],rebuilding=false,dragging=false,initialized=false;
let previewTimer,previewRequest=0;
const person=()=>state.people.find(p=>p.id===selected),token=location.hash.slice(1);
const tell=(type,extra={})=>{if(parent!==window)parent.postMessage({type,token,...extra},location.origin);};
const status=s=>{$('status').textContent=s;};
const text=(key,fallback)=>messages[locale]?.[key]??fallback;
// Render display names separately from the joint and preset IDs stored in a scene.
const controlLabels = {
    editorTitle: ['RS 3D 포즈 마스크', 'RS 3Dポーズマスク', 'RS 3D 姿势蒙版', 'RS 3D 姿勢遮罩'],
    standing: ['서기', '立つ', '站立', '站立'],
    wave: ['손 흔들기', '手を振る', '挥手', '揮手'],
    seated: ['앉기', '座る', '坐下', '坐下'],
    reach: ['앞으로 팔 뻗기', '前に手を伸ばす', '向前伸手', '向前伸手'],
    outline: ['포즈 이미지 윤곽선', 'ポーズ画像の輪郭線', '姿势图轮廓线', '姿勢圖輪廓線'],
    poseSample: ['로컬 포즈 선택', 'ローカルポーズを選択', '选择本地姿势', '選取本機姿勢'],
    scenePresets: ['장면 프리셋', 'シーンプリセット', '场景预设', '場景預設'],
    scenePeople: ['인원수', '人数', '人数', '人數'],
    sceneRating: ['등급', 'レーティング', '分级', '分級'],
    sceneRatingQ: ['Q (사용자 추가)', 'Q（ユーザー追加）', 'Q（自定义）', 'Q（自行新增）'],
    sceneRatingE: ['E (사용자 추가)', 'E（ユーザー追加）', 'E（自定义）', 'E（自行新增）'],
    allRatings: ['전체', 'すべて', '全部', '全部'],
    loadPreset: ['프리셋 불러오기', 'プリセットを読み込む', '加载预设', '載入預設'],
    useSceneWildcard: ['이 조건으로 랜덤 장면 사용', 'この条件でランダムシーンを使う', '按此条件使用随机场景', '依此條件使用隨機場景'],
    wildcardEnabled: ['랜덤 장면 사용 중', 'ランダムシーンが有効', '已启用随机场景', '已啟用隨機場景'],
    actionTags: ['전역 프롬프트에 더할 동작 태그', '共通プロンプトに追加する動作タグ', '添加到全局提示词的动作标签', '加入全域提示詞的動作標籤'],
    actionTagsHint: ['쉼표로 구분 · 비워 두면 추가하지 않음', 'カンマ区切り・空欄なら追加なし', '用逗号分隔，留空则不添加', '用逗號分隔，留空則不加入'],
    projectedMasks: ['화면에 투영된 캐릭터 마스크', '投影したキャラクターマスク', '投影的角色蒙版', '投影的角色遮罩'],
    availableSlot: ['1~10 사이에서 아직 쓰지 않은 인물 번호를 고르세요.', '1～10 の未使用の人物番号を選んでください。', '请选择 1 到 10 之间未使用的人物编号。', '請選取 1 到 10 之間尚未使用的人物編號。'],
    canvasRange: ['가로와 세로를 각각 64~16384픽셀로 지정하세요.', '幅と高さはそれぞれ 64～16384 ピクセルで指定してください。', '宽度和高度均须为 64 至 16384 像素。', '寬度和高度都須為 64 至 16384 像素。'],
    imageType: ['20MB 이하의 PNG, JPEG 또는 WebP 이미지를 선택하세요.', '20 MB 以下の PNG、JPEG、WebP 画像を選んでください。', '请选择不超过 20 MB 的 PNG、JPEG 或 WebP 图像。', '請選擇不超過 20 MB 的 PNG、JPEG 或 WebP 影像。'],
    newScene: ['이미지를 3D로 변환하려면 새 MHR 장면을 만드세요.', '画像を 3D にするには、新しい MHR シーンを作成してください。', '要从图像生成 3D 姿势，请新建 MHR 场景。', '若要從影像產生 3D 姿勢，請建立新的 MHR 場景。'],
    sceneSize: ['100KB 이하의 장면 파일을 선택하세요.', '100 KB 以下のシーンファイルを選んでください。', '请选择不超过 100 KB 的场景文件。', '請選擇不超過 100 KB 的場景檔案。'],
    libraryError: ['로컬 포즈 목록을 읽을 수 없습니다.', 'ローカルポーズ一覧を読み込めません。', '无法读取本地姿势库。', '無法讀取本機姿勢庫。'],
    invalidScene: ['3D 장면이 올바르지 않습니다.', '3D シーンが無効です。', '3D 场景无效。', '3D 場景無效。'],
    poseCount: ['로컬 포즈 {count}개', 'ローカルポーズ {count} 件', '本地姿势：{count} 个', '本機姿勢：{count} 個'],
    emptyLibrary: ['로컬 포즈가 없습니다. ComfyUI/models/rs_pose3d에 library.json을 추가하세요.', 'ローカルポーズがありません。ComfyUI/models/rs_pose3d に library.json を追加してください。', '没有本地姿势。请在 ComfyUI/models/rs_pose3d 下添加 library.json。', '沒有本機姿勢。請在 ComfyUI/models/rs_pose3d 下新增 library.json。'],
    pelvis: ['골반', '骨盤', '骨盆', '骨盆'], chest: ['가슴', '胸', '胸部', '胸部'],
    neck: ['목', '首', '颈部', '頸部'], head: ['머리', '頭', '头部', '頭部'],
    clavicle: ['쇄골', '鎖骨', '锁骨', '鎖骨'], shoulder: ['어깨', '肩', '肩部', '肩部'],
    elbow: ['팔꿈치', '肘', '肘部', '肘部'], wrist: ['손목', '手首', '手腕', '手腕'],
    hip: ['고관절', '股関節', '髋关节', '髖關節'], knee: ['무릎', '膝', '膝部', '膝部'],
    ankle: ['발목', '足首', '脚踝', '腳踝'], toes: ['발가락', '足の指', '脚趾', '腳趾'],
    thumb: ['엄지', '親指', '拇指', '拇指'], index: ['검지', '人差し指', '食指', '食指'],
    middle: ['중지', '中指', '中指', '中指'], ring: ['약지', '薬指', '无名指', '無名指'],
    pinky: ['새끼손가락', '小指', '小指', '小指'],
    left: ['왼쪽 ', '左', '左', '左'], right: ['오른쪽 ', '右', '右', '右'],
};
for (const [key, labels] of Object.entries(controlLabels)) {
    ['ko', 'ja', 'zh', 'zh-TW'].forEach((lang, index) => { messages[lang][key] = labels[index]; });
}
function jointLabel(id) {
    const match = /^(?:(left|right)_)?([a-z]+)(\d*)$/.exec(id);
    if (!match) return id.replaceAll('_', ' ');
    const [, side, part, digit] = match;
    const prefix = side ? text(side, side + ' ') : '';
    return prefix + text(part, part) + (digit ? ' ' + digit : '');
}
const libraryText={
    ko:{library:'로컬 포즈 라이브러리',randomPerson:'선택 인물 랜덤',randomAll:'각 인물 랜덤',refreshLibrary:'라이브러리 새로고침',imagePose:'이미지 → 3D 포즈',imagePoseHelp:'한 명이 나온 이미지나 크롭을 사용하세요. 원본 화면 안의 몸만 출력하며, 화면 밖 신체는 제외합니다. 깊이와 가려진 관절은 추정값입니다. 최초 사용 시 SAM 3D Body(2.83GB)를 받습니다.'},
    ja:{library:'ローカルポーズ集',randomPerson:'選択人物をランダム',randomAll:'各人物をランダム',refreshLibrary:'一覧を更新',imagePose:'画像 → 3Dポーズ',imagePoseHelp:'1人の画像または切り抜きを使用。元画像の画面内だけを出力し、画面外の身体は除外します。奥行きと隠れた関節は推定値です。初回にSAM 3D Body（2.83GB）を取得します。'},
    zh:{library:'本地姿势库',randomPerson:'随机选中人物',randomAll:'每个人物随机',refreshLibrary:'刷新姿势库',imagePose:'图像 → 3D姿势',imagePoseHelp:'使用单人图像或裁剪图。仅输出原图画面内的身体，排除画面外部分。深度与遮挡关节仍为估计。首次使用下载SAM 3D Body（2.83GB）。'},
    'zh-TW':{library:'本機姿勢庫',randomPerson:'隨機選取人物',randomAll:'每個人物隨機',refreshLibrary:'重新整理姿勢庫',imagePose:'影像 → 3D姿勢',imagePoseHelp:'使用單人影像或裁切圖。僅輸出原圖畫面內的身體，排除畫面外部分。深度與遮擋關節仍為估計。首次使用下載SAM 3D Body（2.83GB）。'},
};
for(const [lang,entries] of Object.entries(libraryText))Object.assign(messages[lang],entries);
Object.assign(messages.ko,{bodyType:'체형',bodyAdult:'성인',bodyTeen:'청소년',bodyChild:'어린이',bodyCropCleared:'체형을 바꿔 원본 이미지 자르기 범위를 해제했습니다.'});
Object.assign(messages.ja,{bodyType:'体型',bodyAdult:'成人',bodyTeen:'十代',bodyChild:'子ども',bodyCropCleared:'体型を変更し、元画像の切り抜き範囲を解除しました。'});
Object.assign(messages.zh,{bodyType:'体型',bodyAdult:'成人',bodyTeen:'青少年',bodyChild:'儿童',bodyCropCleared:'体型已更改，原图裁剪范围已移除。'});
Object.assign(messages['zh-TW'],{bodyType:'體型',bodyAdult:'成人',bodyTeen:'青少年',bodyChild:'兒童',bodyCropCleared:'體型已變更，已移除原圖裁切範圍。'});
Object.assign(messages.ko,{imageRunning:'이미지 → 3D: ComfyUI 대기열에서 처리합니다.',imageDone:'3D 추정 완료. 노드에도 자동 적용했습니다. 관절을 바로 조절하세요.',imageStale:'추정 중 장면이 바뀌었습니다. 이미지를 다시 넣어 주세요.',imageDrop:'이미지 선택 또는 여기에 드롭',imageDropHelp:'한 명이 나온 이미지 → 자동 추정 → 바로 3D. 그룹 장면에서는 선택한 인물만 바꿉니다.'});
Object.assign(messages.ja,{imageRunning:'画像 → 3D：ComfyUIのキューで処理します。',imageDone:'3D推定完了。ノードにも適用しました。関節を調整できます。',imageStale:'推定中にシーンが変更されました。もう一度画像を入れてください。',imageDrop:'画像を選択、またはここにドロップ',imageDropHelp:'1人の画像 → 自動推定 → 3D。グループでは選択人物だけを変更します。'});
Object.assign(messages.zh,{imageRunning:'图像 → 3D：正在ComfyUI队列中处理。',imageDone:'3D估计完成，已自动应用到节点。可直接调整关节。',imageStale:'估计期间场景已更改，请重新导入。',imageDrop:'选择图像或拖放到此处',imageDropHelp:'单人图像 → 自动估计 → 3D。多人场景仅替换所选人物。'});
Object.assign(messages['zh-TW'],{imageRunning:'影像 → 3D：正在ComfyUI佇列中處理。',imageDone:'3D估計完成，已自動套用到節點。可直接調整關節。',imageStale:'估計期間場景已變更，請重新匯入。',imageDrop:'選擇影像或拖曳到此處',imageDropHelp:'單人影像 → 自動估計 → 3D。多人場景僅替換所選人物。'});
let library=[],lastPose=new Map(),scenePresets=[],filteredScenes=[],imageRequest=null;
let sceneBodyPicker;

function randomIndex(length,previous=-1){
    if(length<2)return 0;
    const count=previous>=0?length-1:length,limit=2**32-(2**32%count),array=new Uint32Array(1);
    do{crypto.getRandomValues(array);}while(array[0]>=limit);
    const value=array[0]%count;return previous>=0&&value>=previous?value+1:value;
}
function usePose(p,index){
    const entry=library[index];p.joints=structuredClone(entry.joints);
    delete p.source_frame;delete state.action_tags;
    // Ground a new bent/seated pose without moving its horizontal placement.
    p.position[1]-=Math.min(...rigMannequin(p).vertices.map(v=>v[1]));lastPose.set(p.id,index);
}
function libraryControls(){
    const disabled=state.version!==2||!library.length;
    for(const id of ['library-apply','random-person','random-all'])$(id).disabled=disabled;
}
function filterScenePresets(){
    const count=Number($('scene-people').value),rating=$('scene-rating').value;
    sceneBodyPicker?.show(count);
    filteredScenes=scenePresets.filter(p=>p.scene.people.length===count&&(rating==='all'||p.rating===rating));
    $('scene-presets').hidden=!scenePresets.length;
    $('scene-preset').replaceChildren(...filteredScenes.map((p,i)=>new Option(`[${p.rating}] ${p.name}`,String(i))));
    for(const id of ['scene-preset-apply','scene-wildcard'])$(id).disabled=!filteredScenes.length;
}
function useScenePreset(index){
    const entry=filteredScenes[index];if(!entry)return;
    mutate(()=>{
        state=structuredClone(entry.scene);selected=state.people[0].id;
        lastPose.clear();setCamera();
    });
    $('scene-preset').value=String(index);
    status(`[${entry.rating}] ${entry.name}`);
}
async function loadLibrary(){
    try{
        const response=await fetch(new URL('../../../rs_mc/pose3d/library',location.href).pathname);
        const data=await response.json();if(!response.ok)throw Error(data.error??text('libraryError','Cannot read local pose library.'));
        library=data.poses;lastPose.clear();$('library-pose').replaceChildren(...library.map((p,i)=>new Option(p.name,String(i))));
        scenePresets=data.scenes??[];
        $('library-status').textContent=(library.length?text('poseCount','Local poses: {count}').replace('{count}', library.length):text('emptyLibrary','No local poses. Add library.json under ComfyUI/models/rs_pose3d.'))+(data.warnings?.length?'\n'+data.warnings.join('\n'):'');
    }catch(error){library=[];scenePresets=[];$('library-status').textContent=error.message;}
    filterScenePresets();libraryControls();
}
const scene=new T.Scene();scene.background=new T.Color(0x111923);
const camera=new T.PerspectiveCamera(38,1,.05,100);
const renderer=new T.WebGLRenderer({antialias:true});renderer.setPixelRatio(Math.min(devicePixelRatio,1.5));
$('viewport').append(renderer.domElement);
const orbit=new OrbitControls(camera,renderer.domElement);orbit.enableDamping=false;orbit.minDistance=.5;orbit.maxDistance=25;
orbit.minPolarAngle=.015;orbit.maxPolarAngle=Math.PI-.015;
const light=new T.HemisphereLight(0xffffff,0x465574,2.4);scene.add(light);
const grid=new T.GridHelper(10,20,0x607285,0x283747);grid.position.y=-.035;scene.add(grid);
const bodies=new T.Group(),handles=new T.Group();scene.add(bodies,handles);
const proxy=new T.Object3D();scene.add(proxy);
const gizmo=new TransformControls(camera,renderer.domElement);scene.add(gizmo.getHelper());gizmo.setSpace('local');gizmo.setSize(.8);
const sphereGeometry=new T.SphereGeometry(.025,10,6),handleMaterials=new Map();
const raycaster=new T.Raycaster(),pointer=new T.Vector2();let down=null;

function disposeMeshes(group){
    while(group.children.length){const child=group.children[0];group.remove(child);if(child.geometry!==sphereGeometry)child.geometry?.dispose();if(child.material&&!handleMaterials.has(child.material))child.material.dispose();}
}
function render(){renderer.render(scene,camera);}
function resize(){
    const host=$('viewport'),ratio=state.width/state.height;
    let w=Math.max(1,host.clientWidth-20),h=Math.max(1,host.clientHeight-20);
    if(w/h>ratio)w=h*ratio;else h=w/ratio;
    renderer.setSize(Math.round(w),Math.round(h));camera.aspect=ratio;camera.updateProjectionMatrix();render();
}
new ResizeObserver(resize).observe($('viewport'));
function setCamera(){camera.position.fromArray(state.camera.position);camera.fov=state.camera.fov;camera.updateProjectionMatrix();orbit.target.fromArray(state.camera.target);orbit.update();}
function readCamera(){
    const clean=v=>Number(v.toFixed(12));
    state.camera.position=camera.position.toArray().map(clean);state.camera.target=orbit.target.toArray().map(clean);state.camera.fov=camera.fov;
}
function saveHistory(){
    const raw=JSON.stringify(state);if(history.at(-1)!==raw){history.push(raw);if(history.length>40)history.shift();future=[];}
    $('undo').disabled=history.length<2;$('redo').disabled=!future.length;
    schedulePreview();
}
function undo(redo=false){
    if(redo){if(future.length)history.push(future.pop());}
    else if(history.length>1)future.push(history.pop());
    if(history.length){state=JSON.parse(history.at(-1));selected=state.people.some(p=>p.id===selected)?selected:state.people[0].id;setCamera();refresh();}
    $('undo').disabled=history.length<2;$('redo').disabled=!future.length;
    schedulePreview();
}
function placeGizmo(){
    if(dragging)return;
    const p=person(),{points,frames}=skeleton(p),r=frames[joint];
    proxy.position.fromArray(points[joint]);
    const matrix=new T.Matrix4().set(r[0][0],r[0][1],r[0][2],0,r[1][0],r[1][1],r[1][2],0,r[2][0],r[2][1],r[2][2],0,0,0,0,1);
    proxy.quaternion.setFromRotationMatrix(matrix);proxy.updateMatrixWorld(true);gizmo.attach(proxy);gizmo.setMode(mode);
    gizmo.setSpace(mode==='translate'?'world':'local');
}
function build(){
    rebuilding=true;disposeMeshes(bodies);disposeMeshes(handles);
    for(const p of state.people){
        const {vertices,faces,points}=mannequin(p),geo=new T.BufferGeometry();
        geo.setAttribute('position',new T.Float32BufferAttribute(vertices.flat(),3));geo.setIndex(faces.flat());geo.computeVertexNormals();
        const mesh=new T.Mesh(geo,new T.MeshLambertMaterial({color:colors[(p.id-1)%5],side:T.DoubleSide}));mesh.userData={id:p.id,joint:'pelvis'};bodies.add(mesh);
        for(const [name,point] of Object.entries(points)){
            const color=p.id===selected&&name===joint?0xffffff:p.id===selected?0xffdf91:0x445568;
            let mat=handleMaterials.get(color);if(!mat){mat=new T.MeshBasicMaterial({color,depthTest:false});handleMaterials.set(color,mat);handleMaterials.set(mat,mat);}
            const h=new T.Mesh(sphereGeometry,mat);h.position.fromArray(point);h.renderOrder=2;h.userData={id:p.id,joint:name};handles.add(h);
        }
    }
    rebuilding=false;placeGizmo();render();
}
function controls(){
    libraryControls();$('image-pose').disabled=state.version!==2||!!imageRequest;
    const p=person();
    if(!jointNames().includes(joint))joint=jointNames()[0];
    $('joint').replaceChildren(...jointNames().map(n=>new Option(jointLabel(n),n)));
    $('outline').checked=state.outline??false;$('outline').disabled=state.version!==2;
    $('person').replaceChildren(...state.people.map(p=>new Option(String(p.id),String(p.id))));$('person').value=String(selected);
    $('number').value=selected;$('joint').value=joint;
    $('action-tags').value=state.action_tags?.join(', ')??'';
    $('body-type').disabled=state.version!==2;
    $('body-type').value=p.body_type??'adult';
    for(const k of ['scale','bulk']){$(k).value=p[k];$(k+'-value').textContent=p[k].toFixed(2);}
    const angles=p.joints[joint]??[0,0,0];for(let i=0;i<3;i++){$('angle'+i).value=angles[i];$('angle-value'+i).textContent=Math.round(angles[i]);}
    $('width').value=state.width;$('height').value=state.height;$('fov').value=state.camera.fov;$('fov-value').textContent=Math.round(state.camera.fov);
    $('mask-mode').value=state.mask_mode;$('remove').disabled=state.people.length===1;
    $('add').disabled=$('copy').disabled=state.people.length===10;
    $('rotate').classList.toggle('active',mode==='rotate');$('move').classList.toggle('active',mode==='translate');
}
function refresh(){controls();build();resize();}
function mutate(fn){fn();refresh();saveHistory();}

orbit.addEventListener('change',()=>{if(!rebuilding){readCamera();render();}});
orbit.addEventListener('end',()=>{readCamera();saveHistory();});
gizmo.addEventListener('change',render);
gizmo.addEventListener('dragging-changed',event=>{dragging=event.value;orbit.enabled=!dragging;if(!dragging){saveHistory();placeGizmo();render();}});
gizmo.addEventListener('objectChange',()=>{
    if(rebuilding)return;
    const p=person();
    if(mode==='translate')p.position=sub(proxy.position.toArray(),sub(skeleton(p).points[joint],p.position)).map(v=>Math.max(-10,Math.min(10,v)));
    else{
        const sk=skeleton(p);
        const parentJoint=state.version===2?null:JOINTS[joint][0];
        const parentR=state.version===2?sk.baseFrames[joint]:(parentJoint?sk.frames[parentJoint]:rotation(p.rotation));
        const worldR=new T.Matrix4().makeRotationFromQuaternion(proxy.quaternion).elements;
        const world=[[worldR[0],worldR[4],worldR[8]],[worldR[1],worldR[5],worldR[9]],[worldR[2],worldR[6],worldR[10]]];
        const local=mm(parentR[0].map((_,i)=>parentR.map(row=>row[i])),world);
        const m=new T.Matrix4().set(...[...local[0],0,...local[1],0,...local[2],0,0,0,0,1]);
        const e=new T.Euler().setFromRotationMatrix(m,state.version===2?'ZYX':'XYZ');p.joints[joint]=[e.x,e.y,e.z].map(v=>v*180/Math.PI);
    }
    build();controls();
});
renderer.domElement.addEventListener('pointerdown',e=>{down=[e.clientX,e.clientY];});
renderer.domElement.addEventListener('pointerup',e=>{
    if(!down||Math.hypot(e.clientX-down[0],e.clientY-down[1])>4||gizmo.axis||dragging)return;
    const rect=renderer.domElement.getBoundingClientRect();pointer.set((e.clientX-rect.left)/rect.width*2-1,-(e.clientY-rect.top)/rect.height*2+1);
    raycaster.setFromCamera(pointer,camera);
    const hit=raycaster.intersectObjects(handles.children)[0]??raycaster.intersectObjects(bodies.children)[0];
    if(hit){selected=hit.object.userData.id;joint=hit.object.userData.joint;refresh();}
});
$('joint').replaceChildren(...Object.keys(JOINTS).map(n=>new Option(jointLabel(n),n)));
for(let i=0;i<3;i++){
    const label=document.createElement('label');label.innerHTML=`<span>${'XYZ'[i]}</span><input id="angle${i}" type="range" min="-180" max="180" step="1"><output id="angle-value${i}"></output>`;$('angles').append(label);
    $('angle'+i).oninput=()=>{const p=person();p.joints[joint]??=[0,0,0];p.joints[joint][i]=Number($('angle'+i).value);build();controls();};
    $('angle'+i).onchange=saveHistory;
}
$('person').onchange=()=>{selected=Number($('person').value);refresh();};
$('joint').onchange=()=>{joint=$('joint').value;mode='rotate';refresh();};
$('number').onchange=()=>{
    const n=Number($('number').value);if(!Number.isInteger(n)||n<1||n>10||state.people.some(p=>p.id===n&&p!==person())){status(text('availableSlot','Choose an unused character number 1–10.'));controls();return;}
    mutate(()=>{person().id=n;selected=n;state.people.sort((a,b)=>a.id-b.id);});
};
function addPerson(copy){
    if(state.people.length>=10)return;
    const id=Array.from({length:10},(_,i)=>i+1).find(n=>!state.people.some(p=>p.id===n));
    mutate(()=>{const p=structuredClone(copy?person():(state.version===2?defaultPerson():defaultScene().people[0]));p.id=id;p.position[0]=Math.min(9,p.position[0]+.5);state.people.push(p);state.people.sort((a,b)=>a.id-b.id);selected=id;delete state.action_tags;});
}
$('add').onclick=()=>addPerson(false);$('copy').onclick=()=>addPerson(true);
$('remove').onclick=()=>{if(state.people.length>1)mutate(()=>{state.people=state.people.filter(p=>p.id!==selected);selected=state.people[0].id;delete state.action_tags;});};
for(const [id,value] of [['rotate','rotate'],['move','translate']])$(id).onclick=()=>{mode=value;refresh();};
$('body-type').onchange=()=>{
    const p=person(),type=$('body-type').value,cropped=!!p.source_frame;
    mutate(()=>{
        const bottom=cropped?null:Math.min(...rigMannequin(p).vertices.map(v=>v[1]));
        if(type==='adult')delete p.body_type;else p.body_type=type;
        delete p.source_frame;
        if(bottom!==null)p.position[1]+=bottom-Math.min(...rigMannequin(p).vertices.map(v=>v[1]));
    });
    if(cropped)status(text('bodyCropCleared','Changed body type and removed the source image crop.'));
};
for(const key of ['scale','bulk']){$(key).oninput=()=>{person()[key]=Number($(key).value);refresh();};$(key).onchange=saveHistory;}
$('pose').onclick=()=>mutate(()=>{
    const presets={standing:{},wave:{left_shoulder:[0,0,-145],left_elbow:[-25,0,0]},
        seated:{right_hip:[-90,0,0],left_hip:[-90,0,0],right_knee:[90,0,0],left_knee:[90,0,0]},
        reach:{right_shoulder:[-80,0,-15],left_shoulder:[-80,0,15],right_elbow:[-15,0,0],left_elbow:[-15,0,0]}};
    person().joints=state.version===2?preset($('preset').value):structuredClone(presets[$('preset').value]);
    delete person().source_frame;delete state.action_tags;
});
$('reset-person').onclick=()=>mutate(()=>{delete person().source_frame;delete state.action_tags;person().joints=state.version===2?preset('standing'):{};person().rotation=[0,0,0];person().scale=1;person().bulk=1;});
for(const [id,offset] of [['front',[0,.25,4.1]],['side',[4.1,.25,0]],['back',[0,.25,-4.1]]])$(id).onclick=()=>mutate(()=>{
    state.camera.position=state.camera.target.map((v,i)=>v+offset[i]);setCamera();
});
$('fov').oninput=()=>{state.camera.fov=Number($('fov').value);camera.fov=state.camera.fov;camera.updateProjectionMatrix();controls();render();};$('fov').onchange=saveHistory;
for(const key of ['width','height'])$(key).onchange=()=>{
    const v=Number($(key).value);if(!Number.isInteger(v)||v<64||v>16384||v*Number($(key==="width"?"height":"width").value)>8192*4320){status('≤ 8192×4320 px · '+text('canvasRange','Use 64–16384 pixels per side.'));controls();return;}mutate(()=>{state[key]=v;});
};
$('outline').onchange=()=>mutate(()=>{state.outline=$('outline').checked;});
$('mask-mode').onchange=()=>mutate(()=>{state.mask_mode=$('mask-mode').value;});
$('undo').onclick=()=>undo();$('redo').onclick=()=>undo(true);
$('library-refresh').onclick=loadLibrary;
$('scene-people').onchange=$('scene-rating').onchange=filterScenePresets;
$('scene-preset-apply').onclick=()=>useScenePreset(Number($('scene-preset').value));
$('scene-wildcard').onclick=()=>{
    const count=$('scene-people').value;
    const wildcard=formatSceneWildcard(count,$('scene-rating').value,sceneBodyPicker.read(count));
    tell('rs-pose3d-wildcard',{wildcard});
    status(text('wildcardEnabled','Random scenes enabled'));
};
$('action-tags').onchange=()=>{
    const tags=$('action-tags').value.split(',').map(tag=>tag.trim()).filter(Boolean);
    if(tags.length)state.action_tags=tags;else delete state.action_tags;
    saveHistory();
};
$('library-apply').onclick=()=>{if(state.version===2&&library.length)mutate(()=>usePose(person(),Number($('library-pose').value)));};
$('random-person').onclick=()=>{if(state.version===2&&library.length)mutate(()=>{const i=randomIndex(library.length,lastPose.get(selected));usePose(person(),i);$('library-pose').value=String(i);});};
$('random-all').onclick=()=>{if(state.version===2&&library.length)mutate(()=>{for(const p of state.people)usePose(p,randomIndex(library.length,lastPose.get(p.id)));});};
$('image-pose').onclick=()=>$('pose-image-file').click();
function requestImage(file){
    if(!file||imageRequest)return;
    if(!['image/png','image/jpeg','image/webp'].includes(file.type)||file.size>20*1024*1024){status(text('imageType','Choose a PNG/JPEG/WebP under 20 MB.'));return;}
    if(state.version!==2){status(text('newScene','Image → 3D needs a new MHR scene.'));return;}
    imageRequest={id:crypto.randomUUID(),person:selected,before:JSON.stringify(state)};controls();
    status(text('imageRunning','Image → 3D: queued in ComfyUI. First use may download 2.83 GB.'));
    tell('rs-pose3d-image-request',{requestId:imageRequest.id,file});
}
$('pose-image-file').onchange=()=>{
    const file=$('pose-image-file').files[0];$('pose-image-file').value='';requestImage(file);
};
for(const target of [$('image-drop'),$('viewport')]){
    target.ondragover=event=>{event.preventDefault();event.stopPropagation();event.dataTransfer.dropEffect='copy';};
    target.ondrop=event=>{event.preventDefault();event.stopPropagation();requestImage(event.dataTransfer.files[0]);};
}
$('save').onclick=()=>{
    readCamera();const url=URL.createObjectURL(new Blob([JSON.stringify(state,null,2)],{type:'application/json'}));
    const a=document.createElement('a');a.href=url;a.download='RS-3D-Pose-Scene.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
$('load').onclick=()=>$('file').click();
async function validate(raw){
    const response=await fetch(new URL('../../../rs_mc/pose3d/preview',location.href).pathname,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(raw)});
    const data=await response.json();if(!response.ok)throw Error(data.error??text('invalidScene','Invalid 3D scene.'));return data;
}
function schedulePreview(){
    clearTimeout(previewTimer);const request=++previewRequest;
    previewTimer=setTimeout(async()=>{
        try{
            const data=await validate(state);if(request!==previewRequest)return;
            const canvas=$('mask-preview'),ctx=canvas.getContext('2d');canvas.height=Math.round(canvas.width*state.height/state.width);
            ctx.fillStyle='#171c25';ctx.fillRect(0,0,canvas.width,canvas.height);
            for(const m of data.masks){
                ctx.fillStyle='#'+colors[(m.number-1)%5].toString(16).padStart(6,'0')+'99';
                for(let y=0;y<m.height;y++)for(let x=0;x<m.width;x++)if(m.data[y*m.width+x])ctx.fillRect(x*canvas.width/m.width,y*canvas.height/m.height,Math.ceil(canvas.width/m.width),Math.ceil(canvas.height/m.height));
                ctx.fillStyle='white';ctx.font='bold 14px sans-serif';ctx.fillText(String(m.number),m.center[0]*canvas.width,m.center[1]*canvas.height);
            }
        }catch(e){if(request===previewRequest)status(e.message);}
    },300);
}
$('file').onchange=async()=>{
    const file=$('file').files[0];if(!file)return;
    try{if(file.size>100000)throw Error(text('sceneSize','Scene must be under 100 KB.'));const raw=JSON.parse(await file.text());const data=await validate(raw);state=data.scene;selected=state.people[0].id;setCamera();refresh();saveHistory();status(text('ready','Edit the scene, then Apply.'));}catch(e){status(e.message);}finally{$('file').value='';}
};
$('apply').onclick=async()=>{
    $('apply').disabled=true;
    try{readCamera();const data=await validate(state);tell('rs-pose3d-apply',{scene:data.scene,preview:data});status(text('applied','Scene applied to node.'));}
    catch(e){status(e.message);}finally{$('apply').disabled=false;}
};
function applyLocale(){
    document.documentElement.lang=locale;
    for(const el of document.querySelectorAll('[data-i18n]'))el.textContent=text(el.dataset.i18n,el.dataset.i18nEn??=el.textContent);
    for(const el of document.querySelectorAll('[data-i18n-aria]'))el.setAttribute('aria-label',text(el.dataset.i18nAria,el.dataset.i18nAriaEn??=el.getAttribute('aria-label')));
    for(const el of document.querySelectorAll('[data-i18n-title]'))el.title=text(el.dataset.i18nTitle,el.dataset.i18nTitleEn??=el.title);
    for(const [value,key] of [['full','full'],['visible','visible']]){
        const opt=$('mask-mode').querySelector(`[value="${value}"]`);
        opt.textContent=text(key,opt.dataset.i18nEn??=opt.textContent);
    }
}
window.addEventListener('message',async event=>{
    if(event.source!==parent||event.origin!==location.origin||event.data?.token!==token)return;
    if(event.data.type==='rs-pose3d-init'&&!initialized){
        initialized=true;history=[];future=[];state=structuredClone(event.data.scene);selected=state.people[0].id;
        if(state.people.length<=3)$('scene-people').value=String(state.people.length);
        const wildcard=parseSceneWildcard(event.data.wildcard);
        if(wildcard){$('scene-people').value=wildcard.count;$('scene-rating').value=wildcard.rating;}
        const incoming=typeof event.data.locale==='string'?event.data.locale.trim():event.data.locale;
        locale=resolveLocale(incoming||requested);
        applyLocale();
        sceneBodyPicker=addSceneBodyPicker($('scene-body-types'),locale);
        sceneBodyPicker.write(wildcard?.bodies??[]);
        setCamera();refresh();saveHistory();status(wildcard?text('wildcardEnabled','Random scenes enabled'):text('ready','Edit the scene, then Apply.'));
        loadLibrary();
    }else if(event.data.type==='rs-pose3d-error')status(event.data.error);
    else if(event.data.requestId===imageRequest?.id&&event.data.type==='rs-pose3d-image-progress')status(event.data.message);
    else if(event.data.requestId===imageRequest?.id&&event.data.type==='rs-pose3d-image-result'){
        const pending=imageRequest;imageRequest=null;
        if(JSON.stringify(state)!==pending.before){controls();status(text('imageStale','Scene changed while estimating. Import again.'));return;}
        try{
            const next=applyImagePose(state,pending.person,event.data);
            delete next.action_tags;
            const data=await validate(next);
            if(JSON.stringify(state)!==pending.before){controls();status(text('imageStale','Scene changed while estimating. Import again.'));return;}
            mutate(()=>{state=next;setCamera();});
            tell('rs-pose3d-apply',{scene:state,preview:data});
            status(text('imageDone','3D ready and applied to node. Adjust joints to refine.'));
        }catch(error){controls();status(error.message);}
    }else if(event.data.requestId===imageRequest?.id&&event.data.type==='rs-pose3d-image-error'){imageRequest=null;controls();status(event.data.error);}
});
window.addEventListener('pagehide',()=>{gizmo.dispose();orbit.dispose();disposeMeshes(bodies);disposeMeshes(handles);sphereGeometry.dispose();renderer.dispose();});
setCamera();refresh();saveHistory();tell('rs-pose3d-ready');
if (parent === window) {
    applyLocale();
    sceneBodyPicker=addSceneBodyPicker($('scene-body-types'),locale);
    loadLibrary();
}
}
startEditor().catch(error=>{
    document.getElementById('status').textContent=startupFailures[initialLocale]+' '+error.message;
});
