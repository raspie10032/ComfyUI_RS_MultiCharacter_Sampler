// SPDX-License-Identifier: GPL-3.0-only
import {app} from '../../scripts/app.js';
import {api} from '../../scripts/api.js';
import {uiLocale, chineseText} from "./i18n.js";
import {notifyLayoutPreview} from './mask_preview.js';
import {workspaceText} from './app_messages.js';
import {addSceneBodyPicker, formatSceneWildcard, parseSceneWildcard} from './pose3d/scene_wildcard.mjs';
const states=new WeakMap();
const widget=node=>node.widgets?.find(w=>w.name==='scene_json');
const wildcardWidget=node=>node.widgets?.find(w=>w.name==='scene_wildcard');
const wildcardLinked=node=>node.inputs?.some(i=>i.name==='scene_wildcard'&&i.link!=null);
export function poseSceneIsRandom(node){
    return Boolean(wildcardWidget(node)?.value?.trim()||wildcardLinked(node));
}
const linked=node=>node.inputs?.some(i=>i.name==='scene_json'&&i.link!=null);
const key=node=>JSON.stringify([widget(node)?.value,wildcardWidget(node)?.value,
    ...['scene_json','scene_wildcard'].map(name=>node.inputs?.find(i=>i.name===name)?.link)]);
const locale=()=>uiLocale(app.extensionManager?.setting?.get?.('Comfy.Locale'));
const label=(en,ko,ja)=>{
    const lang=locale();
    if(lang==='ko')return ko;
    if(lang==='ja')return ja;
    return chineseText(en,lang);
};
const poseNotices={
    title:['RS 3D Pose Masks','RS 3D 포즈 마스크','RS 3Dポーズマスク','RS 3D 姿势蒙版','RS 3D 姿勢遮罩'],
    imageType:['Choose a PNG/JPEG/WebP under 20 MB.','20MB 이하의 PNG, JPEG 또는 WebP 이미지를 선택하세요.','20 MB 以下の PNG、JPEG、WebP 画像を選んでください。','请选择不超过 20 MB 的 PNG、JPEG 或 WebP 图像。','請選擇不超過 20 MB 的 PNG、JPEG 或 WebP 影像。'],
    upload:['Image upload failed','이미지 업로드에 실패했습니다','画像をアップロードできませんでした','图像上传失败','影像上傳失敗'],
    queue:['Image → 3D prompt was not accepted.','이미지 → 3D 요청을 접수하지 못했습니다.','画像 → 3D のリクエストを受け付けられませんでした。','未能提交图像转 3D 的请求。','無法提交影像轉 3D 的請求。'],
    result:['Cannot read pose result','포즈 결과를 읽을 수 없습니다','ポーズの結果を読み込めません','无法读取姿势结果','無法讀取姿勢結果'],
    interrupted:['Image → 3D was interrupted.','이미지 → 3D 변환이 중단됐습니다.','画像 → 3D の処理が中断されました。','图像转 3D 已中断。','影像轉 3D 已中斷。'],
    noPose:['Image → 3D finished without an editable pose.','변환을 마쳤지만 편집할 포즈가 없습니다.','処理は完了しましたが、編集できるポーズがありません。','转换已完成，但没有可编辑的姿势。','轉換已完成，但沒有可編輯的姿勢。'],
    failed:['Image → 3D failed.','이미지 → 3D 변환에 실패했습니다.','画像 → 3D の変換に失敗しました。','图像转 3D 失败。','影像轉 3D 失敗。'],
    sceneSize:['Scene must be under 100 KB.','100KB 이하의 장면 파일을 선택하세요.','100 KB 以下のシーンファイルを選んでください。','请选择不超过 100 KB 的场景文件。','請選擇不超過 100 KB 的場景檔案。'],
    preview:['3D mask preview failed.','3D 마스크 미리보기를 불러올 수 없습니다.','3D マスクをプレビューできません。','无法预览 3D 蒙版。','無法預覽 3D 遮罩。'],
    sceneJson:['Invalid scene JSON.','장면 JSON 형식을 확인하세요.','シーンの JSON 形式を確認してください。','请检查场景的 JSON 格式。','請檢查場景的 JSON 格式。'],
    wildcardPreview:['Queue a generation to preview the selected scene.','생성을 실행하면 뽑힌 장면이 표시됩니다.','生成すると選ばれたシーンが表示されます。','开始生成后将显示抽中的场景。','開始生成後將顯示抽中的場景。'],
};
const notice=key=>poseNotices[key][{en:0,ko:1,ja:2,zh:3,'zh-TW':4}[locale()]];
const errorText=error=>error?.message??error?.response?.error?.message??notice('failed');
async function estimateImagePose(file,requestId,signal,onProgress=()=>{}){
    const types={'image/png':'png','image/jpeg':'jpg','image/webp':'webp'};
    if(!(file instanceof Blob)||!types[file.type]||file.size>20*1024*1024)throw Error(notice('imageType'));
    onProgress(label('Uploading image…','이미지를 읽는 중…','画像を読み込み中…'));
    const form=new FormData();form.append('image',file,`rs-pose-${requestId}.${types[file.type]}`);form.append('type','input');form.append('subfolder','RS_PoseImports');
    const uploaded=await api.fetchApi('/upload/image',{method:'POST',body:form,signal});
    if(!uploaded.ok)throw Error(`${notice('upload')} (HTTP ${uploaded.status}).`);
    const image=await uploaded.json(),load='rs_pose_load_'+requestId,estimate='rs_pose_estimate_'+requestId;
    signal.throwIfAborted();
    const progress=event=>{if(String(event.detail?.node)===estimate)onProgress(event.detail.text);};
    api.addEventListener('rs_mc_tagger_progress',progress);
    try{
    onProgress(label('Waiting in ComfyUI queue. First use downloads SAM 3D Body (2.83 GB).','ComfyUI 대기열에서 순서를 기다립니다. 최초 사용 시 SAM 3D Body(2.83GB)를 받습니다.','ComfyUIのキューで待機中。初回はSAM 3D Body（2.83GB）を取得します。'));
    const queued=await api.queuePrompt(-1,{output:{
        [load]:{class_type:'LoadImage',inputs:{image:[image.subfolder,image.name].filter(Boolean).join('/')}},
        [estimate]:{class_type:'RSImageToPose3D',inputs:{image:[load,0],character_number:1,base_scene:''}},
    },workflow:{}});
    if(!queued.prompt_id)throw Error(queued.error?.message??notice('queue'));
    while(!signal.aborted){
        const response=await api.fetchApi('/history/'+encodeURIComponent(queued.prompt_id),{signal});
        if(!response.ok)throw Error(`${notice('result')} (HTTP ${response.status}).`);
        const entry=(await response.json())[queued.prompt_id];
        if(entry){
            const output=entry.outputs?.[estimate]?.rs_pose_image?.[0];if(output?.pose&&output?.scene)return output;
            const messages=entry.status?.messages??[];
            const failure=messages.find(([name])=>name==='execution_error'||name==='execution_interrupted');
            if(failure)throw Error(failure[1].exception_message??notice('interrupted'));
            if(entry.status?.completed)throw Error(notice('noPose'));
        }
        await new Promise(resolve=>{
            const done=()=>{clearTimeout(timer);signal.removeEventListener('abort',done);resolve();};
            const timer=setTimeout(done,1000);signal.addEventListener('abort',done,{once:true});
        });
    }
    throw new DOMException('Editor closed.','AbortError');
    }finally{api.removeEventListener('rs_mc_tagger_progress',progress);}
}
function setWildcard(node,value){
    const w=wildcardWidget(node);if(!w)return;
    w.value=value;w.callback?.(value);
}
function addScenePicker(node){
    const wildcard=wildcardWidget(node);
    if(!wildcard)return;
    const seed=node.widgets.find(w=>w.name==='scene_seed');
    const t=(key,values)=>workspaceText(key,values,locale());
    const container=document.createElement('div');
    container.className='rs-pose3d-picker';
    const form=document.createElement('fieldset');
    const toggleLabel=document.createElement('label'), toggle=document.createElement('input');
    toggle.type='checkbox';
    toggleLabel.append(toggle,` ${t('poseRandom')}`);
    const filters=document.createElement('div');
    filters.className='rs-pose3d-filters';
    function select(label, options){
        const row=document.createElement('label'), caption=document.createElement('span'), input=document.createElement('select');
        caption.textContent=t(label);
        for(const [value, text] of options){
            const option=document.createElement('option');option.value=value;option.textContent=text;input.append(option);
        }
        row.append(caption,input);filters.append(row);return input;
    }
    const people=select('posePeople',[['1',t('poseOnePerson')],...['2','3'].map(count=>[count,t('posePeopleCount',{count})])]);
    const rating=select('poseRating',[
        ['G','G'],['S','S'],...['Q','E'].map(value=>[value,t('poseLocalRating',{rating:value})]),
        ['all',t('poseAllRatings')],
    ]);
    people.value='2';rating.value='G';
    const bodyRow=document.createElement('div');
    bodyRow.className='rs-pose3d-filters';
    const bodyPicker=addSceneBodyPicker(bodyRow,locale());
    const hint=document.createElement('p');hint.setAttribute('role','status');
    form.append(toggleLabel,filters,bodyRow);container.append(form,hint);
    const picker=node.addDOMWidget('pose3d_scene_picker','RS_POSE3D_SCENE_PICKER',container,{serialize:false,hideOnZoom:false});
    picker.serialize=false;picker.computeSize=()=>[240,filters.hidden?62:166];
    const sync=()=>{
        const value=wildcard.value?.trim()??'', isLinked=wildcardLinked(node);
        const scene=parseSceneWildcard(value), wasHidden=filters.hidden;
        if(scene){people.value=scene.count;rating.value=scene.rating;bodyPicker.write(scene.bodies);}
        form.disabled=Boolean(isLinked);
        toggle.checked=Boolean(value||isLinked);
        bodyRow.hidden=filters.hidden=!value||Boolean(isLinked);
        bodyPicker.show(people.value);
        hint.hidden=!toggle.checked;
        hint.textContent=t(isLinked?'poseLinkedScene':value&&!scene?'poseInvalidScene':seed?.value>=0?'poseFixedHint':'poseRandomHint');
        if(wasHidden&&!filters.hidden&&node.size&&node.computeSize){
            const [width,height]=node.computeSize();
            node.setSize?.([Math.max(node.size[0],width),Math.max(node.size[1],height)]);
        }
        node.setDirtyCanvas?.(true,true);
    };
    const update=()=>{
        if(wildcardLinked(node))return;
        const value=toggle.checked?formatSceneWildcard(people.value,rating.value,bodyPicker.read(people.value)):'';
        node.graph?.beforeChange?.();
        try{setWildcard(node,value);node.graph?.change?.();}
        finally{node.graph?.afterChange?.();}
    };
    toggle.onchange=people.onchange=rating.onchange=bodyRow.onchange=update;
    for(const input of [wildcard,seed]){
        if(!input)continue;
        const before=input.callback;
        input.callback=function(){const result=before?.apply(this,arguments);sync();return result;};
    }
    states.get(node).syncPicker=sync;
    sync();
}
function saveScene(node,scene){
    const raw=JSON.stringify(scene);if(raw.length>100000)throw Error(notice('sceneSize'));
    setWildcard(node,'');
    widget(node).value=raw;widget(node).callback?.(raw);node.graph?.change?.();states.get(node).key=null;schedule(node);
}
async function importImage(node,file){
    const s=states.get(node);if(!s||s.importing)return;
    if(linked(node)){s.status.textContent=label('Import at the connected scene source.','연결된 장면의 원본 노드에 이미지를 넣어 주세요.','接続元のノードに画像を入れてください。');return;}
    const before=key(node),controller=new AbortController();s.importController=controller;s.importing=true;s.upload.disabled=true;
    try{
        const result=await estimateImagePose(file,crypto.randomUUID(),controller.signal,message=>{s.status.textContent=message;});
        if(states.get(node)!==s||controller.signal.aborted)return;
        if(key(node)!==before)throw Error(label('Scene changed while estimating. Import again.','추정 중 장면이 바뀌었습니다. 이미지를 다시 넣어 주세요.','推定中にシーンが変更されました。もう一度画像を入れてください。'));
        saveScene(node,result.scene);s.importing=false;openEditor(node);
    }catch(error){if(!controller.signal.aborted)s.status.textContent=errorText(error);}
    finally{if(states.get(node)===s){s.importing=false;s.upload.disabled=false;}}
}
function accept(node,data){
    const s=states.get(node);if(!s)return;
    s.masks=data.masks.map(m=>({...m,data:Uint8Array.from(m.data)}));s.key=key(node);s.error=null;
    const c=s.canvas,ctx=c.getContext('2d');c.height=Math.round(c.width*data.canvas_height/data.canvas_width);
    ctx.fillStyle='#171c25';ctx.fillRect(0,0,c.width,c.height);
    for(const m of s.masks){
        ctx.fillStyle=['#ff8d9188','#81bcff88','#94dd9d88','#ffd27f88','#c3a0ff88'][(m.number-1)%5];
        for(let y=0;y<m.height;y++)for(let x=0;x<m.width;x++)if(m.data[y*m.width+x])ctx.fillRect(x*c.width/m.width,y*c.height/m.height,Math.ceil(c.width/m.width),Math.ceil(c.height/m.height));
        ctx.fillStyle='white';ctx.font='bold 16px sans-serif';ctx.fillText(String(m.number),m.center[0]*c.width,m.center[1]*c.height);
    }
    s.status.textContent=label('Character slots: ','캐릭터 번호: ','人物番号: ')+s.masks.map(m=>m.number).join(', ');
    if(data.preset)s.status.textContent=`[${data.preset.rating}] ${data.preset.name}\n${s.status.textContent}`;
    notifyLayoutPreview(node.graph);
}
function schedule(node){
    const s=states.get(node);if(!s)return;const snapshot=key(node);if(s.key===snapshot)return;
    s.key=snapshot;s.masks=null;s.error=null;clearTimeout(s.timer);s.controller?.abort();
    s.canvas.getContext('2d').clearRect(0,0,s.canvas.width,s.canvas.height);
    if(poseSceneIsRandom(node)){s.status.textContent=notice('wildcardPreview');return;}
    if(linked(node)){s.status.textContent=label('Run once to preview the connected scene.','연결한 장면은 한 번 실행하면 표시됩니다.','接続シーンは一度実行すると表示されます。');return;}
    s.timer=setTimeout(async()=>{
        const controller=new AbortController();s.controller=controller;
        try{
            const response=await api.fetchApi('/rs_mc/pose3d/preview',{method:'POST',headers:{'Content-Type':'application/json'},body:widget(node).value,signal:controller.signal});
            const data=await response.json();if(!response.ok)throw Error(data.error??notice('preview'));
            if(states.get(node)!==s||key(node)!==snapshot)return;accept(node,data);
        }catch(error){if(controller.signal.aborted||states.get(node)!==s||key(node)!==snapshot)return;s.error=error.message;s.status.textContent=error.message;}
    },180);
}
export function pose3dSupports(node){
    const s=states.get(node);if(!s||s.key!==key(node)){schedule(node);return {masks:[],unknown:true};}
    return {masks:s.masks??[],unknown:!s.masks,error:s.error};
}
function openEditor(node){
    const s=states.get(node);if(!s)return;
    if(s.importing)return;
    if(linked(node)){s.status.textContent=label('Edit the connected scene at its source.','연결된 장면은 원본 노드에서 수정해 주세요.','接続元でシーンを編集してください。');return;}
    let scene;try{scene=JSON.parse(widget(node).value);}catch{s.status.textContent=notice('sceneJson');return;}
    if(s.close){s.frame.focus();return;}
    const overlay=document.createElement('div');overlay.className='rs-pose3d-modal';overlay.setAttribute('role','dialog');overlay.setAttribute('aria-label',notice('title'));overlay.setAttribute('aria-modal','true');overlay.style.cssText='position:fixed;inset:0;z-index:10000;background:#000b;display:flex;align-items:center;justify-content:center;';
    const panel=document.createElement('div');panel.style.cssText='position:relative;width:96vw;height:92vh;border:1px solid #52657a;background:#161b23;';
    const frame=document.createElement('iframe'),token=crypto.randomUUID();s.frame=frame;
    const editorUrl=new URL('./pose3d/index.html',import.meta.url);
    editorUrl.searchParams.set('lang',locale());editorUrl.hash=token;
    frame.src=editorUrl.href;frame.title=notice('title');frame.style.cssText='width:100%;height:100%;border:0';
    const close=document.createElement('button');close.textContent='×';close.title=label('Close editor','편집기 닫기','エディターを閉じる');close.style.cssText='position:absolute;right:5px;top:5px;z-index:1;font-size:23px;color:white;background:#273648;border:1px solid #60748e;cursor:pointer;';
    const imageController=new AbortController();let imageBusy=false;
    const receive=async event=>{
        if(event.source!==frame.contentWindow||event.origin!==location.origin||event.data?.token!==token)return;
        if(event.data.type==='rs-pose3d-ready')frame.contentWindow.postMessage({type:'rs-pose3d-init',scene,wildcard:wildcardWidget(node)?.value,locale:locale(),token},location.origin);
        if(event.data.type==='rs-pose3d-apply'){
            saveScene(node,event.data.scene);
        }
        if(event.data.type==='rs-pose3d-wildcard'){
            const value=event.data.wildcard;
            if(!parseSceneWildcard(value))return;
            if(wildcardLinked(node)){
                frame.contentWindow.postMessage({type:'rs-pose3d-error',error:workspaceText('poseLinkedScene',{},locale()),token},location.origin);
                return;
            }
            setWildcard(node,value);node.graph?.change?.();
        }
        if(event.data.type==='rs-pose3d-image-request'&&!imageBusy){
            const requestId=event.data.requestId;
            if(typeof requestId!=='string'||!/^[-a-z0-9]{36}$/i.test(requestId))return;
            imageBusy=true;
            try{
                const result=await estimateImagePose(event.data.file,requestId,imageController.signal,message=>{
                    if(!imageController.signal.aborted)frame.contentWindow.postMessage({type:'rs-pose3d-image-progress',message,requestId,token},location.origin);
                });
                if(!imageController.signal.aborted)frame.contentWindow.postMessage({type:'rs-pose3d-image-result',...result,requestId,token},location.origin);
            }catch(error){if(!imageController.signal.aborted)frame.contentWindow.postMessage({type:'rs-pose3d-image-error',error:errorText(error),requestId,token},location.origin);}
            finally{imageBusy=false;}
        }
    };
    window.addEventListener('message',receive);
    s.close=()=>{imageController.abort();window.removeEventListener('message',receive);overlay.remove();s.close=null;s.frame=null;};
    close.onclick=s.close;overlay.append(panel);panel.append(frame,close);document.body.append(overlay);
}
app.registerExtension({name:'RS.MultiCharacter.Pose3D',
    async beforeRegisterNodeDef(nodeType,nodeData){
        if(nodeData.name!=='RSMultiCharacterPose3D')return;
        const created=nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated=function(){
            const result=created?.apply(this,arguments),node=this;
            const canvas=document.createElement('canvas');canvas.width=240;canvas.height=320;canvas.style.cssText='max-width:100%;max-height:320px;display:block;margin:auto;background:#171c25';
            const status=document.createElement('div');status.style.cssText='padding:6px;white-space:pre-wrap;color:#c9d6e3;font-size:12px';states.set(this,{canvas,status});
            const scene=widget(this);scene.hidden=true;scene.type='rs-mc-hidden';scene.computeSize=()=>[0,-4];
            const old=scene.callback;scene.callback=function(){const r=old?.apply(this,arguments);schedule(node);return r;};
            const wildcard=wildcardWidget(this);
            if(wildcard){
                wildcard.hidden=true;wildcard.type='rs-mc-hidden';wildcard.computeSize=()=>[0,-4];
                const before=wildcard.callback;wildcard.callback=function(){const r=before?.apply(this,arguments);schedule(node);return r;};
                addScenePicker(this);
            }
            this.addWidget('button',label('Open 3D editor','3D 편집기 열기','3Dエディターを開く'),null,()=>openEditor(this),{serialize:false}).serialize=false;
            const drop=document.createElement('div');drop.style.cssText='padding:8px;border:1px dashed #70879e;border-radius:5px;text-align:center;color:#dce7f2;background:#202833';
            const upload=document.createElement('button');upload.textContent=label('Image → 3D','이미지 → 3D','画像 → 3D');upload.style.cssText='width:100%;padding:8px;cursor:pointer';states.get(this).upload=upload;
            const input=document.createElement('input');input.type='file';input.accept='image/png,image/jpeg,image/webp';input.hidden=true;
            const help=document.createElement('p');help.textContent=label('Drop one person’s image here. Replaces this scene and opens 3D automatically.','한 명이 나온 이미지를 놓으세요. 현재 장면을 교체하고 3D를 바로 엽니다.','1人の画像をドロップ。現在のシーンを置き換えて3Dを開きます。');help.style.cssText='font-size:11px;margin:6px 0';
            upload.onclick=()=>{if(!states.get(node)?.importing)input.click();};input.onchange=()=>{const file=input.files[0];input.value='';if(file)importImage(node,file);};
            drop.ondragover=event=>{event.preventDefault();event.stopPropagation();event.dataTransfer.dropEffect='copy';};
            drop.ondrop=event=>{event.preventDefault();event.stopPropagation();if(event.dataTransfer.files[0])importImage(node,event.dataTransfer.files[0]);};drop.append(upload,input,help);
            const importer=this.addDOMWidget('pose3d_import','RS_POSE3D_IMPORT',drop,{serialize:false,hideOnZoom:false});importer.serialize=false;importer.computeSize=()=>[240,100];
            const preview=this.addDOMWidget('pose3d_preview','RS_POSE3D_PREVIEW',canvas,{serialize:false,hideOnZoom:false});preview.serialize=false;preview.computeSize=()=>[240,330];
            const notice=this.addDOMWidget('pose3d_status','RS_POSE3D_STATUS',status,{serialize:false,hideOnZoom:false});notice.serialize=false;notice.computeSize=()=>[240,65];schedule(this);return result;
        };
        const configure=nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure=function(data){
            const result=configure?.apply(this,arguments);
            // Old scenes were mask-only; never silently add a trained adapter
            // to a workflow that may already have native MODEL patches.
            const values=data?.widgets_values_named;
            if (!(values && 'pose_control' in values) && (!Array.isArray(data?.widgets_values) || data.widgets_values.length < 5)) {
                const mode=this.widgets?.find(w=>w.name==='pose_control');if(mode)mode.value='masks_only';
            }
            states.get(this)?.syncPicker?.();
            return result;
        };
        const configured=nodeType.prototype.onGraphConfigured;
        nodeType.prototype.onGraphConfigured=function(){const r=configured?.apply(this,arguments);states.get(this)?.syncPicker?.();schedule(this);return r;};
        const connections=nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange=function(){const r=connections?.apply(this,arguments);states.get(this)?.syncPicker?.();schedule(this);return r;};
        const executed=nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted=function(message){
            const r=executed?.apply(this,arguments), data=message?.pose3d?.[0];
            if(data && (data.wildcard==null || wildcardLinked(this) || data.wildcard===(wildcardWidget(this)?.value?.trim()??''))) accept(this,data);
            return r;
        };
        const removed=nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved=function(){const s=states.get(this);clearTimeout(s?.timer);s?.controller?.abort();s?.importController?.abort();s?.close?.();states.delete(this);return removed?.apply(this,arguments);};
    }
});
