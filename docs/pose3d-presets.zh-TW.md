# 3D 場景預設與圖片資料夾匯入

[English](pose3d-presets.md) · [한국어](pose3d-presets.ko.md) · [日本語](pose3d-presets.ja.md) · [简体中文](pose3d-presets.zh-CN.md) · **繁體中文**

RS MultiCharacter Sampler 1.1.29 內建 G、S 各 400 個，共 **800 個可編輯場景**，適用於 1～3 人。每個場景包含人物姿勢、位置及相機。Q、E 分級可用於自行新增至個人資料庫的場景。

## 選用固定場景

1. 在 **RS Workspace** 左側啟用 **3D 姿勢**，進入 **3D 姿勢**分頁，點選**開啟 3D 編輯器**。
2. 在**場景預設**中選擇**人數**、**分級**及場景，點選**載入預設**。依需要調整人物或相機，再點選**套用到節點**來固定場景。
3. 將啟用的角色提示詞對應到場景裡的人物編號。在**生成 / 細修**中設定輸出長寬比。使用節點工作流程時，讓編輯器畫布和取樣器的長寬比一致。

使用節點工作流程時，將 **RS 3D姿勢遮罩（實驗版）**的 `building_pipe` 接在 **RS 角色管線彙總** 之前。只想先試人物配置時，選擇 `pose_control=masks_only`，無須下載姿勢介面卡。要在支援的模型上啟用姿勢介面卡，請選擇 `auto`。 [節點連接與姿勢介面卡](pose3d.md#experimental-pose-adapter-path)

## 每次生成隨機抽選場景

1. 在 **3D 姿勢**分頁或節點開啟**使用隨機場景**。第一次用兩個角色試跑時，將**人數**設為 **2 人**、**場景分級**設為 **G**。
2. 可以分別指定人物的體型。選擇**沿用預設**會保留場景原有的體型。選擇**所有分級**也會抽選人數相符的個人 Q、E 場景。
3. 在 Workspace 的**進階設定**或節點中，將**場景種子**保留為 `-1`，每次執行佇列時重新抽選。設為 `42` 等非負整數後，篩選條件、場景庫與畫布尺寸相同時會選到同一個場景。

一般與漸進式 RS 取樣器會將抽中場景內已有的動作標籤加入全域提示詞。在編輯器中將固定場景**套用到節點**即可關閉隨機選擇。

## 匯入自己的圖片資料夾

1. 使用原生支援 RT-DETR 和 SAM 3D Body 的 ComfyUI。將 `rt_detr_v4-x-hgnet_fp16.safetensors` 放進 `ComfyUI/models/diffusion_models/`。如果缺少 SAM 3D Body 權重，第一次匯入會下載約 **2.83 GB**。若提示缺少 `huggingface-hub`，請在 ComfyUI 的 Python 環境中安裝參考功能的相依套件。 [RT-DETR 權重](https://huggingface.co/Comfy-Org/RT-DETR/blob/main/diffusion_models/rt_detr_v4-x-hgnet_fp16.safetensors) · [參考功能相依套件](../requirements-reference.txt) · [SAM 授權條款](../SAM-3D-BODY-LICENSE)
2. 將 PNG、JPEG 或 WebP 靜態圖片直接放入 `ComfyUI/input/my-poses/`。在 **ComfyUI** 資料夾開啟終端機，使用 ComfyUI 的 Python 執行以下指令。Windows Portable 請用 `..\python_embeded\python.exe` 取代 `python`。如果自訂節點資料夾名稱不同，請一併調整路徑。

   ```sh
   python custom_nodes/ComfyUI_RS_MultiCharacter_Sampler/tools/pose3d/import-image-folder.py my-poses --rating Q --people 2
   ```

3. 終端機顯示新增數量後，開啟 **3D 編輯器**，在**本機姿勢庫**點選**重新整理姿勢庫**。在**場景預設**中選 **2** 和 **Q（自行新增）**，載入一項 **Imported pose …**。套用前請確認構圖與被遮擋的關節。匯入的場景也會加入相同人數與分級下的隨機候選。

`--rating` 為整批圖片指定 `G`、`S`、`Q` 或 `E` 中的一個分級。`--people 2` 只保留偵測到兩人的圖片，省略後可匯入 1～3 人的圖片。人物從左至右編號，終端機會列出跳過的檔案。

圖片在本機處理。`ComfyUI/models/rs_pose3d/scene-presets.json` 儲存重建的人物及共用相機，其中沒有原圖或檔名。隨機使用匯入的場景時，可選擇**沿用預設**並使用原始圖片的長寬比來保留構圖。若要為工作流程內的場景加上動作標籤，請在**加入全域提示詞的動作標籤**中輸入內容，再點選**套用到節點**。
