# RS MultiCharacter Sampler

在 ComfyUI 中為每個角色設定獨立的提示詞、LoRA 和區域，再用一個取樣器生成。可透過點、矩形、遮罩或 3D 場景引導角色的位置。

[English](README.md) · [한국어](README.ko.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · **繁體中文** · [詳細文件](docs/README.md) · [更新記錄](CHANGELOG.md) · [釋出版本](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases) · [Thanks to everyone using my code](#thanks-to-everyone-using-my-code)

**[1.5.5](docs/releases/release-1.5.5.md)** 修正 GGUF 和 FP8 區域 LoRA 的套用問題 · FLUX.3 可同時使用文字快取與參考圖 · 改善 CUDA 串流與顯示記憶體管理

**[1.5.4](docs/releases/release-1.5.4.md)** 載入 YOLO 偵測模型（`.pt`、`.pth`）前進行靜態檢查 · 核對目錄中模型的 SHA-256

**[1.5.3](docs/releases/release-1.5.3.md)** SnapRef MOSS v4.1 · 獨立調整角色與畫風強度 · [SnapRef 圖文指南](docs/snapref-mix.md)

[工作流程目錄](examples/README.md) · [原始碼結構](src/README.md) · [實驗資料](docs/README.md#validation-reports)

<details>
<summary>早期版本重點 (1.1.31–1.3.0)</summary>

**[1.3.0](docs/releases/release-1.3.0.md)** 使用 SLERP 或線性插值混合第二個種子的初始雜訊。預設強度為 0。

**[1.2.9 Hangeul](docs/releases/release-1.2.9.md)** 在具備 NVIDIA SM120 與 Triton 的環境中也能加速 MOSS Image BF16 生成。在現有工作流程中啟用 Model Boost 即可。

**[1.2.8 Hangeul](docs/releases/release-1.2.8.md)** 可加速最多 10 個欄位的 Anima 詞元 LoRA，支援混合秩與 SnapRef。未啟用參考圖的舊工作流程無須提供 SnapRef 圖片。

**[1.2.7 Hangeul](docs/releases/release-1.2.7.md)** 在 Anima Cosmos 的 CFG 共用檢查失敗後，若同時計算兩組條件的結果與原始輸出逐位一致，仍可繼續使用 Boost。支援的 LoRA 設定也可重複使用文字 K/V，包括 INT8 Fast 的 Stochastic 模式。

**[1.2.6 Hangeul](docs/releases/release-1.2.6.md)** 啟用 Comfy Kitchen INT8 注意力後，Anima Cosmos 的兩組 CFG 輸入完全相同時也能共用運算。這項功能適用於 BF16 模型和支援的 INT8 模型。Turbo 在 CFG 為 1 時原本就只計算一組。

從 **[1.2.5 Hangeul](docs/releases/release-1.2.5.md)** 開始，取樣結束後，查看 ComfyUI 主控台中的 `[RS Anima Boost]` 這一行，即可瞭解哪些加速功能實際生效，以及 Cosmos 略過 CFG 運算共用的原因。

**[1.2.4 Hangeul](docs/releases/release-1.2.4.md)** 同時使用動態顯示記憶體與標準 LoRA 時，若兩組 CFG 輸入完全相同，Anima Cosmos 即使沒有文字快取也能共用運算。在 RTX 4070 Ti SUPER 上將正負提示詞都留空，為 1278 × 1600 的漫畫上色時，20 步取樣時間從 v1.2.3 的 33.82 秒縮短至 18.80 秒。

**[1.2.3 Hangeul](docs/releases/release-1.2.3.md)** 針對 NVIDIA Ada GPU 最佳化了 Anima 的 BF16 運算。在 RTX 4070 Ti SUPER 上啟用動態顯示記憶體和上色 LoRA，使用空白或簡短的提示詞時，Anima Turbo 的處理速度比 v1.2.2 提升了 4.4% 至 5.5%。

**[1.2.2 Hangeul](docs/releases/release-1.2.2.md)** 支援在 KSampler 和兩種 RS 取樣器中使用 [Anima Cosmos 參考](docs/anima-cosmos.md) 為漫畫上色。模型加速可在兩個 CFG 輸入相同時減少重複計算。此版本也改善了 SnapRef、Role K/V 和 Reference Frame 的處理。

**[1.2.1 Hangeul](docs/releases/release-1.2.1.md)** 移除了遮住右下角工具列的 RS Workspace 固定按鈕。現在可在畫布空白處按右鍵開啟工作區。

**[1.2.0 Hangeul](docs/releases/release-1.2.0.md)** 新增 [RS 通用壓縮串流載入](docs/compression.md)。將支援的模型無損壓縮為 `.comp.safetensors`，再使用 RS 節點載入。[Krea 2 INT8 範例](examples/compression/krea2-int8-2048.json)

**[1.1.33 Hangeul](docs/releases/release-1.1.33.md)** 支援在 Anima 中搭配相容的內建 Kitchen INT8、SOL 選擇節點使用模型加速。提供 13 組可比較加速開關效果的工作流程，其中包含兩種可選的五區域設定。

**[1.1.32 Hangeul](docs/releases/release-1.1.32.md)** 為 MOSS FITQ 加入 KSampler 加速，並實驗性地最佳化 MiniMax H3 的調變運算。發行頁提供 4 款 FITQ 模型的實測結果與 7 個工作流程。使用 FITQ 模型需另行安裝 [ComfyUI-FITQ](https://github.com/IHaBiS02/ComfyUI-FITQ)。

**[1.1.31 Hangeul](docs/releases/release-1.1.31.md)** 為 KSampler 新增 **RS Universal Model Boost**，並為 RS 取樣器加入區域快取。Anima 支援 [SnapRef v3](docs/image-reference.md#snapref-v3) 雙人模式及自動下載配接器。

</details>

## 下載工作流

- **雙角色入門範例。** 輸入共用場景和兩個角色的提示詞，再調整位置。 [Anima 工作流 JSON](examples/modular/two-characters-anima.json) · [設定步驟](#從示例工作流開始)
- **五角色全功能工作流。** 將 RS TIPO Native、角色專用 LoRA 和 3D 姿態接入一個 RS 漸進解析度取樣器。Anima 2B 範例使用 LLLite 引導五人圍成一圈、低頭看向地面相機的姿態。 [內含英文圖解指南、工作流 JSON 和 PNG 的 ZIP](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases/download/v1.1.16/RS-All-in-One-Anima-5-EN.zip) · [韓文標籤工作流 JSON](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases/download/v1.1.16/RS-All-in-One-Anima-5.json)

五角色工作流需要支援 Anima LLLite 的 ComfyUI、RS MultiCharacter Sampler 1.1.16、RS TIPO Native 0.2.15，以及處理萬用字元的 Impact Pack。解壓縮後開啟 `guide.html` 查看模型設定和各項功能的畫面。 [RS TIPO Native](https://github.com/raspie10032/ComfyUI_RS_TIPO_Native/releases/tag/v0.2.15) · [ComfyUI-Impact-Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack)

## 開啟應用介面 — RS Workspace（實驗）

**從1.1.0起隨本擴充套件提供，無需另裝應用。**

1. 在ComfyUI-Manager將 **RS MultiCharacter Sampler** 安裝或更新至 **1.2.1以上**。Git使用者在擴充目錄執行 `git pull --ff-only`。
2. **重新啟動ComfyUI伺服器**，開啟平常使用的ComfyUI頁面，按 **Ctrl+Shift+R**（macOS：**Cmd+Shift+R**）強制重新整理。
3. 在畫布空白處按右鍵，選擇 **RS 模型工作區（實驗版）**。支援擴充指令的前端也可從 **編輯** 選單開啟。
4. 在左側選擇已安裝模型，應用會自動切換載入器、初始參數與功能路徑。輸入角色提示詞、調整區域後，點選 **生成**。
5. 點選 **節點圖**回到實際工作流程。原有工作流程會保留在另一個分頁。

RS Workspace 會依照 ComfyUI 的語言設定顯示。選單、遮罩編輯工具與操作提示支援繁體中文、簡體中文、英語、日語及韓語。[英文指南](docs/app-workspace.md) · [韓文完整指南](docs/app-workspace.ko.md)。基礎模型需另行準備。若選單項目未出現，請檢查版本、伺服器重新啟動、瀏覽器強制重新整理與擴充啟用狀態，並避免重複安裝。

## 主要功能

![未使用 LoRA 的 Anima 雙角色示例](https://raw.githubusercontent.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/ff28f9dd1fd746fc9f1dcac9ace6b7b75d4252cc/examples/two-characters-result.png)

**取樣。** 使用 ComfyUI 的取樣器與排程器。在漸進解析度節點將 `start_scale` 設為低於 1.0，即可從較小尺寸開始，在取樣時用 Lanczos 放大。較低的起始比例可能縮短耗時，也可能改變細節或構圖。 [漸進解析度用法](docs/progressive-resolution.md)

**相機視角：** [RS 統一相機控制](docs/camera-control.md) 可套用合併 LoRA、42 視角相機與 LoRA，或單獨產生視角標籤。可在節點內調整方向、高度、距離、隨機視角，還可選擇區域縮放、旋轉和平面透視變換。生成的三維姿態取決於模型。

**相機功能參考：** [Anima 相機標籤輔助](https://arca.live/b/aiart/179423561) / `ComfyUI-KR-Camera-Control`（原始署名：`ComfyUI_bsk_UI` / 灰暗x）。[參考範圍與來源說明](THIRD_PARTY_NOTICES.md#camera-control-references)。

感謝 **Larve_X** 分享 Krea 2 角色 LoRA 的詞元路由方法，也感謝 **Thomas_Shelby** 發布 SnapRef Moss PRE1。[Krea 2 原文](https://arca.live/b/aiart/190906450) · [SnapRef Moss 原文](https://arca.live/b/aiart/190909611)

**3D 佈局與姿態引導（實驗）。** 3D 編輯器將各人物的輪廓投影為編號區域。使用 `pose_control=auto` 時，取樣器還可在 Anima 2B（LLLite）、Krea 2 Turbo（人體關鍵點）和 MOSS-Image SFT（人物顏色與深度）上套用對應的姿態介面卡。選擇 `masks_only` 或使用 Anima 2.9B、SDXL 等無對應介面卡的模型時，只使用人物區域。 [3D 姿態設定與限制](docs/pose3d.md#experimental-pose-adapter-path)

**影像 → 3D（實驗）:** 將單人影像拖入3D姿態節點，自動估計並開啟編輯器。保留半身影像的比例和裁切範圍。群組編輯時只取代選取人物。首次下載SAM 3D Body（2.83GB，另依SAM License）。[用法](docs/pose3d.md#import-another-image-while-editing)。

- 公共場景提示詞與獨立角色提示詞，最多 **10 個角色/文字區域**。
- 為各角色指定 LoRA，透過點、矩形、外部遮罩或按編號繪製的遮罩設定位置。
- 將彩色 OpenPose PNG、JSON 或 `POSE_KEYPOINT` 資料轉換為可編輯的人物遮罩。
- 檢測角色，使用對應的原始提示詞和 LoRA 進行區域性細節修復。
- 儲存 PNG/WebP 生成設定，並透過影像載入器恢復。

座標與遮罩只引導提示詞影響區域，不保證準確人數、身份、姿勢或文字拼寫。[角色影像參考](docs/image-reference.md) 為**實驗性支援，不推薦使用**；有合適的角色 LoRA 時優先使用 LoRA。

**Anima 影像參考（實驗功能）。** 在編號影像參考節點中可選擇 SnapRef v2a、Reference Frame v2 或 Role Ref KV v2/v3，均支援 2B 和 2.9B。在 2B 上，SnapRef 和 Reference Frame v2 可與 3D 姿勢 LLLite 同時使用。[用法與支援範圍](docs/image-reference.md#anima-reference-methods)

**[Anima Cosmos 參考](docs/anima-cosmos.md)** 支援整頁漫畫上色。使用 RS 一般或漸進式取樣器時，將 VAE Encode 輸出連接到 `cosmos_reference`。使用 KSampler 時，請連接 **RS Anima Cosmos Reference**。兩個範例均可使用模型加速，無需外部 Cosmos 節點。

## 安裝與更新

在 ComfyUI-Manager 中搜尋 **RS MultiCharacter Sampler**，或檢視 [Comfy Registry 頁面](https://registry.comfy.org/publishers/raspie10032/nodes/comfyui-rs-multicharacter-sampler)。包 ID：`comfyui-rs-multicharacter-sampler`。

手動安裝時，在 **`ComfyUI/custom_nodes` 資料夾內**執行：

```sh
git clone https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler.git
```

透過 Manager 更新，或在已有 Git 安裝資料夾內執行 `git pull --ff-only`。安裝或更新後，**重啟 ComfyUI 並重新整理瀏覽器**。同一擴充套件只保留一個安裝副本。

需要 Python **3.11+**、Torch、NumPy 和 Pillow。ComfyUI 核心必須原生支援所選模型系列；擴散模型、匹配的文字編碼器和 VAE 需自行準備。如果 Load CLIP 缺少 `krea2` 或 `moss_image` 選項，請更新核心及執行環境。參閱[相容性與測試版本](docs/compatibility.md)。

在 ComfyUI 設定中將語言切換為 **中文**或**繁體中文**，即可顯示相應的節點名稱、輸入/輸出標籤、說明面板和懸停提示。滑鼠停留約 **2 秒**後顯示簡短說明。內部節點 ID、模型檔名及 `regional`、`moss_native` 等設定值保持原樣，已有工作流仍可使用。詳細專題文件目前主要為英文。

可選功能需另行配置：

| 功能 | 配置 |
| --- | --- |
| 本地細節修復 | 透過 Manager 安裝 **ComfyUI-Impact-Pack** 和 **ComfyUI-Impact-Subpack**，再用 ComfyUI 的 Python 安裝 `requirements-detailer.txt`。SAM 可選。執行時自動下載所選且缺失的檢測/標籤目錄模型。 |
| 影像參考 · 實驗性 | Anima 使用參考幀，Krea 2 使用 Identity Edit v2，FLUX 使用原生參考（FLUX.1 需要 Kontext）。MOSS-Image Base 也支援 SnapRef Moss PRE1。用 ComfyUI 的 Python 安裝 `requirements-reference.txt`。啟用參考可能下載額外模型；關閉或強度為 0 時不載入。[後端與限制](docs/image-reference.md) |

## 從示例工作流開始

載入[模組化 Anima 雙角色工作流](examples/modular/two-characters-anima.json)，或使用下方對應模型的示例。普通 JSON 用於介面匯入，檔名以 `-api.json` 結尾的檔案用於 API。也可將原始[工作流 PNG](https://raw.githubusercontent.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/ff28f9dd1fd746fc9f1dcac9ace6b7b75d4252cc/examples/two-characters-workflow.png) 拖入畫布。

1. 在載入器中選擇已安裝的 **MODEL、CLIP、VAE**。Anima 示例的 Load CLIP 型別保持為 `stable_diffusion`。
2. 將 STRING 文字節點連線到 **RS 角色提示詞**，每行填寫對應角色的外觀和動作。公共場景、風格、總人數寫在取樣器的公共提示詞中，排除項寫在公共負向提示詞中。
3. 使用 **RS 角色位置**設定佈局。X/Y 為 0–1，左上角是 `(0, 0)`。提示詞、LoRA、位置節點的編號必須對應。
4. 將構建節點連線到 **RS 角色管線彙總**，再將 `character_pipe` 連線到 **RS 多角色取樣器**。LoRA 和位置可省略，彙總前各構建節點的連線順序不限。
5. 選擇**模型系列預設 → 套用預設**，確認解析度和模型相關設定後執行。預設只複製取樣/區域引數，模型、LoRA、提示詞、佈局、尺寸與種子需另行選擇。

自動儲存將結果寫入 `output/RS_MultiCharacter/`，支援 PNG、無損 WebP 和有損 WebP，並保留生成資訊。若需要在影像中嵌入可編輯工作流，請使用 ComfyUI 標準的 **Save Image** 節點。

[角色構建指南](docs/modular-characters.md) · [預設數值](docs/model-presets.md) · [Anima 取樣器/排程器比較](docs/sampler-combinations.md)

## 模型與示例

**RS NAI 互通：** 更新兩個擴充套件後，角色與上下文管線、偵測組合載入器及標籤器可相互連接。共用提示詞與座標，並在往返時保留本機遮罩、LoRA 和各後端的生成設定。[行為與限制](docs/shared-nai-context.md)。

下列配置是起點，並非通用的品質保證。FLUX 各變體有不同工作流與取樣要求。

| 模型系列 | 工作流 | 起始設定與範圍 |
| --- | --- | --- |
| **Anima** | [雙角色](examples/modular/two-characters-anima.json) | 主要示例；使用匹配的編碼器和 Qwen Image VAE。預設 Euler ancestral / SGM uniform。 |
| **SDXL / Illustrious** | [雙角色](examples/basic/two-characters-sdxl.json) · [角色 LoRA](examples/character-lora/illustrious.json) | Load Checkpoint 提供 MODEL/CLIP/VAE。基礎示例：30 步、CFG 5.5、Euler ancestral / normal。[已測試衍生模型與限制](docs/validation/sdxl-validation.md) |
| **FLUX.1 / 2 / 3** | [各模型工作流](examples/flux) | 包括 Dev、Schnell、Klein 等變體。[變體矩陣與驗證](docs/validation/flux-validation.md) |
| **Krea 2 Turbo** | [雙角色](examples/basic/two-characters-krea2.json) · [角色 LoRA](examples/character-lora/krea2.json) | 8 步、CFG 1、Euler / simple；Qwen3-VL 4B（`krea2`）+ Qwen Image VAE。CFG 1 時公共負向不生效。 |
| **MOSS-Image SFT** | [基礎](examples/basic/two-characters-moss.json) · [8 步 LoRA](examples/moss-8step/two-cfg3.json) | 基礎：50 步、CFG 3、Euler / simple；Qwen3.5 9B（`moss_image`）+ Flux2 VAE。[8 步配置](docs/moss-8step.md) 需另接加速 LoRA。 |
| **SD1.5 · 實驗性，不穩定** | [雙角色](examples/basic/two-characters-sd15.json) | 已驗證執行，人數和外觀分離不穩定。[試驗與限制](docs/validation/sd15-validation.md) |

Krea 2 和 MOSS 的區域支援為實驗性。MOSS 使用 ComfyUI 普通 CFG，不包含官方管線中負向分支跳過第 22 層的邏輯。[模型檔案與驗證](docs/validation/krea-moss-validation.md)

## 角色 LoRA 與介面卡

在 **RS 角色 LoRA** 中選擇各角色的檔案及模型/CLIP 強度。取樣器前連線標準 ComfyUI LoRA 載入器可應用全域性 LoRA。基礎模型、介面卡架構與維度必須匹配。

- **精確套用**為預設：每組 LoRA 設定獨立預測，受支援路徑使用低秩矩陣最佳化。
- **一般套用**：受支援的 Anima/SDXL 線性 LoRA 共用層計算，並使用固定區域權重。
- **詞元套用**：共用層計算，依 RS 區域內角色提示詞的注意力調整各圖像詞元的 LoRA 權重。支援 Krea 2、Anima、MOSS、SDXL 與相容的 FLUX 線性層。無法使用詞元套用時，若所選圖片參考方式允許精確模式，就切換至精確模式並在生成資訊中記錄原因。
- 靜態介面卡支援 **LoRA、LoCon/Tucker、DoRA、LoHa/DoHa、LoKr/DoKr、GLoRA、OFT/BOFT、IA³ 及匹配的 diff/set 補丁**。打包 INT8/FP8 路徑包括 MOSS 的部分 Q/K/V LoRA。複雜介面卡可能增加耗時與臨時記憶體。

**GGUF：**連接另行安裝的 **ComfyUI-GGUF** 載入器的 MODEL 輸出。套用角色 LoRA 時保留壓縮權重。FLUX 選擇一般模式時會切換至精確模式。[安裝與已驗證範圍](docs/gguf-compatibility.md)

**原生量化：**在支援的模型系列中保留 FP8／INT8 壓縮權重，使用所連接載入器的運算套用角色 LoRA。可用核心與畫質取決於量化模型、ComfyUI 和 GPU。[格式、驗證範圍與限制](docs/quantization-compatibility.md)

**T-LoRA、GLoKr、其他自訂張量及改變形狀的補丁不在此介面卡路徑的支援範圍內。** 模型/CLIP 限制和數值檢查見[介面卡格式指南](docs/adapter-formats.md)。另見 [LoRA 配置](docs/regional-lora.md)、[模式比較](docs/validation/shared-lora-experiment.md)和[角色 LoRA 測試矩陣](docs/validation/character-lora-matrix-20261021.md)。

## 模型加速

受到 Blackwell FlashAttention 2 核心修補文章啟發，我們測試了 RS 能否在輸出逐位一致的情況下縮短生成時間。感謝原文作者。 [原文](https://arca.live/b/hypernetworks/190995511)

在 RS MultiCharacter Sampler 或 Progressive Sampler 中啟用**模型加速**（`anima_boost`），也可在 RS Workspace 的生成設定中開啟。預設關閉。使用標準 `KSampler` 時，透過 `MODEL` 連接埠依序連接 `Load Diffusion Model → RS 通用模型加速 → KSampler`。

**PyTorch 區域快取**無須特定 GPU 指令。在非 CUDA 裝置或 ROCm 上開啟模型加速時，RS 取樣器會自動選擇這條路徑。它可重用 Anima 的文字遮罩以及 FLUX、MOSS、Krea 2 的區域索引等資料。一般 KSampler 不使用此快取。模型和 PyTorch 仍須支援使用的裝置。已在 CPU 小張量和兩張 NVIDIA 顯示卡上測試，尚未實測 AMD 和 Apple GPU。偵錯時可設定 `RS_BOOST_TORCH_ONLY=1` 略過 RS 專用核心。

**NVIDIA 通用核心**需要 64 位元 Linux 或 Windows、CUDA 版 PyTorch 和原生支援 BF16 的 NVIDIA GPU（SM 8.0 以上）。RS 優先使用針對目前 GPU 最佳化的預先編譯核心。若沒有相符的核心，支援 PTX 8.7 的驅動程式可即時編譯內建的 PTX。無須另裝 Triton 或 CUDA Toolkit。

核心無法使用或未通過逐位元一致性檢查時，只有該項運算會改用原本的處理方式。實機測試僅涵蓋 Linux 上的 RTX 4070 Ti SUPER 和 RTX 5060 Ti。[Anima 在 Linux 上的測速結果](docs/releases/release-1.1.22.md)

使用 BF16 Anima 2B 時，RS 可加速 AdaLN，並在影像 token 數為 1,536–16,384 時嘗試加速區域自注意力。符合條件的 Token LoRA 也會融合圖像 Q/K/V、輸出投影與 FFN 投影，並透過 CUDA Graph 計算提示詞分數。投影融合支援一個正向 CFG 列及最多兩個秩為 32 的加性 LoRA。`generation_info` 會記錄實際執行的核心。

同一次採樣中，文字條件和投影權重相同時會重用文字 K/V 投影。

## 佈局、遮罩與區域性修復

在 **RS 角色位置**中拖動編號點、矩形或遮罩。外部 MASK 使用 **RS 角色遮罩**，也可透過 **RS 角色遮罩繪製**在僅供顯示的參考圖上塗畫。[遮罩指南與示例](docs/character-masks.md)

生成**兩個人和一個詞**時使用三個槽位：兩個 `character` 點區域與一個 `text` 矩形。將實際文字連線到文字行的 STRING，LoRA 保持 None。物體可使用 `character` 矩形槽位並填寫物體描述。區域控制使用 `layout_method=regional`；MOSS 原生布局的每個區域需為矩形或遮罩。**`moss_native` 會將最終遮罩轉換為外接矩形，不保留輪廓細節。** [混合佈局](examples/epsilon) · [物體示例](examples/epsilon/objects) · [佈局指南](docs/regional-layout.md)

**RS OpenPose 自動遮罩**從骨架構建大致的人物遮罩，不向模型輸入骨架本身。可選部位名稱引導預設關閉，支援 Anima/SDXL。**RS 角色重疊控制**可在 Anima/SDXL 和實驗性 SD1.5 中延後非重疊區域的分離衰減。均不保證準確關節與接觸。[姿勢輸入、預覽與限制](docs/openpose-mask-guides.md) · [姿勢示例](examples/openpose)

區域性修復可載入[生成＋細節修復工作流](examples/detailer/two-characters-detailer-anima.json)。向 **RS 多角色細節修復**連線影像、角色管線、相同 MODEL/CLIP/VAE，以及 **RS 檢測組合載入器**和 **RS 角色標籤模型載入器**。建議從面部 SEGM、WD ViT v3、重繪強度 **0.25** 開始。標籤模型只選擇原有角色提示詞，不追加推斷標籤。請檢查輸出的角色分配報告。[執行檢查與限制](docs/validation/detailer-validation.md)

## 恢復生成設定

在 **RS 多角色影像載入器**中開啟原始 PNG/WebP，將其角色管線連線到取樣器。角色設定和共用正向提示詞來自影像。取樣器會將影像的共用負向提示詞與取樣器中輸入的負向提示詞合併。開啟 **use_image_settings** 可同時恢復種子、尺寸及取樣/區域引數；使用預設或當前控制元件時請關閉。

模型、LoRA、CLIP、VAE 需顯式連線；後設資料不會自動下載或載入檔案。參考圖需重新連線。這是基於文字與種子的重新生成；細節修復另行執行遮罩 img2img。可匯入 NAI V4 風格角色描述，但無法在本地復現其取樣設定。[後設資料與恢復範圍](docs/architecture.md)

## 節點一覽

介面標籤與說明支援英語、韓語、日語、簡體中文和繁體中文，並跟隨 ComfyUI 語言設定。

| 節點 | 用途 |
| --- | --- |
| RS 角色提示詞 / LoRA / 位置 / 管線彙總 | 按編號構建角色設定，輸出取樣器/細節修復管線。 |
| RS 角色遮罩 / 遮罩繪製 | 連線外部遮罩或按編號繪製。 |
| RS 3D 姿態遮罩（實驗） | 從 3D 場景產生編號輪廓，並在支援的模型上引導姿態。 |
| RS OpenPose 自動遮罩 / 角色重疊控制 | 建立姿勢遮罩並調節重疊區域分離。 |
| RS 角色影像參考（實驗性，不推薦） | 將參考圖關聯到角色編號。 |
| RS 多角色取樣器 / 影像載入器 | 生成影像並恢復儲存設定。 |
| RS 漸進解析度取樣器 / RS 統一相機控制 | 逐步提高解析度或設定相機視角。 |
| RS 多角色細節修復 / 檢測組合載入器 / 角色標籤模型載入器 | 檢測、匹配和區域性修復角色。 |
| RS 多角色提示詞（舊版） | 保留以相容舊工作流，新工作流請使用模組化節點。 |

## 限制與排錯

- 每次生成一張，最多 10 個輸入槽位。密集佈局與交叉物體可能導致多餘/缺失人物、特徵混合或分鏡。只有一個角色時佔用全畫布，移動唯一的點不會移動人物。
- 如果角色管線提供了個別負向提示詞，取樣器只在對應槽位的遮罩內將其與共用負向提示詞合併。留空時僅使用共用負向提示詞。不支援按時間排程的文字條件。
- 區域取樣器不支援 SD2、專用 inpainting/refiner 檢查點、FLUX Fill/Control 或外部 ControlNet/注意力補丁。可選影像參考有獨立的後端與限制。
- 取樣器支援 **1–10000 步、CFG 0–100**。預設不識別所連線的模型，也不保證品質。優先從對應模型工作流開始。
- 恢復需原始後設資料及匹配的檔案/環境。社交平臺可能剝離後設資料；自動儲存不保留無關 EXIF/GPS/相機資訊。
- 報錯時請在 [issue](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/issues) 中附上擴充套件/核心版本、準確的模型與 LoRA 版本、工作流 JSON 和完整 traceback。

[文件與驗證索引](docs/README.md) 分別記錄實際生成、介面卡數值及 CPU/CI 相容性檢查。

## Thanks to everyone using my code

| 專案 | 取樣器用法 |
| --- | --- |
| [chang-nagato-meng/createpicture](https://github.com/chang-nagato-meng/createpicture) | 將兩名角色左右或上下排列，[分別設定提示詞和 LoRA](https://github.com/chang-nagato-meng/createpicture/blob/c0789c4f8dc22d6c6ac5fe6eff068fb1a1440b3f/auto_gen.py#L585-L624)。 |
| [BoltBlue121/dsh-moss-draw](https://github.com/BoltBlue121/dsh-moss-draw) | 連接 RS 位置節點與取樣器的 [MOSS-Image 雙人工作流程](https://github.com/BoltBlue121/dsh-moss-draw/blob/f761c6854de74f70c47c23911d1faf4489cc65fc/plugin/templates/characters.json#L200-L261) |
| [loliRuriruri/gemmastudio](https://github.com/loliRuriruri/gemmastudio) | 在 [Anima](https://github.com/loliRuriruri/gemmastudio/blob/476eeed56d5abcc94b41266abb8a0e734849fed5/asar_live/src/main.js#L2483-L2525) 和 [MOSS-Image](https://github.com/loliRuriruri/gemmastudio/blob/476eeed56d5abcc94b41266abb8a0e734849fed5/asar_live/src/moss-workflow.js#L153-L195) 中從左到右排列 2 至 6 名角色。 |
| [KeLuoVs/lu-lora-picker](https://github.com/KeLuoVs/lu-lora-picker) | 使用漸進式解析度取樣器，[只為兩名角色中的一人套用角色 LoRA](https://github.com/KeLuoVs/lu-lora-picker/blob/903160c1977742edb53250ddfdb7c6f106d16ae3/lib/generate.js#L197-L226)。 |
| [guaideyak/ST-BaiBai-Image](https://github.com/guaideyak/ST-BaiBai-Image) | [將漫畫分鏡中每名角色的描述和邊界框對應到 RS 欄位](https://github.com/guaideyak/ST-BaiBai-Image/blob/c8242e425f3de5e9a664e063b3434f7b308aafc0/src/backends/rsLayout.ts#L137-L161) · [Anima 工作流程](https://github.com/guaideyak/ST-BaiBai-Image/blob/c8242e425f3de5e9a664e063b3434f7b308aafc0/examples/rs-multicharacter-anima-api.json#L112-L131) |
| [mhbzhy-lost/yugang](https://github.com/mhbzhy-lost/yugang) | [Anima 2.9B 雙人工作流程](https://github.com/mhbzhy-lost/yugang/blob/80700a2e246ba0983d9b0716d4dd9d76a03dd360/src/tools/draw/backends/anima2.9b/multi.json#L286-L295) · [為 RS 取樣器加入遮罩 img2img 功能的修補檔](https://github.com/mhbzhy-lost/yugang/blob/80700a2e246ba0983d9b0716d4dd9d76a03dd360/experiments/anima-interaction-v1/patches/rs-img2img.patch#L167-L185) |

**建置與 3D 資源**

- [nasburi/mugi-comfyui-video](https://github.com/nasburi/mugi-comfyui-video) · [在 Docker 映像檔中安裝指定提交版本的 RS](https://github.com/nasburi/mugi-comfyui-video/blob/542ae7b769ffebbecbc9343d59fcfc7076095491/Dockerfile.rs#L17-L23)，並[在 CI 中檢查節點是否已註冊](https://github.com/nasburi/mugi-comfyui-video/blob/542ae7b769ffebbecbc9343d59fcfc7076095491/.github/workflows/build-rs.yml#L34-L51)。
- [joykst96/comfyui-kludge](https://github.com/joykst96/comfyui-kludge) · 找不到用於 3D 姿勢的 MHR 人體網格時，也會[尋找 RS 隨附的網格](https://github.com/joykst96/comfyui-kludge/blob/dba098377c20e664ff86b7f849fd9e00a9204d96/pose3d.py#L39-L42)。

## 開發與許可證

安裝 Torch、NumPy、Pillow 後，在倉庫根目錄執行：

```sh
python -m unittest discover -s tests -p 'test_*.py' -v
node tests/test_ui.cjs
```

原生整合測試可將 `RS_MC_TEST_COMFYUI` 設為 ComfyUI 原始碼目錄。[CI 配置](.github/workflows/tests.yml) 列出全部 JavaScript 介面測試及核心/系統矩陣。

GPL-3.0-only。參閱 [COPYING](COPYING)、[第三方宣告](THIRD_PARTY_NOTICES.md)及[原始碼來源](docs/source-lineage.json)。
