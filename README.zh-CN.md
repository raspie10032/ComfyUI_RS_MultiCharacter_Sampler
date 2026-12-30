# RS MultiCharacter Sampler

在 ComfyUI 中为每个角色设置独立提示词、LoRA 和区域，再用一个采样器生成。可通过点、矩形、遮罩或 3D 场景引导角色的位置。

[English](README.md) · [한국어](README.ko.md) · [日本語](README.ja.md) · **简体中文** · [繁體中文](README.zh-TW.md) · [详细文档](docs/README.md) · [更新记录](CHANGELOG.md) · [发布版本](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases) · [Thanks to everyone using my code](#thanks-to-everyone-using-my-code)

**[1.5.5](docs/releases/release-1.5.5.md)** 修复 GGUF 和 FP8 区域 LoRA 的应用问题 · FLUX.3 可同时使用文本缓存与参考图 · 改进 CUDA 流与显存管理

**[1.5.4](docs/releases/release-1.5.4.md)** 加载 YOLO 检测模型（`.pt`、`.pth`）前进行静态检查 · 校验目录中模型的 SHA-256

**[1.5.3](docs/releases/release-1.5.3.md)** SnapRef MOSS v4.1 · 独立调节角色与画风强度 · [SnapRef 图文指南](docs/snapref-mix.md)

[工作流目录](examples/README.md) · [源码结构](src/README.md) · [实验资料](docs/README.md#validation-reports)

<details>
<summary>早期版本亮点 (1.1.31–1.3.0)</summary>

**[1.3.0](docs/releases/release-1.3.0.md)** 使用 SLERP 或线性插值混合第二个种子的初始噪声。默认强度为 0。

**[1.2.9 Hangeul](docs/releases/release-1.2.9.md)** 在配备 NVIDIA SM120 和 Triton 的环境中也可加速 MOSS Image BF16 生成。在现有工作流中启用 Model Boost 即可。

**[1.2.8 Hangeul](docs/releases/release-1.2.8.md)** 可加速最多 10 个槽位的 Anima 词元 LoRA，支持混合秩和 SnapRef。未启用参考图的旧工作流无需提供 SnapRef 图片。

**[1.2.7 Hangeul](docs/releases/release-1.2.7.md)** 在 Anima Cosmos 的 CFG 共享检查失败后，如果同时计算两路条件的结果与原始输出逐位一致，仍可继续使用 Boost。支持的 LoRA 配置也可复用文本 K/V，包括 INT8 Fast 的 Stochastic 模式。

**[1.2.6 Hangeul](docs/releases/release-1.2.6.md)** 启用 Comfy Kitchen INT8 注意力后，Anima Cosmos 的两路 CFG 输入完全相同时也能共享计算。此功能适用于 BF16 模型和受支持的 INT8 模型。Turbo 在 CFG 为 1 时本来就只计算一路。

从 **[1.2.5 Hangeul](docs/releases/release-1.2.5.md)** 开始，采样结束后，查看 ComfyUI 控制台中的 `[RS Anima Boost]` 一行，即可了解哪些加速功能实际生效，以及 Cosmos 跳过 CFG 计算共享的原因。

**[1.2.4 Hangeul](docs/releases/release-1.2.4.md)** 在同时使用动态显存和标准 LoRA 时，如果两路 CFG 输入完全相同，Anima Cosmos 即使没有文本缓存也能共享计算。在 RTX 4070 Ti SUPER 上将正负提示词都留空，为 1278 × 1600 的漫画上色时，20 步采样耗时从 v1.2.3 的 33.82 秒降至 18.80 秒。

**[1.2.3 Hangeul](docs/releases/release-1.2.3.md)** 针对 NVIDIA Ada GPU 优化了 Anima 的 BF16 运算。在 RTX 4070 Ti SUPER 上启用动态显存和上色 LoRA，使用空提示词或短提示词时，Anima Turbo 的处理速度比 v1.2.2 提高了 4.4% 至 5.5%。

**[1.2.2 Hangeul](docs/releases/release-1.2.2.md)** 支持在 KSampler 和两种 RS 采样器中使用 [Anima Cosmos 参考](docs/anima-cosmos.md) 为漫画上色。模型加速可在两个 CFG 输入相同时减少重复计算。此版本还优化了 SnapRef、Role K/V 和 Reference Frame。

**[1.2.1 Hangeul](docs/releases/release-1.2.1.md)** 移除了遮挡右下角工具栏的 RS Workspace 固定按钮。现在可以右键点击画布空白处打开工作区。

**[1.2.0 Hangeul](docs/releases/release-1.2.0.md)** 新增 [RS 通用压缩流式加载](docs/compression.md)。将支持的模型无损压缩为 `.comp.safetensors`，再使用 RS 节点加载。[Krea 2 INT8 示例](examples/compression/krea2-int8-2048.json)

**[1.1.33 Hangeul](docs/releases/release-1.1.33.md)** 支持在 Anima 中同时使用模型加速和兼容的内置 Kitchen INT8、SOL 选择节点。提供 13 组可对比加速开关效果的工作流，其中包括两种可选的五区域配置。

**[1.1.32 Hangeul](docs/releases/release-1.1.32.md)** 为 MOSS FITQ 增加了 KSampler 加速，并实验性地优化了 MiniMax H3 的调制运算。发布页提供 4 款 FITQ 模型的实测结果和 7 个工作流。使用 FITQ 模型需另行安装 [ComfyUI-FITQ](https://github.com/IHaBiS02/ComfyUI-FITQ)。

**[1.1.31 Hangeul](docs/releases/release-1.1.31.md)** 为 KSampler 新增 **RS Universal Model Boost**，并为 RS 采样器添加区域缓存。Anima 支持 [SnapRef v3](docs/image-reference.md#snapref-v3) 双人模式和适配器自动下载。

</details>

## 下载工作流

- **双角色入门示例。** 输入公共场景和两个角色的提示词，然后调整位置。 [Anima 工作流 JSON](examples/modular/two-characters-anima.json) · [设置步骤](#从示例工作流开始)
- **五角色全功能工作流。** 将 RS TIPO Native、角色专用 LoRA 和 3D 姿态接入一个 RS 渐进分辨率采样器。Anima 2B 示例使用 LLLite 引导五人围成一圈、俯视地面相机的姿态。 [含英文图解指南、工作流 JSON 和 PNG 的 ZIP](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases/download/v1.1.16/RS-All-in-One-Anima-5-EN.zip) · [韩文标签工作流 JSON](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases/download/v1.1.16/RS-All-in-One-Anima-5.json)

五角色工作流需要支持 Anima LLLite 的 ComfyUI、RS MultiCharacter Sampler 1.1.16、RS TIPO Native 0.2.15，以及处理通配符的 Impact Pack。解压后打开 `guide.html` 查看模型设置和各项功能的截图。 [RS TIPO Native](https://github.com/raspie10032/ComfyUI_RS_TIPO_Native/releases/tag/v0.2.15) · [ComfyUI-Impact-Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack)

## 打开应用界面 — RS Workspace（实验）

**从1.1.0起随本扩展提供，无需另装应用。**

1. 在ComfyUI-Manager中将 **RS MultiCharacter Sampler** 安装或更新至 **1.2.1及以上**。Git用户在扩展目录中运行 `git pull --ff-only`。
2. **重启ComfyUI服务器**，打开平时使用的ComfyUI页面，按 **Ctrl+Shift+R**（macOS：**Cmd+Shift+R**）强制刷新。
3. 右键点击画布空白处，选择 **RS 模型工作区（实验版）**。支持扩展命令的前端也可从 **编辑** 菜单打开。
4. 在左侧选择已安装模型，应用自动切换加载器、初始参数和功能路径。输入角色提示词、调整区域后，点击 **生成**。
5. 点击 **节点图**返回实际工作流。原有工作流保留在单独标签页中。

RS Workspace 会跟随 ComfyUI 的语言设置。菜单、遮罩编辑工具和操作提示支持简体中文、繁体中文、英语、日语和韩语。[英文指南](docs/app-workspace.md) · [韩文完整指南](docs/app-workspace.ko.md)。基础模型需另行准备。若菜单项未出现，请检查版本、服务器重启、浏览器强制刷新及扩展启用状态，并避免重复安装。

## 主要功能

![未使用 LoRA 的 Anima 双角色示例](https://raw.githubusercontent.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/ff28f9dd1fd746fc9f1dcac9ace6b7b75d4252cc/examples/two-characters-result.png)

**采样。** 使用 ComfyUI 的采样器和调度器。在渐进分辨率节点中将 `start_scale` 设为低于 1.0，即可从较小尺寸开始，在采样时用 Lanczos 放大。较低的起始比例可能缩短耗时，也可能改变细节或构图。 [渐进分辨率用法](docs/progressive-resolution.md)

**相机视角：** [RS 统一相机控制](docs/camera-control.md) 可应用合并 LoRA、42 视角相机与 LoRA，或单独生成视角标签。可在节点内调整方向、高度、距离、随机视角，还可选择区域缩放、旋转和平面透视变换。生成的三维姿态取决于模型。

**相机功能参考：** [Anima 相机标签辅助](https://arca.live/b/aiart/179423561) / `ComfyUI-KR-Camera-Control`（原始署名：`ComfyUI_bsk_UI` / 灰暗x）。[参考范围与来源说明](THIRD_PARTY_NOTICES.md#camera-control-references)。

感谢 **Larve_X** 分享 Krea 2 角色 LoRA 的词元路由方法，也感谢 **Thomas_Shelby** 发布 SnapRef Moss PRE1。[Krea 2 原帖](https://arca.live/b/aiart/190906450) · [SnapRef Moss 原帖](https://arca.live/b/aiart/190909611)

**3D 布局与姿态引导（实验）。** 3D 编辑器将各人物的轮廓投影为编号区域。使用 `pose_control=auto` 时，采样器还可在 Anima 2B（LLLite）、Krea 2 Turbo（人体关键点）和 MOSS-Image SFT（人物颜色与深度）上应用对应的姿态适配器。选择 `masks_only` 或使用 Anima 2.9B、SDXL 等无对应适配器的模型时，仅使用人物区域。 [3D 姿态设置与限制](docs/pose3d.md#experimental-pose-adapter-path)

**图像 → 3D（实验）:** 将单人图像拖入3D姿态节点，自动估计并打开编辑器。保留半身图像的比例和裁剪范围。群组编辑时只替换选中人物。首次下载SAM 3D Body（2.83GB，单独SAM License）。[用法](docs/pose3d.md#import-another-image-while-editing)。

- 公共场景提示词与独立角色提示词，最多 **10 个角色/文字区域**。
- 为各角色指定 LoRA，通过点、矩形、外部遮罩或按编号绘制的遮罩设置位置。
- 将彩色 OpenPose PNG、JSON 或 `POSE_KEYPOINT` 数据转换为可编辑的人物遮罩。
- 检测角色，使用对应的原始提示词和 LoRA 进行局部细节修复。
- 保存 PNG/WebP 生成设置，并通过图像加载器恢复。

坐标与遮罩只引导提示词影响区域，不保证准确人数、身份、姿势或文字拼写。[角色图像参考](docs/image-reference.md) 为**实验性支持，不推荐使用**；有合适的角色 LoRA 时优先使用 LoRA。

**Anima 图像参考（实验功能）。** 在编号图像参考节点中可选择 SnapRef v2a、Reference Frame v2 或 Role Ref KV v2/v3，均支持 2B 和 2.9B。在 2B 上，SnapRef 和 Reference Frame v2 可与 3D 姿势 LLLite 同时使用。[用法和支持范围](docs/image-reference.md#anima-reference-methods)

**[Anima Cosmos 参考](docs/anima-cosmos.md)** 支持整页漫画上色。使用 RS 普通或渐进式采样器时，将 VAE Encode 输出连接到 `cosmos_reference`。使用 KSampler 时，请连接 **RS Anima Cosmos Reference**。两种示例均可使用模型加速，无需外部 Cosmos 节点。

## 安装与更新

在 ComfyUI-Manager 中搜索 **RS MultiCharacter Sampler**，或查看 [Comfy Registry 页面](https://registry.comfy.org/publishers/raspie10032/nodes/comfyui-rs-multicharacter-sampler)。包 ID：`comfyui-rs-multicharacter-sampler`。

手动安装时，在 **`ComfyUI/custom_nodes` 文件夹内**执行：

```sh
git clone https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler.git
```

通过 Manager 更新，或在已有 Git 安装文件夹内运行 `git pull --ff-only`。安装或更新后，**重启 ComfyUI 并刷新浏览器**。同一扩展只保留一个安装副本。

需要 Python **3.11+**、Torch、NumPy 和 Pillow。ComfyUI 核心必须原生支持所选模型系列；扩散模型、匹配的文本编码器和 VAE 需自行准备。如果 Load CLIP 缺少 `krea2` 或 `moss_image` 选项，请更新核心及运行环境。参阅[兼容性与测试版本](docs/compatibility.md)。

在 ComfyUI 设置中将语言切换为 **中文**或**繁體中文**，即可显示相应的节点名称、输入/输出标签、说明面板和悬停提示。鼠标停留约 **2 秒**后显示简短说明。内部节点 ID、模型文件名及 `regional`、`moss_native` 等设置值保持原样，已有工作流仍可使用。详细专题文档目前主要为英文。

可选功能需另行配置：

| 功能 | 配置 |
| --- | --- |
| 本地细节修复 | 通过 Manager 安装 **ComfyUI-Impact-Pack** 和 **ComfyUI-Impact-Subpack**，再用 ComfyUI 的 Python 安装 `requirements-detailer.txt`。SAM 可选。执行时自动下载所选且缺失的检测/标签目录模型。 |
| 图像参考 · 实验性 | Anima 使用参考帧，Krea 2 使用 Identity Edit v2，FLUX 使用原生参考（FLUX.1 需要 Kontext）。MOSS-Image Base 也支持 SnapRef Moss PRE1。用 ComfyUI 的 Python 安装 `requirements-reference.txt`。启用参考可能下载额外模型；关闭或强度为 0 时不加载。[后端与限制](docs/image-reference.md) |

## 从示例工作流开始

加载[模块化 Anima 双角色工作流](examples/modular/two-characters-anima.json)，或使用下方对应模型的示例。普通 JSON 用于界面导入，文件名以 `-api.json` 结尾的文件用于 API。也可将原始[工作流 PNG](https://raw.githubusercontent.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/ff28f9dd1fd746fc9f1dcac9ace6b7b75d4252cc/examples/two-characters-workflow.png) 拖入画布。

1. 在加载器中选择已安装的 **MODEL、CLIP、VAE**。Anima 示例的 Load CLIP 类型保持为 `stable_diffusion`。
2. 将 STRING 文本节点连接到 **RS 角色提示词**，每行填写对应角色的外观和动作。公共场景、风格、总人数写在采样器的公共提示词中，排除项写在公共负向提示词中。
3. 使用 **RS 角色位置**设置布局。X/Y 为 0–1，左上角是 `(0, 0)`。提示词、LoRA、位置节点的编号必须对应。
4. 将构建节点连接到 **RS 角色管线汇总**，再将 `character_pipe` 连接到 **RS 多角色采样器**。LoRA 和位置可省略，汇总前各构建节点的连接顺序不限。
5. 选择**模型系列预设 → 应用预设**，确认分辨率和模型相关设置后执行。预设只复制采样/区域参数，模型、LoRA、提示词、布局、尺寸与种子需另行选择。

自动保存将结果写入 `output/RS_MultiCharacter/`，支持 PNG、无损 WebP 和有损 WebP，并保留生成信息。若需要在图像中嵌入可编辑工作流，请使用 ComfyUI 标准的 **Save Image** 节点。

[角色构建指南](docs/modular-characters.md) · [预设数值](docs/model-presets.md) · [Anima 采样器/调度器比较](docs/sampler-combinations.md)

## 模型与示例

**RS NAI 互通：** 更新两个扩展后，角色与上下文管线、检测组合加载器及标签器可相互连接。共享提示词与坐标，并在往返时保留本地遮罩、LoRA 和各后端的生成设置。[行为与限制](docs/shared-nai-context.md)。

下列配置是起点，并非通用的质量保证。FLUX 各变体有不同工作流与采样要求。

| 模型系列 | 工作流 | 起始设置与范围 |
| --- | --- | --- |
| **Anima** | [双角色](examples/modular/two-characters-anima.json) | 主要示例；使用匹配的编码器和 Qwen Image VAE。默认 Euler ancestral / SGM uniform。 |
| **SDXL / Illustrious** | [双角色](examples/basic/two-characters-sdxl.json) · [角色 LoRA](examples/character-lora/illustrious.json) | Load Checkpoint 提供 MODEL/CLIP/VAE。基础示例：30 步、CFG 5.5、Euler ancestral / normal。[已测试衍生模型与限制](docs/validation/sdxl-validation.md) |
| **FLUX.1 / 2 / 3** | [各模型工作流](examples/flux) | 包括 Dev、Schnell、Klein 等变体。[变体矩阵与验证](docs/validation/flux-validation.md) |
| **Krea 2 Turbo** | [双角色](examples/basic/two-characters-krea2.json) · [角色 LoRA](examples/character-lora/krea2.json) | 8 步、CFG 1、Euler / simple；Qwen3-VL 4B（`krea2`）+ Qwen Image VAE。CFG 1 时公共负向不生效。 |
| **MOSS-Image SFT** | [基础](examples/basic/two-characters-moss.json) · [8 步 LoRA](examples/moss-8step/two-cfg3.json) | 基础：50 步、CFG 3、Euler / simple；Qwen3.5 9B（`moss_image`）+ Flux2 VAE。[8 步配置](docs/moss-8step.md) 需另接加速 LoRA。 |
| **SD1.5 · 实验性，不稳定** | [双角色](examples/basic/two-characters-sd15.json) | 已验证运行，人数和外观分离不稳定。[试验与限制](docs/validation/sd15-validation.md) |

Krea 2 和 MOSS 的区域支持为实验性。MOSS 使用 ComfyUI 普通 CFG，不包含官方管线中负向分支跳过第 22 层的逻辑。[模型文件与验证](docs/validation/krea-moss-validation.md)

## 角色 LoRA 与适配器

在 **RS 角色 LoRA** 中选择各角色的文件及模型/CLIP 强度。采样器前连接标准 ComfyUI LoRA 加载器可应用全局 LoRA。基础模型、适配器架构与维度必须匹配。

- **精确应用**为默认：每组 LoRA 设置独立预测，受支持路径使用低秩矩阵优化。
- **普通应用**：受支持的 Anima/SDXL 线性 LoRA 共享层计算，使用固定区域权重。
- **词元应用**：共享层计算，根据 RS 区域内角色提示词的注意力调整各图像词元的 LoRA 权重。适用于 Krea 2、Anima、MOSS、SDXL 和兼容的 FLUX 线性层。无法使用词元应用时，如果所选图像参考方式允许精确模式，就切换到精确模式并在生成信息中记录原因。
- 静态适配器支持 **LoRA、LoCon/Tucker、DoRA、LoHa/DoHa、LoKr/DoKr、GLoRA、OFT/BOFT、IA³ 及匹配的 diff/set 补丁**。打包 INT8/FP8 路径包括 MOSS 的部分 Q/K/V LoRA。复杂适配器可能增加耗时与临时内存。

**GGUF：**连接另行安装的 **ComfyUI-GGUF** 加载器的 MODEL 输出。应用角色 LoRA 时保留压缩权重。FLUX 选择普通模式时会切换到精确模式。[安装与已验证范围](docs/gguf-compatibility.md)

**原生量化：**在支持的模型系列中保留 FP8／INT8 压缩权重，使用所连接加载器的运算应用角色 LoRA。可用内核和画质取决于量化模型、ComfyUI 和 GPU。[格式、验证范围与限制](docs/quantization-compatibility.md)

**T-LoRA、GLoKr、其他自定义张量及改变形状的补丁不在此适配器路径的支持范围内。** 模型/CLIP 限制和数值检查见[适配器格式指南](docs/adapter-formats.md)。另见 [LoRA 配置](docs/regional-lora.md)、[模式比较](docs/validation/shared-lora-experiment.md)和[角色 LoRA 测试矩阵](docs/validation/character-lora-matrix-20261021.md)。

## 模型加速

受 Blackwell FlashAttention 2 内核补丁文章启发，我们测试了 RS 能否在输出逐位一致的情况下缩短生成时间。感谢原文作者。 [原文](https://arca.live/b/hypernetworks/190995511)

在 RS MultiCharacter Sampler 或 Progressive Sampler 中启用**模型加速**（`anima_boost`），也可在 RS Workspace 的生成设置中开启。默认关闭。使用标准 `KSampler` 时，通过 `MODEL` 端口依次连接 `Load Diffusion Model → RS 通用模型加速 → KSampler`。

**PyTorch 区域缓存**无需特定 GPU 指令。在非 CUDA 设备或 ROCm 上开启模型加速时，RS 采样器会自动选择这条路径。它可复用 Anima 的文本掩码以及 FLUX、MOSS、Krea 2 的区域索引等数据。普通 KSampler 不使用该缓存。模型和 PyTorch 仍需支持所用设备。已在 CPU 小张量和两张 NVIDIA 显卡上测试，尚未实测 AMD 和 Apple GPU。调试时可设置 `RS_BOOST_TORCH_ONLY=1` 跳过 RS 专用内核。

**NVIDIA 通用内核**需要 64 位 Linux 或 Windows、CUDA 版 PyTorch 和原生支持 BF16 的 NVIDIA GPU（SM 8.0 及以上）。RS 优先使用针对当前 GPU 优化的预编译内核。没有匹配的内核时，支持 PTX 8.7 的驱动可即时编译内置的 PTX。无需另装 Triton 或 CUDA Toolkit。

内核不可用或逐位一致性检查失败时，仅该项运算回退到常规实现。实机测试仅覆盖 Linux 上的 RTX 4070 Ti SUPER 和 RTX 5060 Ti。[Anima 在 Linux 上的测速结果](docs/releases/release-1.1.22.md)

对于 BF16 Anima 2B，RS 可加速 AdaLN，并在图像 token 数为 1,536–16,384 时尝试加速区域自注意力。符合条件的 Token LoRA 还会融合图像 Q/K/V、输出投影和 FFN 投影，并用 CUDA Graph 计算提示词得分。投影融合支持一个正向 CFG 行以及最多两个秩为 32 的加性 LoRA。`generation_info` 会记录实际运行的内核。

同一次采样中，文本条件和投影权重相同时会复用文本 K/V 投影。

## 布局、遮罩与局部修复

在 **RS 角色位置**中拖动编号点、矩形或遮罩。外部 MASK 使用 **RS 角色遮罩**，也可通过 **RS 角色遮罩绘制**在仅供显示的参考图上涂画。[遮罩指南与示例](docs/character-masks.md)

生成**两个人和一个词**时使用三个槽位：两个 `character` 点区域与一个 `text` 矩形。将实际文字连接到文字行的 STRING，LoRA 保持 None。物体可使用 `character` 矩形槽位并填写物体描述。区域控制使用 `layout_method=regional`；MOSS 原生布局的每个区域需为矩形或遮罩。**`moss_native` 会将最终遮罩转换为外接矩形，不保留轮廓细节。** [混合布局](examples/epsilon) · [物体示例](examples/epsilon/objects) · [布局指南](docs/regional-layout.md)

**RS OpenPose 自动遮罩**从骨架构建大致的人物遮罩，不向模型输入骨架本身。可选部位名称引导默认关闭，支持 Anima/SDXL。**RS 角色重叠控制**可在 Anima/SDXL 和实验性 SD1.5 中延后非重叠区域的分离衰减。均不保证准确关节与接触。[姿势输入、预览与限制](docs/openpose-mask-guides.md) · [姿势示例](examples/openpose)

局部修复可加载[生成＋细节修复工作流](examples/detailer/two-characters-detailer-anima.json)。向 **RS 多角色细节修复**连接图像、角色管线、相同 MODEL/CLIP/VAE，以及 **RS 检测组合加载器**和 **RS 角色标签模型加载器**。建议从面部 SEGM、WD ViT v3、重绘强度 **0.25** 开始。标签模型只选择原有角色提示词，不追加推断标签。请检查输出的角色分配报告。[执行检查与限制](docs/validation/detailer-validation.md)

## 恢复生成设置

在 **RS 多角色图像加载器**中打开原始 PNG/WebP，将其角色管线连接到采样器。角色设置和公共正向提示词来自图像。采样器将图像的公共负向提示词与采样器中输入的负向提示词合并。开启 **use_image_settings** 可同时恢复种子、尺寸及采样/区域参数；使用预设或当前控件时请关闭。

模型、LoRA、CLIP、VAE 需显式连接；元数据不会自动下载或加载文件。参考图需重新连接。这是基于文本与种子的重新生成；细节修复另行执行遮罩 img2img。可导入 NAI V4 风格角色描述，但无法在本地复现其采样设置。[元数据与恢复范围](docs/architecture.md)

## 节点一览

界面标签与说明支持英语、韩语、日语、简体中文和繁体中文，并跟随 ComfyUI 语言设置。

| 节点 | 用途 |
| --- | --- |
| RS 角色提示词 / LoRA / 位置 / 管线汇总 | 按编号构建角色设置，输出采样器/细节修复管线。 |
| RS 角色遮罩 / 遮罩绘制 | 连接外部遮罩或按编号绘制。 |
| RS 3D 姿态遮罩（实验） | 从 3D 场景生成编号轮廓，并在支持的模型上引导姿态。 |
| RS OpenPose 自动遮罩 / 角色重叠控制 | 创建姿势遮罩并调节重叠区域分离。 |
| RS 角色图像参考（实验性，不推荐） | 将参考图关联到角色编号。 |
| RS 多角色采样器 / 图像加载器 | 生成图像并恢复保存设置。 |
| RS 渐进分辨率采样器 / RS 统一相机控制 | 逐步提高分辨率或设置相机视角。 |
| RS 多角色细节修复 / 检测组合加载器 / 角色标签模型加载器 | 检测、匹配和局部修复角色。 |
| RS 多角色提示词（旧版） | 保留以兼容旧工作流，新工作流请使用模块化节点。 |

## 限制与排错

- 每次生成一张，最多 10 个输入槽位。密集布局与交叉物体可能导致多余/缺失人物、特征混合或分镜。只有一个角色时占用全画布，移动唯一的点不会移动人物。
- 如果角色管线提供了单独的负向提示词，采样器只在对应槽位的遮罩内将其与公共负向提示词合并。留空时仅使用公共负向提示词。不支持按时间调度的文本条件。
- 区域采样器不支持 SD2、专用 inpainting/refiner 检查点、FLUX Fill/Control 或外部 ControlNet/注意力补丁。可选图像参考有独立的后端与限制。
- 采样器支持 **1–10000 步、CFG 0–100**。预设不识别所连接的模型，也不保证质量。优先从对应模型工作流开始。
- 恢复需原始元数据及匹配的文件/环境。社交平台可能剥离元数据；自动保存不保留无关 EXIF/GPS/相机信息。
- 报错时请在 [issue](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/issues) 中附上扩展/核心版本、准确的模型与 LoRA 版本、工作流 JSON 和完整 traceback。

[文档与验证索引](docs/README.md) 分别记录实际生成、适配器数值及 CPU/CI 兼容性检查。

## Thanks to everyone using my code

| 项目 | 采样器用法 |
| --- | --- |
| [chang-nagato-meng/createpicture](https://github.com/chang-nagato-meng/createpicture) | 将两名角色左右或上下排列，[分别设置提示词和 LoRA](https://github.com/chang-nagato-meng/createpicture/blob/c0789c4f8dc22d6c6ac5fe6eff068fb1a1440b3f/auto_gen.py#L585-L624)。 |
| [BoltBlue121/dsh-moss-draw](https://github.com/BoltBlue121/dsh-moss-draw) | 连接 RS 位置节点与采样器的 [MOSS-Image 双人工作流](https://github.com/BoltBlue121/dsh-moss-draw/blob/f761c6854de74f70c47c23911d1faf4489cc65fc/plugin/templates/characters.json#L200-L261) |
| [loliRuriruri/gemmastudio](https://github.com/loliRuriruri/gemmastudio) | 在 [Anima](https://github.com/loliRuriruri/gemmastudio/blob/476eeed56d5abcc94b41266abb8a0e734849fed5/asar_live/src/main.js#L2483-L2525) 和 [MOSS-Image](https://github.com/loliRuriruri/gemmastudio/blob/476eeed56d5abcc94b41266abb8a0e734849fed5/asar_live/src/moss-workflow.js#L153-L195) 中从左到右排列 2 至 6 名角色。 |
| [KeLuoVs/lu-lora-picker](https://github.com/KeLuoVs/lu-lora-picker) | 使用渐进式分辨率采样器，[只为两名角色中的一人应用角色 LoRA](https://github.com/KeLuoVs/lu-lora-picker/blob/903160c1977742edb53250ddfdb7c6f106d16ae3/lib/generate.js#L197-L226)。 |
| [guaideyak/ST-BaiBai-Image](https://github.com/guaideyak/ST-BaiBai-Image) | [将漫画分镜中每名角色的描述和边界框映射到 RS 槽位](https://github.com/guaideyak/ST-BaiBai-Image/blob/c8242e425f3de5e9a664e063b3434f7b308aafc0/src/backends/rsLayout.ts#L137-L161) · [Anima 工作流](https://github.com/guaideyak/ST-BaiBai-Image/blob/c8242e425f3de5e9a664e063b3434f7b308aafc0/examples/rs-multicharacter-anima-api.json#L112-L131) |
| [mhbzhy-lost/yugang](https://github.com/mhbzhy-lost/yugang) | [Anima 2.9B 双人工作流](https://github.com/mhbzhy-lost/yugang/blob/80700a2e246ba0983d9b0716d4dd9d76a03dd360/src/tools/draw/backends/anima2.9b/multi.json#L286-L295) · [为 RS 采样器添加蒙版 img2img 功能的补丁](https://github.com/mhbzhy-lost/yugang/blob/80700a2e246ba0983d9b0716d4dd9d76a03dd360/experiments/anima-interaction-v1/patches/rs-img2img.patch#L167-L185) |

**构建与 3D 资源**

- [nasburi/mugi-comfyui-video](https://github.com/nasburi/mugi-comfyui-video) · [在 Docker 镜像中安装指定提交的 RS](https://github.com/nasburi/mugi-comfyui-video/blob/542ae7b769ffebbecbc9343d59fcfc7076095491/Dockerfile.rs#L17-L23)，并[在 CI 中检查节点注册情况](https://github.com/nasburi/mugi-comfyui-video/blob/542ae7b769ffebbecbc9343d59fcfc7076095491/.github/workflows/build-rs.yml#L34-L51)。
- [joykst96/comfyui-kludge](https://github.com/joykst96/comfyui-kludge) · 找不到用于 3D 姿势的 MHR 人体网格时，也会[查找 RS 随附的网格](https://github.com/joykst96/comfyui-kludge/blob/dba098377c20e664ff86b7f849fd9e00a9204d96/pose3d.py#L39-L42)。

## 开发与许可证

安装 Torch、NumPy、Pillow 后，在仓库根目录运行：

```sh
python -m unittest discover -s tests -p 'test_*.py' -v
node tests/test_ui.cjs
```

原生集成测试可将 `RS_MC_TEST_COMFYUI` 设为 ComfyUI 源码目录。[CI 配置](.github/workflows/tests.yml) 列出全部 JavaScript 界面测试及核心/系统矩阵。

GPL-3.0-only。参阅 [COPYING](COPYING)、[第三方声明](THIRD_PARTY_NOTICES.md)及[源码来源](docs/source-lineage.json)。
