# 3D 场景预设与图像文件夹导入

[English](pose3d-presets.md) · [한국어](pose3d-presets.ko.md) · [日本語](pose3d-presets.ja.md) · **简体中文** · [繁體中文](pose3d-presets.zh-TW.md)

RS MultiCharacter Sampler 1.1.29 内置 G、S 各 400 个，共 **800 个可编辑场景**，涵盖 1～3 人。每个场景包含人物姿势、位置和相机。Q、E 分级可用于自行添加到个人库的场景。

## 选择固定场景

1. 在 **RS Workspace** 左侧启用 **3D 姿势**，进入 **3D 姿势**标签页，点击**打开 3D 编辑器**。
2. 在**场景预设**中选择**人数**、**分级**和具体场景，点击**加载预设**。按需调整人物或相机，再点击**应用到节点**来固定场景。
3. 将启用的角色提示词与场景里的人物编号对应。在**生成 / 细化**中设置输出宽高比。使用节点工作流时，让编辑器画布和采样器的宽高比一致。

使用节点工作流时，将 **RS 3D姿势遮罩（实验版）**的 `building_pipe` 接在 **RS 角色管线汇总** 之前。只想先试人物布局时，选择 `pose_control=masks_only`，无需下载姿态适配器。要在受支持的模型上启用姿态适配器，选择 `auto`。 [节点连接与姿态适配器](pose3d.md#experimental-pose-adapter-path)

## 每次生成随机抽取场景

1. 在 **3D 姿势**标签页或节点中开启**使用随机场景**。第一次用两个角色试跑时，将**人数**设为 **2 人**、**场景分级**设为 **G**。
2. 可以逐个指定人物体型。选择**沿用预设**会保留场景中保存的体型。选择**所有分级**会把人数匹配的个人 Q、E 场景也加入抽取范围。
3. 在 Workspace 的**高级设置**或节点中，将**场景种子**保留为 `-1`，每次执行队列时重新抽取。设为 `42` 等非负整数后，在筛选条件、场景库和画布尺寸相同的情况下会重选同一场景。

普通和渐进式 RS 采样器会把所选场景中已有的动作标签加入全局提示词。在编辑器中将固定场景**应用到节点**即可关闭随机选择。

## 导入自己的图像文件夹

1. 使用原生支持 RT-DETR 和 SAM 3D Body 的 ComfyUI。将 `rt_detr_v4-x-hgnet_fp16.safetensors` 放入 `ComfyUI/models/diffusion_models/`。如果本地缺少 SAM 3D Body 权重，首次导入会下载约 **2.83 GB**。如果提示缺少 `huggingface-hub`，请在 ComfyUI 的 Python 环境里安装参考功能的依赖。 [RT-DETR 权重](https://huggingface.co/Comfy-Org/RT-DETR/blob/main/diffusion_models/rt_detr_v4-x-hgnet_fp16.safetensors) · [参考功能依赖](../requirements-reference.txt) · [SAM 许可证](../SAM-3D-BODY-LICENSE)
2. 将 PNG、JPEG 或 WebP 静态图像直接放入 `ComfyUI/input/my-poses/`。在 **ComfyUI** 目录打开终端，用 ComfyUI 的 Python 运行以下命令。Windows Portable 用户请用 `..\python_embeded\python.exe` 代替 `python`。如果自定义节点的目录名不同，请相应修改路径。

   ```sh
   python custom_nodes/ComfyUI_RS_MultiCharacter_Sampler/tools/pose3d/import-image-folder.py my-poses --rating Q --people 2
   ```

3. 终端显示新增数量后，打开 **3D 编辑器**，在**本地姿势库**中点击**刷新姿势库**。在**场景预设**中选 **2** 和 **Q（自定义）**，加载一项 **Imported pose …**。应用前检查构图和被遮挡的关节。新场景也会加入相同人数和分级下的随机候选。

`--rating` 为整批图像指定 `G`、`S`、`Q` 或 `E` 中的一个分级。`--people 2` 仅保留检测到两人的图像，省略后可导入 1～3 人的图像。人物从左到右编号，终端会列出跳过的文件。

图像在本地处理，`ComfyUI/models/rs_pose3d/scene-presets.json` 保存重建的人物与共用相机，其中没有原图或文件名。随机使用导入的场景时，可选择**沿用预设**并匹配原图宽高比来保留构图。若要给工作流中的场景加动作标签，在**添加到全局提示词的动作标签**中输入内容，然后点击**应用到节点**。
