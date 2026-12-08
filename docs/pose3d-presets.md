# 3D scene presets and image-folder import

**English** · [한국어](pose3d-presets.ko.md) · [日本語](pose3d-presets.ja.md) · [简体中文](pose3d-presets.zh-CN.md) · [繁體中文](pose3d-presets.zh-TW.md)

RS MultiCharacter Sampler 1.1.29 includes **800 editable scenes**, 400 G and 400 S, for one, two or three people. Each scene includes poses, character placement and a camera. Q and E are available for scenes you add to your own library.

## Use a specific scene

1. In **RS Workspace**, turn on **3D Pose** under **Controls** in the left sidebar. Open the **3D Pose** tab and click **Open 3D editor**.
2. Under **Scene presets**, choose **People**, **Rating** and a scene. Click **Load preset** to view it. Adjust the bodies or camera if needed, then click **Apply to node** to use this fixed scene.
3. Match the enabled character prompts to the scene's numbered people. Set the output aspect ratio in **Generation / Detailing**. In a node workflow, match the editor canvas to the sampler.

In a node workflow, add **RS 3D Pose Masks (Experimental)** and connect its `building_pipe` before **RS Finalize Character Pipe**. To try character placement with no pose-adapter download, select `pose_control=masks_only`. Use `auto` to allow the sampler to apply a matching pose adapter on supported models. [Node wiring and pose adapters](pose3d.md#experimental-pose-adapter-path)

## Draw a scene on each run

1. In the **3D Pose** tab or on the node, turn on **Random scene**. Set **People** and **Scene rating**. For a first run with two character prompts, choose **2 people** and **G**.
2. Set each person's body type or leave it on **Preset** to keep the stored proportions. **All ratings** includes any personal Q/E scenes that match the person count.
3. Under **Advanced settings** in Workspace (or on the node), leave **Scene seed** at `-1` to draw on each queued run. Use a nonnegative seed such as `42` to repeat the selection with the same filters, library and canvas size.

The regular and progressive RS samplers add any action tags saved in the selected scene to the global prompt. Apply a fixed scene in the editor to turn random selection off.

## Import your own image folder

1. Use a ComfyUI core with native RT-DETR and SAM 3D Body support. Save `rt_detr_v4-x-hgnet_fp16.safetensors` in `ComfyUI/models/diffusion_models/`. The first import downloads about **2.83 GB** of SAM 3D Body weights if they are missing. If prompted for `huggingface-hub`, install the reference requirements in ComfyUI's Python environment. [RT-DETR weight](https://huggingface.co/Comfy-Org/RT-DETR/blob/main/diffusion_models/rt_detr_v4-x-hgnet_fp16.safetensors) · [Reference requirements](../requirements-reference.txt) · [SAM license](../SAM-3D-BODY-LICENSE)
2. Put PNG, JPEG or WebP still images directly in `ComfyUI/input/my-poses/`. Open a terminal in the **ComfyUI** directory and run the command with the Python used by ComfyUI. For Windows Portable, use `..\python_embeded\python.exe` in place of `python`. Adjust the custom-node directory in the command if your installation uses a different name.

   ```sh
   python custom_nodes/ComfyUI_RS_MultiCharacter_Sampler/tools/pose3d/import-image-folder.py my-poses --rating Q --people 2
   ```

3. When the summary shows scenes were added, open the **3D editor** and click **Refresh library** under **Local pose library**. Under **Scene presets**, select **2** and **Q (personal)**, then load an **Imported pose …** entry. Check the framing and occluded joints before applying. The imported scenes also enter the random pool for their person count and rating.

`--rating` assigns one rating (`G`, `S`, `Q` or `E`) to the entire import. `--people 2` keeps images where the detector finds two people. Remove it to accept one to three detections. People are numbered from left to right. The terminal lists skipped files.

The importer processes images locally and saves the reconstructed bodies and shared camera in `ComfyUI/models/rs_pose3d/scene-presets.json`. Source images and filenames are kept out of the catalogue. For random use with imported scenes, keep the body type on **Preset** and match the source aspect ratio if framing matters. To add an action tag to a selected scene in your workflow, enter it in **Action tags for global prompt** and click **Apply to node**.
