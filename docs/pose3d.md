# Experimental 3D Pose Masks

Arrange native skinned MHR bodies in a local 3D editor, then use their camera-projected silhouettes as numbered character regions. Editing and masks need no inference weights, external service or runtime CDN. Pose conditioning uses a separately trained compatible adapter. Three.js is bundled with the extension.

1. Add **RS 3D Pose Masks (Experimental)**. Drop a one-person PNG/JPEG/WebP (under 20 MB) onto the **Image → 3D** panel, or click to select it. Estimation runs automatically in the ordinary ComfyUI queue, saves the source camera/crop and opens the 3D editor; no separate Load Image/estimator connection or extra Queue/Apply is needed. This replaces the node's current scene with one estimated person. For manual posing, use **Open 3D editor** instead.
2. Choose a character number matching the Prompt/LoRA slot. Add or copy up to ten people. Numbers stay fixed when people cross; renumber explicitly to change the assignment.
3. Choose **Body type** for the selected person. **Adult**, **Teen** and **Child** change head, shoulder and limb proportions and joint positions. Adjust height and body width as needed. Click a joint and drag its colored rings, or use the XYZ sliders. Choose **Move person** to drag the whole person.
4. Drag empty space to orbit the output camera; right-drag pans, the wheel zooms. Use Front/Side/Back to reset the view and set canvas dimensions (64–16384 (8192×4320 pixels total maximum) pixels per side).
5. Choose **Full silhouettes** to keep overlapping character regions, or **Visible silhouettes** to subtract regions hidden behind other people. The small preview shows the actual CPU mask projection.
6. Click **Apply to node**. Connect its `building_pipe` anywhere before **Finalize**, along with the Prompt, LoRA and Position nodes. Finalize still determines the active prompt slots. Set the sampler to the same aspect ratio as the editor; other aspect ratios stretch the normalized masks.

The node outputs its mask preview and two MASK batches (full/visible), sorted by character number. The chosen mode only selects which masks enter the building pipe. `scene_info` lists the batch's character IDs. Scene JSON is stored in the node's workflow widget. Save/load scene buttons also allow an independent JSON backup.

[Drop-in workflow JSON](../examples/pose3d/anima-building-pipe.json) · [Example requirements](../examples/pose3d/README.md)

## Experimental pose-adapter path

**Use one 3D node and its building pipe.** Set `pose_control=auto`, then connect **3D Pose Masks → Prompt/LoRA/Position (any order) → Finalize → RS Sampler**. The sampler uses its loaded model and VAE internally. Do not add a MODEL adapter, patch loader, or VAE connection to the pose node.

- **Anima 2B:** choose `outline_7000` (default) or `shaded_6200` in **Anima LLLite model**. The sampler verifies or downloads the 49 MiB file and renders at sampler dimensions. The shaded option removes outlines from the conditioning image and its preview.
- **Krea2 / MOSS:** uses the existing trained scene adapters and automatic verified weights. MOSS native layout can keep color/depth guidance while character masks become boxes.
- **Other families / Anima 2.9B:** numbered masks only; the sampler reports the missing matching adapter.
- `masks_only` or strength 0 disables learned guidance and downloads nothing. Strength and start/end belong to the 3D node. Anima 2B learned guidance supports numbered SnapRef v2a and Reference Frame v2 image references. For other reference methods, choose `masks_only`. Krea2/MOSS learned guidance requires full resolution.

The old **RS 3D Pose Adapter** MODEL node stays registered and deprecated for existing workflows. Existing socket numbers, pose image and scene JSON outputs are preserved. Older saved 3D nodes without the new controls retain mask-only behavior until auto is selected. The app migrates its own former adapter chain into the editor settings.

New scenes use the bundled native MHR mesh, bind transforms, skin weights and procedural twist supports. Body, hand and finger controls deform the mesh. Scene format v2 is shared by the browser and CPU renderer; existing v1 ellipsoid scenes retain their original geometry and output. The renderer deliberately omits learned pose correctives and facial/body-shape inference.

A successful output connection is not evidence of reliable pose following. The initial ellipsoid tests failed. Native anatomical renders subsequently induced seated and raised-arm poses in controlled Anima 2B tests; the integrated editor tests also show raised-arm transfer, but frontal two-person seating remains unreliable. Hand contact, exact joints, appearance and subject counts remain model-dependent. See the [component comparison](validation/pose3d-validation.md) for paired seeds and failures.

Tested with [toyxyz/Anima_ControlNet-LLLite](https://huggingface.co/toyxyz/Anima_ControlNet-LLLite), `anima_3dpose_outline_7000.safetensors`, strength 1, full denoising interval. This adapter expects anatomical shaded renders with outlines rather than OpenPose sticks. A matching Anima 2B base and a recent native ComfyUI Anima LLLite implementation are required. With `pose_control=auto`, the sampler automatically verifies/downloads and loads these weights. Outline affects only the pose image, never silhouette ownership. No additional model loader is needed.

## Boundaries

- The building pipe carries both numbered masks and the optional learned pose-guidance settings. The sampler renders and applies the matching adapter internally; the generation model never receives the 3D rig itself.
- Adult, Teen and Child use the same skinned MHR rig with different proportions and the same hand and finger controls. Legacy scenes keep ellipsoid bodies. Single-image pose estimation uses the optional SAM 3D Body path below. Clothing simulation, facial controls and video body tracking are not included.
- Masks outside the canvas are clipped. If a selected silhouette is entirely outside/behind the camera or fully hidden in visible mode, Apply/execution explains which character needs correction. Full mode can retain hidden characters.
- Moving a person does not change its prompt number. Prompt enable/count settings determine which numbered regions are used by generation.
- New 3D masks preserve incoming prompts, LoRAs, placement transforms and camera settings. Position before/after this node gives the same result. Later mask producers overwrite earlier masks for their slot.
- Deleting a person clears a mask previously owned by this 3D node only when that same mask is still present upstream. It does not erase a later replacement mask. Deleting from a scene also leaves the corresponding prompt setting intact; disable that prompt if you want fewer characters.
- The first version is local to the MultiCharacter extension. It does not install a separate editor in the NovelAI Request extension.

## References and build

Interaction design was studied from [Online 3D OpenPose Editor](https://github.com/ZhUyU1997/open-pose-editor) (MIT, inspected revision `8e659f1f1995715621ac3f50d9c34d55faf5296d`) and its [ComfyUI wrapper](https://github.com/hinablue/ComfyUI_3dPoseEditor) (MIT, inspected revision `582c5b1410d5bd5a91465f05796f4e99a690cc52`). Their external mannequin and capture dependencies were not imported. RS scene format, rasterizer and building-pipe integration are implemented here.

The native human asset is derived from the adult LOD1 MHR data bundled by [toyxyz/ComfyUI_toyxyz_test_nodes](https://github.com/toyxyz/ComfyUI_toyxyz_test_nodes), inspected revision `8291d9b65d56d65be55ee0f31df073d42b7d0eb6`. It retains native bind transforms and skinning; sparse SAM facial landmark mapping is excluded. MHR is Apache-2.0, with license and attribution in `web/pose3d/MHR-LICENSE.txt` and `MHR-NOTICE.txt`. The standalone gzip asset is about 1.1 MiB and needs no new Python dependencies.

[Three.js](https://github.com/mrdoob/three.js) 0.170.0 supplies the WebGL renderer, OrbitControls and TransformControls under MIT. Its license is distributed in `web/pose3d/THREE-LICENSE.txt`. Rebuild the checked-in offline bundle with `cd tools/pose3d && npm ci && npm run build`. Python has no new dependencies.

Tests: `RS_MC_TEST_COMFYUI=/path/to/ComfyUI PYTHONPATH=/path/to/ComfyUI python -m unittest discover -s tests -q`, then `node --test tests/*_ui.cjs` with the same Python environment on PATH. An optional real-browser regression is in `tools/pose3d/test-editor.mjs`; it needs Playwright and a separate running ComfyUI at port 8189 (or `RS_COMFY_URL`), with only this candidate enabled. Set `RS_CHROMIUM` when using an existing Chromium executable. It exercises joint controls, actual translation/rotation-gizmo dragging, camera orbit, IDs, undo/redo, scene files, workflow restore and editor network isolation.


## Krea2 Turbo and MOSS pose adapters (experimental)

Use the same **3D building pipe** above. The sampler selects Krea2 or MOSS automatically; no separate scene-JSON adapter is needed. Keep editor and sampler aspect ratios equal. Start with strength 1 and the full interval. These are experimental controls, not reliability presets.

Krea2 Turbo renders a COCO-body OpenPose guide from the joints, encodes it through the matching Krea2 VL text encoder/VAE and applies the trained pose LoRA. Its reference K/V are computed once per generation and released when sampling ends, including errors. The guide is a trained adapter input, not just body-name prompting. Hands and face landmarks are not synthesized.

MOSS renders flat per-person colors and depth using the same camera and depth buffer as the masks, then applies the trained color/depth LoRA and its expanded input embedder. The recommended MOSS path is native JSON captions plus trained color/depth control. New samplers default to `layout_method=auto`: an active MOSS 3D pose adapter selects `moss_native`; other paths select `regional`. Explicit `regional`/`moss_native` choices in existing workflows and restored image settings are respected. The execution report and saved generation settings record the effective layout. Native mode converts character masks into enclosing boxes; regional mode retains silhouette masks. Disabling the pose node's strength returns the base MODEL path. Start/end ranges control the map conditioning; MOSS's trained input embedder/LoRA remain installed over the full sampling interval.

First actual use downloads a revision-pinned, SHA256-verified adapter into `models/loras/rs_reference/krea_pose/` or `models/loras/rs_reference/moss_pose/`, with node progress. Importing the extension and strength 0 do not download weights. Model weights and usage terms remain upstream's. Sources: [Krea2 pose weights](https://huggingface.co/thedeoxen/Krea-2-pose-controlnet), [Ostris Edit](https://github.com/ostris/ComfyUI-Krea2-Ostris-Edit), [MOSS color/depth weights](https://huggingface.co/darask0/MOSS-Image-color-depth-control).

Use the **standard RS sampler at full resolution**. To keep image references with 3D character masks, set `pose_control=masks_only` and use `regional` layout. Use the default `reference_frame` setting on each Image Reference node to select the Krea2 or MOSS reference backend. To use learned pose guidance, disable the image references. The tested checkpoints are Krea2 Turbo FP8 and MOSS SFT BF16. Other attention replacements and mismatched model families are rejected. These adapters guide the scene globally, while numbered character prompts and masks place each character. Exact identity, joints, hand contact and subject count can fail, particularly with style LoRAs.

[3D workflows](../examples/pose3d/README.md) · [Krea2/MOSS generation evidence](validation/pose3d-krea-moss-validation.md).

If required reference/download dependencies are absent, install the existing `requirements-reference.txt` in the ComfyUI Python environment. Adapter weights total about 229 MB for Krea2 and 313 MB for MOSS, downloaded separately.

## Import another image while editing

Drop an image onto the 3D viewport or its image panel. In a one-person scene the image also updates the camera and canvas ratio; in a group scene only the selected person is replaced and the existing composition stays fixed. The result is applied to the node automatically. Subsequent manual edits still use **Apply to node**. If the scene changes during inference, the result is rejected to preserve those edits.
Image fitting uses the Adult rig. Changing the body type afterward clears the source-image crop for that person.

The panel displays queue/download/estimation state. The first estimate downloads SAM 3D Body (2.83 GB) into the local detection-model directory; a compatible ComfyUI core with `SAM3DBody_Loader` and `SAM3DBody_Predict` is required. Its weights use the separate [SAM License](https://github.com/facebookresearch/sam-3d-body/blob/main/LICENSE). Images are processed on the local ComfyUI server. Use one person or a crop: hidden depth and joints are estimated, and body parts outside the original image frame are clipped from output.

## Scene presets and random selection

[English](pose3d-presets.md) · [한국어](pose3d-presets.ko.md) · [日本語](pose3d-presets.ja.md) · [简体中文](pose3d-presets.zh-CN.md) · [繁體中文](pose3d-presets.zh-TW.md)

The node ships with **800 scene presets**, 400 rated G and 400 rated S.
Each rating has 150 one-person, 150 two-person and 100 three-person scenes.
Each scene contains mannequin poses, placement, a camera and action tags.

Open the **3D pose** tab in RS Workspace or the **RS 3D Pose Masks** node.
Enable **Random scene**, then choose the person count, rating and optional body
types. Match the person count to the active character prompts. The default
scene seed (`-1`) draws a scene on each run. Set a nonnegative scene seed to
repeat the selection with the same filters and installed catalogues. The regular
and progressive RS samplers add the selected action tags to the shared prompt.
To choose a particular pose and edit it, open the 3D editor, select a scene
under **Scene presets**, click **Load preset**, then **Apply to node**.

### Import a folder of images

Place your PNG, JPEG or WebP images in one subfolder of `ComfyUI/input`.
From the ComfyUI directory, run this command using your ComfyUI Python environment.

```sh
python custom_nodes/ComfyUI_RS_MultiCharacter_Sampler/tools/pose3d/import-image-folder.py my-poses --rating Q
```

Install the [RT-DETR v4 FP16 person detector](https://huggingface.co/Comfy-Org/RT-DETR/blob/main/diffusion_models/rt_detr_v4-x-hgnet_fp16.safetensors)
in `ComfyUI/models/diffusion_models`. The first use retrieves the same SAM 3D Body
weights (2.83 GB) as **Image → 3D**. A compatible ComfyUI core must support both models.
The script detects one to three people per image, numbers their boxes from left
to right, then fits the bodies to a shared camera. It adds the scenes to
`ComfyUI/models/rs_pose3d/scene-presets.json`. The assigned rating applies to the
whole folder. The catalogue stores mannequin geometry and camera values.
The source images and filenames stay on the local machine.

Click **Refresh library** in the 3D editor to see the new presets. Check their
body positions and occluded joints in the viewport. The script reports
unreadable images, unsupported person counts and unusable estimates in the
terminal. Add `--people 2` when every source should contain two people, so a
missed detection skips the image. You can lower `--threshold` and review the
results if partially occluded people are missed. Use **Preset** body types
and match the source aspect ratio in random generation to preserve the framing.

**한국어:** `ComfyUI/input/my-poses`에 이미지를 넣고 위 명령을 실행하세요.
이미지별로 1~3인 장면을 추출해 왼쪽부터 인물 번호를 붙이고, 지정한 등급으로
개인 목록에 추가합니다. **라이브러리 새로고침** 후 장면과 가려진 관절을 확인하세요.
`--rating`으로 폴더 전체 등급을 지정합니다. 2인 전용 폴더는 `--people 2`를 붙이면
감지 인원이 2명이 아닌 이미지를 건너뜁니다.

### Add your own Q/E scenes by hand

Create a version 2 mannequin scene with one to three people and click **Save
scene** in the editor. In `ComfyUI/models/rs_pose3d/scene-presets.json`, add an
entry under `scenes` with a unique `id`, a display `name`, a `rating` (`Q` or
`E`), and the entire exported JSON object in `scene`. If the catalogue is new,
set its `schema` to `rs.pose-scene-library.v1`. Click **Refresh library** to see
the added scene. The loader reads personal scenes alongside the bundled G/S
catalogue and prefers the personal scene if an ID is shared. **All** draws from
the installed ratings. See the [bundled JSON format](../presets/pose3d/scene-presets.json).

**한국어:** G·S 각 400개를 기본 제공합니다. **3D 포즈 → 랜덤 장면**에서
인원수·등급·체형을 고르면 생성할 때 포즈와 카메라를 함께 뽑고, 동작 태그를
전역 프롬프트에 더합니다. 장면 시드를 고정하면 같은 장면을 다시 쓸 수 있습니다.
Q·E도 쓰려면 편집기에서 직접 장면을 만들고 **장면 저장**을 누르세요.
`ComfyUI/models/rs_pose3d/scene-presets.json`의 `scenes` 배열에 고유한 `id`,
표시할 `name`, `rating`(`Q` 또는 `E`), 저장한 JSON 전체를 담은 `scene`을 추가한 후
**라이브러리 새로고침**을 누르면 됩니다. 새 파일의 `schema` 값은
`rs.pose-scene-library.v1`입니다.

## Local individual poses

The editor reads `library.json` from `ComfyUI/models/rs_pose3d` and any configured
`rs_pose3d` model directories. Use **Refresh library** after adding a catalogue.
Choose a pose and **Set pose**, **Random selected** to change only the selected
person, or **Random each person** to choose independently for everyone. Horizontal
placement and prompt numbers stay fixed; the new pose is grounded automatically.
Random selection is an editor action, not a change on every sampling run. Save
the scene or workflow to keep the chosen result. Click **Apply to node** after editing.

The local conversion helper `tools/pose3d/import-library.py` accepts a downloaded
positional sample JSON and a destination directory. Keep the source revision and
its license beside your local catalogue. An empty individual-pose library still
allows manual posing, image import and the built-in scene presets.

**한국어 — 빠른 사용법:** 3D 포즈 노드의 **이미지 → 3D**에 한 명이 나온 이미지를
넣으면 추정 후 편집기가 자동으로 열립니다. 관절을 클릭한 뒤 회전 고리를 드래그해
수정하고 **노드에 적용**을 누르세요. 반신은 화면 안에 나온 부분만 출력합니다.
포즈 라이브러리가 설치돼 있으면 **선택 인물 랜덤** 또는 **각 인물 랜덤**으로
새 자세를 고를 수 있습니다. 랜덤 결과는 현재 장면에 저장되며 생성 때마다 바뀌지 않습니다.
