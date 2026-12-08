# 3D 장면 프리셋과 이미지 폴더 가져오기

[English](pose3d-presets.md) · **한국어** · [日本語](pose3d-presets.ja.md) · [简体中文](pose3d-presets.zh-CN.md) · [繁體中文](pose3d-presets.zh-TW.md)

RS MultiCharacter Sampler 1.1.29에는 G·S 등급 각 400개, 총 **800개 장면**이 들어 있습니다. 1~3인의 포즈와 배치, 카메라를 한 번에 불러와 편집할 수 있습니다. Q·E 등급은 개인 라이브러리에 추가해서 사용합니다.

## 원하는 장면 고르기

1. **RS Workspace** 왼쪽 **제어 · Controls**에서 **3D 포즈**를 켭니다. **3D 포즈** 탭에서 **3D 편집기 열기**를 누릅니다.
2. **장면 프리셋**에서 **인원수**와 **등급**, 원하는 장면을 고른 뒤 **프리셋 불러오기**를 누릅니다. 필요한 경우 인물이나 카메라를 수정하고 **노드에 적용**을 눌러 장면을 고정합니다.
3. 활성화한 캐릭터 프롬프트를 장면 속 인물 번호와 맞춥니다. **생성 / 보정**에서 출력 비율을 정합니다. 노드 그래프에서는 편집기 캔버스와 샘플러의 가로세로 비율을 맞춥니다.

노드 그래프에서는 **RS 3D 포즈 마스크 (시험판)**의 `building_pipe`를 **RS 최종 캐릭터 파이프** 앞에 연결합니다. 어댑터 다운로드 없이 배치부터 보려면 `pose_control=masks_only`, 지원 모델에서 포즈 어댑터까지 쓰려면 `auto`를 고릅니다. [노드 연결과 포즈 어댑터](pose3d.md#experimental-pose-adapter-path)

## 생성할 때마다 랜덤으로 뽑기

1. **3D 포즈** 탭이나 노드에서 **랜덤 장면 사용**을 켭니다. 두 캐릭터로 처음 시험한다면 **인원수**는 **2인**, **장면 등급**은 **G**를 고릅니다.
2. 인물별 체형을 고릅니다. **프리셋 그대로**를 두면 저장된 체형을 쓰고, **전체 등급**을 고르면 인원수가 맞는 개인 Q·E 장면도 추첨에 들어갑니다.
3. Workspace의 **세부 설정 · Advanced** 또는 노드에서 **장면 시드**를 `-1`로 두면 큐를 실행할 때마다 다시 뽑습니다. `42`처럼 0 이상을 지정하면 같은 조건·라이브러리·캔버스 크기에서 같은 장면을 고릅니다.

일반 RS 샘플러와 프로그레시브 RS 샘플러는 뽑힌 장면에 동작 태그가 있으면 전역 프롬프트에 더합니다. 편집기에서 고정 장면을 **노드에 적용**하면 랜덤이 꺼집니다.

## 내 이미지 폴더 가져오기

1. 네이티브 RT-DETR과 SAM 3D Body를 지원하는 ComfyUI를 사용합니다. `rt_detr_v4-x-hgnet_fp16.safetensors`를 `ComfyUI/models/diffusion_models/`에 넣습니다. SAM 3D Body 가중치가 없으면 첫 가져오기에서 약 **2.83 GB**를 받습니다. `huggingface-hub`가 필요하다는 메시지가 뜨면 ComfyUI의 Python 환경에 참조 기능 의존성을 설치하세요. [RT-DETR 가중치](https://huggingface.co/Comfy-Org/RT-DETR/blob/main/diffusion_models/rt_detr_v4-x-hgnet_fp16.safetensors) · [참조 기능 의존성](../requirements-reference.txt) · [SAM 라이선스](../SAM-3D-BODY-LICENSE)
2. PNG·JPEG·WebP 정지 이미지를 `ComfyUI/input/my-poses/`에 바로 넣습니다. **ComfyUI** 폴더에서 터미널을 열고 ComfyUI가 쓰는 Python으로 실행합니다. Windows Portable은 `python` 대신 `..\python_embeded\python.exe`를 쓰세요. 설치한 커스텀 노드 폴더 이름이 다르면 명령의 경로도 맞춰 주세요.

   ```sh
   python custom_nodes/ComfyUI_RS_MultiCharacter_Sampler/tools/pose3d/import-image-folder.py my-poses --rating Q --people 2
   ```

3. 터미널에 추가된 장면 수가 나오면 **3D 편집기 → 로컬 포즈 라이브러리 → 라이브러리 새로고침**을 누릅니다. **장면 프리셋**에서 **2**와 **Q (사용자 추가)**를 고른 뒤 **Imported pose …** 항목을 불러옵니다. 가려진 관절과 화면 구도를 확인하고 적용하세요. 가져온 장면은 같은 인원수·등급의 랜덤 후보에도 들어갑니다.

`--rating`은 폴더 전체에 `G`·`S`·`Q`·`E` 중 한 등급을 지정합니다. `--people 2`를 붙이면 두 명으로 감지된 이미지만 쓰고, 빼면 1~3명을 받습니다. 인물 번호는 왼쪽부터 붙고, 건너뛴 파일은 터미널에 표시됩니다.

이미지는 로컬에서 처리합니다. `ComfyUI/models/rs_pose3d/scene-presets.json`에는 재구성한 인물과 공통 카메라를 기록하며 원본 이미지와 파일명은 포함하지 않습니다. 가져온 장면을 랜덤으로 쓸 때 구도를 살리려면 체형을 **프리셋 그대로**로 두고 원본과 화면 비율을 맞추세요. 워크플로에 쓸 장면에 동작 태그를 붙이려면 **전역 프롬프트에 더할 동작 태그**를 입력하고 **노드에 적용**을 누릅니다.
