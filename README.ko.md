# RS MultiCharacter Sampler

ComfyUI에서 캐릭터별 프롬프트·LoRA·영역을 지정해 샘플러 하나로 생성합니다. 좌표·박스·마스크·3D 씬으로 각 캐릭터의 위치를 유도할 수 있습니다.

[English](README.md) · [日本語](README.ja.md) · [문서 모음](docs/README.md) · [변경 기록](CHANGELOG.md) · [릴리스](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases) · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md) · [Thanks to everyone using my code](#thanks-to-everyone-using-my-code)

**[1.5.5](docs/releases/release-1.5.5.md)** GGUF·FP8 지역 LoRA 적용 오류 수정 · FLUX.3 텍스트 캐시와 참조 이미지 호환 · CUDA 스트림 및 메모리 처리 개선

**[1.5.4](docs/releases/release-1.5.4.md)** YOLO 검출 모델(`.pt`·`.pth`) 로드 전 정적 검사 · 카탈로그 파일 SHA-256 검증

**[1.5.3](docs/releases/release-1.5.3.md)** SnapRef MOSS v4.1 · 인물·화풍 강도 독립 조절 · [SnapRef 이미지 비교와 사용법](docs/snapref-mix.md)

[워크플로 모음](examples/README.md) · [소스 구조](src/README.md) · [실험 자료](docs/README.md#validation-reports)

<details>
<summary>이전 버전 주요 변경점 (1.1.31–1.3.0)</summary>

**[1.3.0](docs/releases/release-1.3.0.md)** 두 번째 시드의 초기 노이즈를 SLERP 또는 선형 보간으로 섞을 수 있습니다. 기본 변형 강도는 0입니다.

**[1.2.9 한글](docs/releases/release-1.2.9.md)**에서는 NVIDIA SM120과 Triton을 사용하는 환경에서 MOSS Image BF16 생성도 가속합니다. 기존 워크플로우에서 모델 부스트를 켜세요.

**[1.2.8 한글](docs/releases/release-1.2.8.md)**에서는 Anima 토큰 LoRA를 최대 10개 슬롯까지 가속합니다. 서로 다른 랭크와 SnapRef를 함께 쓸 수 있으며, 참조를 사용하지 않는 기존 워크플로우도 이미지 없이 실행됩니다.

**[1.2.7 한글](docs/releases/release-1.2.7.md)**에서는 Anima Cosmos가 CFG 공유 검증에 실패해도 두 조건을 함께 계산한 결과가 원본과 비트 단위로 일치하면 Boost를 유지합니다. INT8 Fast Stochastic 등 지원하는 LoRA 환경에서 텍스트 K/V도 다시 사용할 수 있습니다.

**[1.2.6 한글](docs/releases/release-1.2.6.md)**에서는 Comfy Kitchen INT8 어텐션을 켠 상태에서도 Anima Cosmos의 두 CFG 입력이 같으면 중복 계산을 줄일 수 있습니다. BF16 모델과 지원 대상 INT8 모델에 적용됩니다. Turbo는 CFG 1에서 이미 한쪽만 계산합니다.

**[1.2.5 한글](docs/releases/release-1.2.5.md)**부터 샘플링이 끝나면 ComfyUI 콘솔의 `[RS Anima Boost]` 한 줄에서 실제로 사용한 가속 기능과 Cosmos가 CFG 계산을 공유하지 못한 이유를 확인할 수 있습니다.

**[1.2.4 한글](docs/releases/release-1.2.4.md)**에서는 동적 VRAM과 표준 LoRA를 함께 쓸 때도 Anima Cosmos의 두 CFG 입력이 같으면 텍스트 캐시 없이 중복 계산을 줄일 수 있습니다. RTX 4070 Ti SUPER에서 양쪽 프롬프트를 비우고 1278 × 1600 원고를 채색했을 때 20스텝 샘플링 시간이 v1.2.3의 33.82초에서 18.80초로 줄었습니다.

**[1.2.3 한글](docs/releases/release-1.2.3.md)**에서는 NVIDIA Ada GPU의 BF16 Anima 연산을 최적화했습니다. RTX 4070 Ti SUPER에서 동적 VRAM과 채색 LoRA를 켜고 빈 프롬프트나 짧은 문장으로 테스트했을 때 Anima Turbo가 v1.2.2보다 4.4~5.5% 빨라졌습니다.

**[1.2.2 한글](docs/releases/release-1.2.2.md)**에서는 KSampler와 두 RS 샘플러에서 [Anima Cosmos 참조](docs/anima-cosmos.md#만화-채색-연결법)로 원고를 채색할 수 있습니다. 모델 부스트는 CFG 두 입력이 같을 때 중복 계산을 줄입니다. SnapRef, Role K/V, Reference Frame 처리도 개선했습니다.

**[1.2.1 한글](docs/releases/release-1.2.1.md)**에서 오른쪽 아래 도구 모음을 가리던 고정 버튼을 없앴습니다. 이제 **캔버스 빈 곳 우클릭 → RS 모델 작업 공간 (시험판)**으로 열 수 있습니다.

**[1.2.0 한글](docs/releases/release-1.2.0.md)**에서는 [RS 범용 압축 스트리밍](docs/compression.ko.md)을 추가했습니다. 지원하는 모델을 `.comp.safetensors`로 무손실 압축한 뒤 전용 로더로 불러옵니다. [Krea 2 INT8 예제](examples/compression/krea2-int8-2048.json)에서 본체와 텍스트 인코더, VAE를 함께 연결할 수 있습니다.

**[1.1.33 한글](docs/releases/release-1.1.33.md)**에서는 Anima에서 ComfyUI 내장 Kitchen INT8·SOL 선택 노드와 모델 부스트를 함께 쓸 수 있습니다. 부스트를 켜고 끈 결과를 비교할 수 있도록 5슬롯 전용 설정 2종을 포함해 예제 13쌍을 제공합니다.

**[1.1.32 한글](docs/releases/release-1.1.32.md)**에서는 MOSS FITQ에 일반 KSampler 부스트를 적용하고 MiniMax H3 변조 연산을 실험적으로 지원합니다. 릴리스에 FITQ 모델 4종 실측값과 예제 워크플로 7종이 있습니다. FITQ 모델을 쓰려면 [ComfyUI-FITQ](https://github.com/IHaBiS02/ComfyUI-FITQ)를 별도로 설치하세요.

**[1.1.31 한글](docs/releases/release-1.1.31.md)**에서 KSampler용 **RS 공통 모델 부스트**와 RS 샘플러용 영역 캐시를 추가했습니다. Anima에서는 [SnapRef v3](docs/image-reference.md#snapref-v3)의 2인 모드와 어댑터 자동 다운로드를 지원합니다.

</details>

## 워크플로 다운로드

- **2인 기본 예제.** 공통 장면과 캐릭터 둘의 프롬프트를 입력하고 위치를 조절합니다. [Anima 워크플로 JSON](examples/modular/two-characters-anima.json) · [설정 방법](#예제로-시작하기)
- **Anima 2B 한글 글자.** 한글과 영문을 별도 텍스트 상자에 넣습니다. 켜진 한글 상자에는 베타 팩을 쓰며, 첫 실행에서 팩을 내려받습니다. [BBox 워크플로 JSON](https://huggingface.co/raspie/RS-Anima-Korean-Text/resolve/main/RS-Anima-Korean-Text-BBox.json) · [설정 방법](docs/releases/release-1.1.17.md#한국어)
- **5인 올인원.** RS TIPO Native로 프롬프트를 구성하고, 선택한 캐릭터별 LoRA와 3D 포즈를 RS 점진적 해상도 샘플러 하나에 전달합니다. 기본 예제는 Anima 2B와 LLLite로 다섯 명이 원을 이루고 바닥 카메라를 내려다보는 장면입니다. [한국어 워크플로 JSON](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases/download/v1.1.16/RS-All-in-One-Anima-5.json) · [영문 그림 가이드·워크플로 JSON·PNG ZIP](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases/download/v1.1.16/RS-All-in-One-Anima-5-EN.zip)

5인 예제에는 Anima LLLite를 지원하는 ComfyUI, RS MultiCharacter Sampler 1.1.16, RS TIPO Native 0.2.15와 와일드카드용 Impact Pack이 필요합니다. ZIP을 풀고 `guide.html`을 열면 모델 설정과 기능별 화면을 볼 수 있습니다. [RS TIPO Native](https://github.com/raspie10032/ComfyUI_RS_TIPO_Native/releases/tag/v0.2.15) · [ComfyUI-Impact-Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack)

## 앱 화면 열기 — RS Workspace (시험판)

**1.1.0부터 기존 패키지에 포함됩니다. 별도 앱 설치는 필요 없습니다.**

1. ComfyUI-Manager에서 우클릭 메뉴를 지원하는 **RS MultiCharacter Sampler 1.2.1 이상**을 설치하거나 기존 버전을 업데이트합니다. Git 설치는 확장 폴더 안에서 `git pull --ff-only`로 업데이트합니다.
2. **ComfyUI 서버를 재시작**합니다. 평소 쓰는 ComfyUI 주소에 접속한 뒤 **Ctrl+Shift+R**로 강력 새로고침합니다. macOS는 **Cmd+Shift+R**입니다.
3. 캔버스 빈 곳을 우클릭하고 **RS 모델 작업 공간 (시험판)**을 선택합니다. 확장 명령을 지원하는 환경에서는 **편집** 메뉴에서도 열 수 있습니다.
4. 왼쪽에서 설치된 모델을 선택합니다. 모델에 맞는 로더·시작 설정·기능 경로가 연결됩니다. 캐릭터 프롬프트와 배치를 정하고 위쪽 **생성**을 누릅니다.
5. **노드 그래프**를 누르면 실제 연결된 워크플로로 돌아갑니다. 일반 워크플로에서 앱을 열면 별도 탭을 만들므로 기존 작업도 남습니다.

RS Workspace의 메뉴와 마스크 편집 도구, 상태 메시지는 ComfyUI 언어 설정에 따라 한국어, 영어, 일본어, 중국어 간체·번체로 표시됩니다.

**[전체 앱 사용 가이드](docs/app-workspace.ko.md)** — 와일드카드, 마스크 그리기·이동·크기, 3D 포즈, 카메라, 참조, LoRA, 얼굴 보정, 저장·복원을 순서대로 설명합니다. 기본 모델은 별도로 준비해야 하며, 누락 파일·지원하지 않는 조합은 생성 전에 안내합니다.

**프롬프트 자동완성:** 소규모 오프라인 기본 태그·로컬 와일드카드 후보를 제공합니다. Custom Scripts AutoCompleter·Autocomplete-Plus·Autocomplete++가 활성화돼 있으면 기존 노드 입력창을 앱에서도 재사용해 그쪽 기능을 우선합니다. [사용법](docs/app-workspace.ko.md#프롬프트-자동완성).

**메뉴 항목이 보이지 않나요?** 설치 버전 → 서버 재시작 → 브라우저 강력 새로고침 → ComfyUI 확장 설정의 활성화 여부를 확인하세요. 같은 확장은 한 곳에만 설치합니다. [자세한 해결 방법](docs/app-workspace.ko.md#11-막혔을-때).

## 주요 기능

![LoRA 없이 생성한 Anima 2인 예제](https://raw.githubusercontent.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/ff28f9dd1fd746fc9f1dcac9ace6b7b75d4252cc/examples/two-characters-result.png)

**샘플링.** ComfyUI의 샘플러와 스케줄러를 사용합니다. 점진적 해상도 노드에서 `start_scale`을 1.0보다 낮추면 작은 해상도에서 시작해 샘플링 중 Lanczos로 확대합니다. 시작 배율을 낮추면 시간을 줄일 수 있고 디테일이나 구도가 달라질 수 있습니다. [점진적 해상도 사용법](docs/progressive-resolution.md)

**카메라 시점:** [RS 통합 카메라 컨트롤](docs/camera-control.md)에서 병합 LoRA 단독 적용, 42방위 카메라와 LoRA, 시점 태그 생성 중 하나를 선택합니다. 노드 안에서 방향·높이·거리·랜덤 구도를 조절하고, 영역의 확대·축소·회전·평면 원근 변형을 선택합니다. 실제 3D 자세 재현은 모델에 따라 달라집니다.

**카메라 참고 출처:** [Anima 카메라 태그 도우미](https://arca.live/b/aiart/179423561) / `ComfyUI-KR-Camera-Control` (원본 표기: `ComfyUI_bsk_UI` / 灰暗x). [참고 범위·출처 안내](THIRD_PARTY_NOTICES.md#camera-control-references).

Krea 2 캐릭터 LoRA의 토큰 라우팅 방식을 공유해 주신 **Larve_X**님과 SnapRef Moss PRE1을 공개해 주신 **Thomas_Shelby**님께 감사드립니다. [Krea 2 원문](https://arca.live/b/aiart/190906450) · [SnapRef Moss 원문](https://arca.live/b/aiart/190909611)

**3D 배치와 자세 유도(실험).** 캐릭터 파이프의 **최종 캐릭터 파이프** 앞에 **3D 포즈 마스크**를 연결합니다. 3D 편집기의 인물 실루엣이 번호별 영역으로 들어갑니다. `pose_control=auto`에서는 Anima 2B(LLLite), Krea 2 Turbo(관절 키포인트), MOSS-Image SFT(인물별 색상·깊이)에 맞는 자세 어댑터도 적용할 수 있습니다. `masks_only`를 선택하거나 Anima 2.9B·SDXL처럼 대응 어댑터가 없는 모델을 쓰면 실루엣을 배치 영역으로 사용합니다. [3D 포즈 연결법과 제약](docs/pose3d.md#experimental-pose-adapter-path)

**이미지 → 3D(실험).** 3D 포즈 노드에 한 명이 나온 이미지를 끌어다 놓으면 자세를 추정해 편집기를 엽니다. 그룹 편집기에서는 선택 인물만 교체합니다. 최초 사용 시 SAM 3D Body(2.83GB, 별도 SAM License)를 받습니다. [이미지에서 자세 가져오기](docs/pose3d.md#import-another-image-while-editing)

- 공통 장면과 캐릭터별 문장을 분리하고, **캐릭터·글자 합계 최대 10영역**을 설정합니다.
- 캐릭터별 LoRA를 선택하고 좌표·박스·외부 마스크·번호별 마스크 그리기로 배치합니다.
- 컬러 OpenPose PNG·JSON·`POSE_KEYPOINT`에서 편집 가능한 인물 마스크를 만듭니다.
- 원래 캐릭터 프롬프트와 해당 LoRA로 감지된 인물을 부분 보정합니다.
- PNG/WebP에 생성 정보를 저장하고 이미지 로더로 복원합니다.

좌표와 마스크는 프롬프트를 적용할 영역을 유도합니다. 정확한 인원수·정체성·자세·철자는 모델에 따라 달라집니다. [캐릭터 이미지 참조](docs/image-reference.md)도 **실험적으로 지원하지만 권장하지 않습니다.** 맞는 캐릭터 LoRA가 있다면 우선 사용하세요.

**Anima 이미지 참조 (실험 기능).** 번호별 **이미지 참조** 노드에서 SnapRef, Reference Frame v2, Role Ref KV v2·v3를 고를 수 있습니다. 모두 2B·2.9B를 지원합니다. 2B에서는 SnapRef와 Reference Frame v2를 3D 포즈 LLLite와 함께 쓸 수 있습니다. [사용법과 지원 범위](docs/image-reference.md#anima-reference-methods)

**[Anima Cosmos 참조](docs/anima-cosmos.md#만화-채색-연결법)**로 만화 한 페이지를 채색할 수 있습니다. RS 기본·점진 해상도 샘플러는 VAE Encode 출력을 `cosmos_reference`에 바로 연결하세요. KSampler는 **RS Anima Cosmos Reference**를 사용합니다. 두 예제 모두 외부 Cosmos 노드 없이 모델 부스트를 사용합니다.

**[SnapRef v3](docs/image-reference.md#snapref-v3)**를 쓰려면 샘플러에서 `v3`(BF16) 또는 `v3_fp8`을 선택하세요. 선택한 파일은 첫 사용 시 자동으로 받습니다. `auto`는 번호별 참조에 v2a, 공통 그림체에 v2s PRE1을 유지하며 **2인 모드**를 켜면 v3 BF16을 사용합니다.

## 설치와 업데이트

ComfyUI-Manager에서 **RS MultiCharacter Sampler**를 검색하거나 [Comfy Registry](https://registry.comfy.org/publishers/raspie10032/nodes/comfyui-rs-multicharacter-sampler)에서 설치하세요. 패키지 ID는 `comfyui-rs-multicharacter-sampler`입니다.

Git 설치는 **`ComfyUI/custom_nodes` 안에서** 실행합니다.

```sh
git clone https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler.git
```

Manager로 업데이트하거나 기존 Git 설치 폴더에서 `git pull --ff-only`를 실행하세요. 설치·업데이트 후 **ComfyUI를 재시작하고 브라우저를 새로고침**합니다. 같은 확장을 중복 설치하지 마세요.

Python **3.11 이상**과 Torch·NumPy·Pillow가 필요합니다. ComfyUI 자체가 선택한 모델을 지원해야 하며, 확산 모델·맞는 텍스트 인코더·VAE는 직접 준비합니다. Load CLIP에 `krea2`나 `moss_image`가 없으면 코어와 Python 환경부터 업데이트하세요. [호환성·시험 버전](docs/compatibility.md)

선택 기능은 추가 설치가 필요합니다.

| 기능 | 준비 |
| --- | --- |
| 로컬 디테일러 | Manager에서 **ComfyUI-Impact-Pack**·**ComfyUI-Impact-Subpack**을 설치하고 ComfyUI의 Python으로 `requirements-detailer.txt`를 설치합니다. SAM은 선택 사항입니다. 선택한 감지·태거 카탈로그 모델이 없으면 실행할 때 내려받습니다. |
| 이미지 참조 · 실험적 | Anima는 참조 프레임, Krea 2는 Identity Edit v2, FLUX는 네이티브 참조를 사용합니다(FLUX.1은 Kontext 필요). MOSS-Image Base는 SnapRef Moss PRE1도 사용할 수 있습니다. ComfyUI의 Python으로 `requirements-reference.txt`를 설치합니다. 활성 참조로 생성할 때 추가 모델을 받을 수 있으며 OFF·강도 0에서는 읽지 않습니다. [방식과 한계](docs/image-reference.md) |

## 예제로 시작하기

[역할별 Anima 2인 워크플로](examples/modular/two-characters-anima.json)를 불러오거나 아래 표에서 모델에 맞는 예제를 고르세요. UI에서는 일반 JSON을 사용하며 `-api.json` 파일은 API용입니다. [워크플로 원본 PNG](https://raw.githubusercontent.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/ff28f9dd1fd746fc9f1dcac9ace6b7b75d4252cc/examples/two-characters-workflow.png)를 캔버스로 끌어다 놓아도 됩니다.

1. 로더에서 설치된 **MODEL·CLIP·VAE**를 선택합니다. Anima 예제의 Load CLIP 타입은 `stable_diffusion`입니다.
2. STRING 문장 노드를 **RS 캐릭터 프롬프트**의 번호별 입력에 연결하고 각자의 외형·행동을 씁니다. 샘플러의 공통 프롬프트에는 전체 인원·장면·화풍을, 공통 네거티브에는 제외할 내용을 적습니다.
3. **RS 캐릭터 위치**에서 배치합니다. X/Y는 0~1, 왼쪽 위는 `(0, 0)`입니다. 프롬프트·LoRA·위치의 같은 번호가 같은 캐릭터입니다.
4. 조립 노드를 **RS 최종 캐릭터 파이프**로 마무리하고 `character_pipe` 출력을 **RS MultiCharacter Sampler**에 연결합니다. LoRA·위치는 생략할 수 있고 역할 노드의 연결 순서는 자유입니다.
5. **모델 계열 프리셋 → 프리셋 적용**을 누르고 해상도와 모델별 설정을 확인한 뒤 실행합니다. 프리셋은 샘플링·영역 설정을 복사합니다. 모델·LoRA·문장·배치·해상도·시드는 별도로 선택하세요.

자동 저장은 `output/RS_MultiCharacter/`에 PNG·무손실 WebP·손실 WebP로 생성 정보를 기록합니다. 편집용 워크플로까지 이미지에 넣으려면 ComfyUI 기본 **Save Image**를 사용하세요.

[역할별 입력 사용법](docs/modular-characters.md) · [프리셋 설정값](docs/model-presets.md) · [Anima 샘플러·스케줄러 비교](docs/sampler-combinations.md)

## 지원 모델과 예제

**RS NAI 상호 호환:** 양쪽 확장을 업데이트하면 캐릭터·컨텍스트 파이프, 감지 모델 통합 로더, 태거를 서로 연결할 수 있습니다. 프롬프트·좌표를 공유하고 로컬 마스크·LoRA와 양쪽 생성 설정은 왕복할 때 보존합니다. [동작과 제한](docs/shared-nai-context.md).

아래 값은 예제의 시작 설정입니다. 모델과 장면 전체에 통하는 품질 보장값은 아니며 FLUX는 변형별 워크플로를 사용하세요.

| 모델 계열 | 워크플로 | 시작 설정·범위 |
| --- | --- | --- |
| **Anima** | [2인 예제](examples/modular/two-characters-anima.json) | 기본 예제. 맞는 인코더와 Qwen Image VAE를 연결합니다. 기본 샘플러는 Euler ancestral / SGM uniform입니다. |
| **SDXL / Illustrious** | [2인 예제](examples/basic/two-characters-sdxl.json) · [캐릭터 LoRA](examples/character-lora/illustrious.json) | Load Checkpoint에서 MODEL·CLIP·VAE를 받습니다. 기본 예제는 30스텝·CFG 5.5·Euler ancestral / normal입니다. [시험한 파생 모델과 한계](docs/validation/sdxl-validation.md) |
| **FLUX.1 / 2 / 3** | [모델별 예제](examples/flux) | Dev·Schnell·Klein 변형을 포함합니다. [시험 조합과 검증](docs/validation/flux-validation.md) |
| **Krea 2 Turbo** | [2인 예제](examples/basic/two-characters-krea2.json) · [캐릭터 LoRA](examples/character-lora/krea2.json) | 8스텝·CFG 1·Euler / simple. Qwen3-VL 4B(`krea2`) + Qwen Image VAE. CFG 1에서는 공통 네거티브가 적용되지 않습니다. |
| **MOSS-Image SFT** | [기본](examples/basic/two-characters-moss.json) · [8스텝 LoRA](examples/moss-8step/two-cfg3.json) | 기본은 50스텝·CFG 3·Euler / simple. Qwen3.5 9B(`moss_image`) + Flux2 VAE. [8스텝 설정](docs/moss-8step.md)은 별도 가속 LoRA가 필요합니다. |
| **SD1.5 · 실험적·불안정** | [2인 예제](examples/basic/two-characters-sd15.json) | 실행은 확인했으나 인원수·외형 분리가 불안정합니다. [시험과 한계](docs/validation/sd15-validation.md) |

Krea 2·MOSS의 영역 생성은 실험 지원입니다. MOSS는 일반 ComfyUI CFG를 쓰며 공식 파이프라인의 네거티브 분기 22번 레이어 생략을 적용하지 않습니다. [모델 파일·시험 범위](docs/validation/krea-moss-validation.md)

## 캐릭터 LoRA와 어댑터

**RS 캐릭터 LoRA**에서 번호별 파일·모델 강도·CLIP 강도를 선택합니다. 샘플러 앞의 일반 ComfyUI LoRA 로더는 전체 모델에 적용됩니다. 체크포인트와 어댑터의 모델 구조·차원이 맞아야 합니다.

- **정밀 적용**이 기본입니다. LoRA 설정별 예측을 독립 계산하고 지원되는 경우 작은 행렬 최적화를 사용합니다.
- **일반 적용**은 지원되는 Anima·SDXL 선형 LoRA의 레이어 계산을 공유하고 고정 영역 가중치를 사용합니다.
- **토큰 적용**은 레이어 계산을 공유하고, RS 영역 안에서 캐릭터 문장에 대한 어텐션에 따라 이미지 토큰별 LoRA 강도를 조절합니다. Krea 2·Anima·MOSS·SDXL과 FLUX의 호환 선형 레이어에 적용됩니다. 토큰 적용을 쓸 수 없고 선택한 이미지 참조 방식에서 정밀 적용이 가능하면 정밀로 전환하고 생성 정보에 이유를 표시합니다. 모드에 따라 인물 디테일과 구도가 달라질 수 있습니다.
- **LoRA·LoCon/Tucker·DoRA·LoHa/DoHa·LoKr/DoKr·GLoRA·OFT/BOFT·IA³·차원이 맞는 diff/set 패치**를 지원합니다. MOSS INT8·FP8의 Q/K/V 부분 적용 LoRA도 처리합니다. 복잡한 형식은 시간과 임시 메모리를 더 쓸 수 있습니다.

**GGUF:** 별도로 설치한 **ComfyUI-GGUF** 로더의 MODEL을 연결합니다. 압축 가중치를 유지하면서 캐릭터 LoRA를 적용합니다. FLUX에서 일반을 선택하면 정밀로 전환합니다. [설치 방법과 검증 범위](docs/gguf-compatibility.md)

**네이티브 양자화:** 지원 모델 계열의 FP8·INT8 압축 가중치를 유지하면서 연결한 로더의 연산으로 캐릭터별 LoRA를 적용합니다. 사용 가능한 커널과 화질은 양자화 배포본·ComfyUI·GPU에 따라 달라집니다. [형식·검증 범위·제약](docs/quantization-compatibility.md)

**T-LoRA·GLoKr·그 밖의 사용자 정의 텐서·레이어 크기를 바꾸는 패치는 이번 어댑터 경로의 지원 범위 밖입니다.** 모델·CLIP 제한과 수치 검증은 [어댑터 형식 안내](docs/adapter-formats.md)를 참고하세요. [LoRA 사용법](docs/regional-lora.md) · [모드 비교](docs/validation/shared-lora-experiment.md) · [캐릭터 LoRA 시험 조합](docs/validation/character-lora-matrix-20261021.md)

## 모델 부스트

블랙웰용 FlashAttention 2 커널 패치 글을 보고 RS에서도 출력 비트를 유지하며 생성 시간을 줄일 수 있는지 실험했습니다. 계기를 만들어주신 원글 작성자께 감사드립니다. [원글](https://arca.live/b/hypernetworks/190995511)

**RS 공통 모델 부스트**(RS Universal Model Boost)는 모델에서 사용할 수 있는 공통 최적화와 모델별 전용 커널을 함께 선택합니다. 사용하는 샘플러에 맞춰 한 가지 방법으로 켭니다.

[Anima 일반 KSampler 예제](examples/boost/universal-boost-ksampler-anima.json) · [API JSON](examples/boost/universal-boost-ksampler-anima-api.json)

| 모델 | 워크플로 | API | 스텝 | CFG |
|---|---|---|---:|---:|
| FLUX.2 Klein 4B | [JSON](examples/boost/universal-boost-ksampler-flux2-klein-4b.json) | [JSON](examples/boost/universal-boost-ksampler-flux2-klein-4b-api.json) | 4 | 1 |
| FLUX.3 Klein | [JSON](examples/boost/universal-boost-ksampler-flux3-klein.json) | [JSON](examples/boost/universal-boost-ksampler-flux3-klein-api.json) | 16 | 1 |
| MOSS Image Base INT8 | [JSON](examples/boost/universal-boost-ksampler-moss-image-base-int8.json) | [JSON](examples/boost/universal-boost-ksampler-moss-image-base-int8-api.json) | 50 | 3 |
| Krea 2 Genesis V2 | [JSON](examples/boost/universal-boost-ksampler-krea2-genesis-v2.json) | [JSON](examples/boost/universal-boost-ksampler-krea2-genesis-v2-api.json) | 8 | 1 |

위 네 예제는 1024×1024와 Euler/simple을 사용합니다. 일반 KSampler에서는 공통 프롬프트 한 개를 사용합니다. 캐릭터별 영역을 지정하려면 RS 샘플러를 사용하세요. 설치한 모델과 파일명이 다르면 로더에서 다시 선택하세요.

Anima 예제는 Anima 2B, 768×768, 10스텝, CFG 4, Euler와 `simple` 스케줄러를 사용합니다. 파일 이름이 다르면 각 로더에서 설치한 모델·텍스트 인코더·VAE를 선택하세요. 기존 워크플로에서 비교할 때는 스케줄러를 유지하고 한 번 예열한 뒤 양쪽을 실행하세요. 모델 로딩 전후에 CPU와 GPU에서 계산한 노이즈 강도(σ)의 반올림이 달라지는 경우가 있습니다.

- **RS 멀티캐릭터 샘플러·프로그레시브 샘플러** — 샘플러 또는 RS Workspace → 생성 설정에서 **모델 부스트**를 켭니다. 기본값은 **Standard**이며 기존 워크플로를 위해 입력 이름은 `anima_boost`로 유지합니다.
- **KSampler** — **체크포인트 또는 확산 모델 로더 → RS 공통 모델 부스트 → KSampler** 순서로 `MODEL`을 연결합니다. 기존 **RS 모델 부스트**(RS Model Boost) 노드도 같은 코드를 사용합니다. 이 노드를 연결해도 일반 KSampler에 RS 캐릭터 영역이 추가되지는 않습니다.

**Standard**와 비교할 때는 부스트 노드를 거치기 전의 같은 `MODEL`을 연결하고 RS 샘플러의 부스트를 끕니다. 스위치를 꺼도 앞단에서 이미 적용한 패치는 남습니다. GPU·시드·샘플러·스케줄러·스텝 수·조건 입력을 고정하고, 비트 일치 여부는 VAE 디코딩 전 잠재 텐서의 바이트를 비교해 확인합니다.

### GPU 지원 범위

**PyTorch 영역 캐시**는 RS 샘플러에서 특정 GPU 명령 없이 동작합니다. CUDA 이외의 장치와 ROCm에서는 모델 부스트를 켜면 이 경로를 자동으로 선택합니다. Anima는 텍스트 마스크를, FLUX·MOSS·Krea 2는 호환되는 어텐션에서 영역 인덱스와 계산 계획을 재사용합니다. 공통 프롬프트와 배경이 같은 키와 값을 참조하면 한 번만 복사할 수 있습니다. 일반 KSampler에는 RS 영역이 없어 이 캐시가 적용되지 않습니다.

이 경로도 모델과 PyTorch가 해당 장치에서 지원하는 연산이 필요합니다. CPU에서 작은 텐서로 검사했고 전체 샘플링은 NVIDIA GPU 두 대에서 확인했습니다. AMD와 Apple GPU는 실기 미검증입니다. 진단하려면 ComfyUI를 시작하기 전에 `RS_BOOST_TORCH_ONLY=1`을 설정하세요. RS의 전용 커널을 건너뛰며 `RS_BOOST_PORTABLE=1`보다 우선합니다. `routing_audit.universal_boost`에서 `torch_regions`는 캐시 활성화, `mask_hits`·`partition_hits`·`joint_plan_hits`·`background_kv_hits`는 항목별 재사용 횟수입니다.

**Anima·MOSS·Krea 2** 내장 커널은 64비트 Linux 또는 Windows, CUDA용 PyTorch, 하드웨어 BF16을 지원하는 NVIDIA GPU(SM 8.0 이상)에서 사용할 수 있습니다. RS가 연산별로 커널을 선택합니다. 내장 커널을 쓰기 위해 Triton이나 CUDA Toolkit을 따로 설치할 필요는 없습니다.

| GPU 연산 능력 | 기본 커널 선택 방식 |
|---|---|
| SM 8.9·12.0 | GPU에 맞춰 미리 컴파일한 전용 커널(`cubin`)을 사용합니다. 일부 연산은 SM 12.0 전용입니다. |
| SM 8.6 | Anima의 AdaLN·기본 셀프 어텐션·투영에는 기존 전용 커널을 씁니다. 단계를 나눠 처리하는 셀프 어텐션과 마스크가 있는 텍스트 어텐션, MOSS·Krea 2의 지원 연산에는 PTX를 사용합니다. |
| 그 밖의 SM 8.0 이상 | NVIDIA 드라이버가 지원 연산에 맞는 내장 PTX를 실행 시점에 컴파일합니다. |

공통 커널 묶음을 컴파일하려면 **PTX 8.7**을 지원하는 드라이버가 필요합니다. 드라이버가 커널을 컴파일하지 못하거나 비트 비교에서 차이가 나면 해당 연산에 다른 호환 커널을 시도하거나 기본 계산으로 돌아갑니다. 처음 실행할 때는 컴파일과 결과 검증에 시간이 더 걸릴 수 있습니다. ComfyUI를 시작하기 전에 설정하는 환경 변수 `RS_BOOST_PORTABLE=1`은 전용 커널이 있는 GPU에서도 PTX 경로를 시험하는 내부 개발·진단용입니다. 평소에는 설정하지 않아도 됩니다.

**실기 검증**은 Linux에서 RTX 4070 Ti SUPER와 RTX 5060 Ti로 진행했습니다. 다른 GPU와 Windows에서의 GPU 실행은 아직 검증하지 않았습니다. [기존 Anima 실측](docs/releases/release-1.1.22.md)에는 ComfyUI 0.46.0, PyTorch 2.14.0+cu130, 드라이버 620.70.06을 사용했습니다. 속도는 GPU·드라이버·워크플로에 따라 달라집니다.

### 공통 최적화

한 번의 샘플링 안에서 영역 마스크와 임시 버퍼를 재사용합니다. 호환되는 교차 어텐션 레이어에서는 텍스트 조건과 투영 가중치가 모두 같을 때 텍스트 K/V 투영도 재사용할 수 있습니다. 가중치가 같은지 확인할 수 없거나 여유 VRAM이 부족하면 재사용을 건너뜁니다. 제어 입력·훅·사용자 정의 모델 래퍼에 따라 일부 기능이 꺼질 수 있습니다.

FLUX·MOSS·Krea 2의 RS 영역별 샘플링은 같은 블록 배치에서 영역 인덱스와 마스크를 재사용합니다. 호환 CUDA 환경에서는 영역별 Q/K/V 선택과 V 가중치 적용을 한 번에 처리합니다. Triton을 먼저 시도하고 사용할 수 없으면 드라이버가 별도 PTX 커널을 컴파일합니다. 텐서 배치와 실행 경로별로 첫 결과의 바이트를 PyTorch와 비교하고, 검증에 실패하거나 여유 메모리가 부족하면 기본 계산을 사용합니다. `routing_audit.universal_boost`의 `joint_gathers`는 전체 융합 실행 횟수, `joint_gathers_ptx`는 그중 PTX로 실행한 횟수입니다. 이 영역 연산은 일반 KSampler에서는 실행되지 않습니다.

긴 텍스트의 공통 K/V 캐시는 조건이 1,024토큰 이상일 때만 시도하며, 샘플링 중 마스크·버퍼·그래프와 합산해 최대 192MiB를 예약합니다. Anima 전용 캐시는 별도입니다. Anima SnapRef는 공통 부스트가 동작하고 RAM 여유가 8GiB 이상이면 검증한 어댑터 한 개(최대 768MiB)를 CPU에 유지해 다음 요청에 재사용합니다. 참조 이미지와 GPU 참조 데이터는 요청이 끝나면 해제합니다.

**SD 1.5·SDXL**에서는 반복되는 RS 영역별 교차 어텐션을 CUDA Graph로 캡처할 수 있습니다. 첫 재실행 결과를 기존 출력과 비트 단위로 비교합니다. 매번 현재 Q/K/V와 스케줄 값을 반영하며 캡처나 검증에 실패하면 기존 방식으로 계산합니다.

공통 GEGLU·SwiGLU 커널은 NVIDIA SM 8.0 이상에서 FP16·BF16 활성값을 처리합니다. 원래 선형층을 그대로 호출하고 활성화와 곱셈을 한 번에 계산합니다. 텐서 배치별 첫 결과를 PyTorch와 비트 단위로 비교합니다. 텐서가 작거나 연산 패턴이 다르면 원래 계산을 사용합니다. 내장 커널은 별도 Triton·CUDA Toolkit 설치나 ComfyUI 실행 플래그가 필요 없습니다.

RS 샘플러의 `generation_info`에서 `routing_audit`를 확인하세요. `universal_boost`의 `mask_hits`·`buffer_hits`·`text_kv_hits`·`graph_replays`는 실제 재사용 횟수입니다. 건너뛰거나 기본 경로로 전환한 횟수만 기록될 수도 있습니다. 연산 융합과 위치 임베딩 재사용은 `generic_gate_calls`, 모델별 실행 내역은 `anima_boost`·`krea_boost`·`moss_boost`에 기록합니다.

### 모델별 최적화

**FLUX**의 호환 블록에서는 변하지 않은 회전 위치 임베딩을 재사용합니다. Triton이 있으면 FLUX.2의 게이트 잔차 계산에서 FP16·BF16 곱셈의 중간 반올림을 유지하면서 덧셈까지 한 번에 실행할 수 있습니다. **Z-Image BF16**의 호환 블록에서는 스케일 변조·SwiGLU·게이트 잔차 연산을 융합합니다. 일반 KSampler에서도 **MOSS Image Base INT8 ConvRot**의 투영 커널을 사용할 수 있습니다. MOSS SFT BF16에서는 Triton 커널이 기본 BF16 활성값을 담은 두 개의 조회표로 SiTU를 한 번에 계산합니다.

**FLUX.3 Klein INT8 ConvRot**에서 QKV와 MLP의 입력이 같은 객체이면 해당 블록 안에서만 입력을 한 번 양자화합니다. 두 투영은 각각 계산합니다. 호환되는 ComfyUI 및 comfy-kitchen 구현에서 BF16 배치 1, 1,024~16,384토큰, CUDA CUTLASS 경로를 사용하고 첫 출력 비트를 대조합니다. 미지원 훅이나 가중치 변환, 동적 가중치 오프로딩이 있으면 기본 투영을 유지합니다.

**Anima**는 너비 2048인 블록을 28·40·52개 갖는 호환 BF16 체크포인트에서 AdaLN·잔차 계산을 융합합니다. ComfyUI는 **0.46.0 이상**을 기준으로 안내합니다. 영역 셀프 어텐션은 이미지 토큰 1,536~16,384개일 때 시도하며, 텐서 배치별 첫 출력을 PyTorch의 메모리 효율적 SDPA와 비트 단위로 비교합니다. 마지막 타일이 128개에 못 미치면 마스크 행만 채웁니다. 이 범위에서 토큰 수가 16의 배수이면 표준 BF16 FFN의 첫 투영과 GELU도 비트 일치를 확인한 뒤 융합할 수 있습니다. 마스크가 있는 1,024토큰 영역 텍스트 어텐션에서는 빈 K·V 타일의 행렬곱을 건너뜁니다.

조건을 만족하는 **Anima Token LoRA**에서는 이미지 Q/K/V·출력 투영과 FFN의 두 투영을 융합하고, 캡션 점수는 CUDA Graph로 계산합니다. 투영 융합은 이미지 토큰 3,072~4,608개(16의 배수), 양성 CFG 행 1개, rank 32 가산 LoRA 최대 2개를 지원합니다. 실행된 커널은 `generation_info`에 표시합니다. Role Ref KV·포즈 제어 또는 동적 모델의 정밀 LoRA를 사용하면 Anima 블록 전용 커널이 꺼집니다.

**Anima SnapRef** RS 샘플러에서 **모델 부스트**를 켜면 캐릭터별 참조 어텐션을 유지하면서 조건에 맞는 생성 블록에 Anima 커널을 적용할 수 있습니다. CFG에서 네거티브 프롬프트를 처리하는 행에는 영역별 셀프 어텐션 커널을 사용할 수 있습니다. 참조 마스크를 재사용하고 BF16 SnapRef LoRA 출력에 곱하는 배율이 정확히 1이면 곱셈을 생략할 수 있습니다. SnapRef 사용 중에는 토큰 LoRA 투영 융합이 꺼집니다.

**다른 Anima 참조 방식**에서도 모델 부스트를 켤 수 있습니다. Reference Frame은 어댑터가 허용하는 블록에 전용 커널을 적용합니다. Role Ref KV는 자체 정규화 방식을 유지하면서 텍스트 투영을 재사용합니다. [Cosmos 참조](docs/anima-cosmos.md#만화-채색-연결법)는 원고와 생성 프레임을 함께 처리하고, 두 CFG 행의 입력이 비트 단위로 같으면 검사를 통과한 블록의 계산을 공유합니다.

**Anima의 SM 12.0 전용 커널**은 Q·K 투영에 RMSNorm과 RoPE를, FFN 투영에 GELU 또는 잔차 갱신을 합칩니다. 마스크가 없는 512토큰 텍스트 어텐션도 가속합니다. 고정 크기 투영 커널은 이미지 토큰 1,849·2,809·4,096개와 CFG 배치 1·2를 지원합니다. 1,849~16,384개 범위의 다른 토큰 수에서는 실제 길이로 FFN 커널을 실행하고 마지막 타일에 남은 토큰도 처리합니다. 일반 KSampler에서 호환 BF16 Anima에 `RS 공통 모델 부스트`를 연결하면 해당 경로를 자동으로 선택합니다. PTX 경로에서는 이 전용 커널을 사용하지 않습니다.

**Krea 2**는 호환되는 ComfyUI 구현에서 영역별 샘플링 커널을 사용합니다. BF16 활성값에서는 FP8 투영 입력을 재사용하고 RMSNorm·RoPE·활성화 융합 커널을 적용할 수 있습니다. FP16 활성값과 ComfyUI PyTorch SDPA를 쓰고 영역 마스크가 기존 64 MiB 캐시 한도를 넘으면, 기본 경로와 출력 비트를 비교한 뒤 영역별로 마스크 한 행을 공유하고 그룹 K·V를 사용할 수 있습니다. **모델 부스트**를 켜고 `generation_info`의 `routing_audit.krea_boost`를 확인하세요. 활성 참조·포즈 제어와 미지원 훅은 기본 경로를 사용합니다. [FP16 사용 조건과 실측](docs/releases/release-1.1.27.md) · [FP8 scaled 실측](docs/releases/release-1.1.25.md)

**MOSS-Image**는 RS 영역별 샘플링에서 마스크가 있는 어텐션과 ConvRot 투영에 내장 커널을 사용하고, 잔차 갱신에는 comfy-kitchen의 융합 연산을 사용합니다. 마스크가 없는 어텐션용 커널은 SM 12.0 전용입니다. MOSS Image INT8 ConvRot에서는 BF16 활성값과 ComfyUI의 PyTorch SDPA를 사용하세요. Linux 검증 환경은 ComfyUI 0.46.0과 comfy-kitchen 0.2.41입니다. RS Workspace에서 **RS 영역별 배치 사용**과 **모델 부스트**를 켜면 일반·프로그레시브 샘플링에서 첫 비트 비교를 통과한 커널이 적용됩니다. 커널을 사용할 수 없어도 압축 마스크는 쓸 수 있습니다. 일반 이미지 참조나 포즈 제어를 사용하면 MOSS 영역별 전용 커널이 꺼집니다. SnapRef Moss PRE1은 캐릭터 LoRA와 포즈 제어가 없을 때 호환되는 영역 연산을 사용할 수 있습니다. 네이티브 배치에서는 호환되는 ConvRot 투영 커널을 사용할 수 있습니다. 실제 실행은 `generation_info`의 `routing_audit.moss_boost`에서 확인할 수 있습니다.

Anima 부스트는 한 번의 샘플링 안에서 텍스트 조건과 가중치가 같은 K/V 투영을 재사용합니다. 전체 투영이 기존 메모리 예산을 넘으면 중복되는 패딩을 한 행만 저장하고, 복원 결과가 원본과 비트 단위로 일치하는 투영만 재사용합니다. 압축 캐시 합계는 기존 예산 안에서 최대 384MiB이며 임시 작업 공간은 별도입니다. 추론 모드의 RMSNorm 가중치는 압축된 K에 매번 다시 적용하며 첫 복원 결과를 전체 K의 정규화 결과와 비트 단위로 비교합니다. 생성은 `generation_info`, 디테일러는 영역 보고서에 재사용 횟수를 기록합니다.

Anima만 사용하는 일반 KSampler에서는 기존 `RS Anima Boost` 노드로도 AdaLN·잔차 융합과 텍스트 K/V 재사용을 켤 수 있습니다. 같은 경로에는 부스트 노드를 하나만 연결하세요.

**RS 멀티캐릭터 디테일러**의 `anima_boost`는 생성 샘플러와 별도로 켭니다. RS Workspace의 Anima 2B 프로필에서는 생성 설정의 디테일러 항목에 있습니다. 보정 영역의 샘플링에서 AdaLN·잔차를 가속하고, 영역 보고서에 커널 실행 여부를 기록합니다. 동적 모델에서 정밀 LoRA를 적용하는 영역은 기본 경로를 사용합니다.

## 배치·마스크·부분 보정

**RS 캐릭터 위치**의 번호를 선택해 좌표·박스·마스크를 이동하고 크기를 조절합니다. 외부 MASK는 **RS 캐릭터 마스크**, 밑그림 위에 직접 칠하려면 **RS 캐릭터 마스크 그리기**를 사용하세요. 밑그림 이미지는 표시용입니다. [마스크 사용법·예제](docs/character-masks.md)

**캐릭터 2명 + 단어 1개**는 슬롯 3개를 사용합니다. 두 명은 `character`·포인트, 글자는 `text`·박스로 설정하고 해당 STRING에 실제 단어를 연결합니다. 글자 행의 LoRA는 None으로 둡니다. 물체는 `character`·박스에 물체 설명을 씁니다. `layout_method=regional`을 사용하며 MOSS 공식 배치 모드는 모든 영역에 박스가 필요합니다. [혼합 예제](examples/epsilon) · [물체 예제](examples/epsilon/objects) · [배치 안내](docs/regional-layout.md)

**RS OpenPose 마스크(실험적)**는 대략적인 인물 영역을 만듭니다. 뼈대 자체를 모델에 넣지는 않습니다. 부위 이름 유도는 기본 OFF이며 Anima·SDXL에서 지원합니다. **RS 캐릭터 상호작용**의 추가 분리 유지는 Anima·SDXL·실험적 SD1.5에서 겹치지 않는 영역에 적용됩니다. 정확한 관절·접촉은 보장하지 않습니다. [입력·미리보기·한계](docs/openpose-mask-guides.md) · [포즈 예제](examples/openpose)

부분 보정은 [생성 + 디테일러 예제](examples/detailer/two-characters-detailer-anima.json)로 시작하세요. 이미지·캐릭터 파이프·동일한 MODEL/CLIP/VAE를 **RS MultiCharacter Detailer**에 연결하고 **RS Detection Combine Loader**·**RS Character Tagger Loader**를 추가합니다. 얼굴 SEGM·WD ViT v3·디노이즈 **0.25**부터 시작하세요. 태거는 원래 캐릭터 문장을 선택하며 추론한 태그를 보정 문장에 덧붙이지 않습니다. 결과의 캐릭터 매칭 보고서를 확인하세요. [실행 검증과 한계](docs/validation/detailer-validation.md)

## 이미지에서 생성 정보 복원

원본 PNG/WebP를 **RS MultiCharacter Load Image**에서 열고 캐릭터 파이프를 샘플러에 연결합니다. 캐릭터 설정과 공통 포지티브는 이미지에서 가져옵니다. 이미지의 공통 네거티브는 샘플러에 입력한 네거티브와 합쳐집니다. **use_image_settings**를 켜면 시드·해상도·샘플링·영역 설정도 복원합니다. 프리셋이나 현재 노드 설정을 쓰려면 끄세요.

모델·LoRA·CLIP·VAE는 직접 연결해야 하며 메타데이터로 자동 설치·로딩하지 않습니다. 이미지 참조는 원본 이미지를 다시 연결해야 합니다. 문장과 시드로 다시 생성하는 기능이며 마스크 img2img는 디테일러에서 별도로 수행합니다. NAI V4 캐릭터 캡션을 가져올 수 있지만 NAI 샘플링 설정을 로컬에 그대로 재현하지는 않습니다. [메타데이터·복원 범위](docs/architecture.md)

## 노드 구성

노드 이름·선택 안내·도움말은 ComfyUI의 한국어·일본어·영어·중국어 간체·번체 설정을 따릅니다.

| 노드 | 용도 |
| --- | --- |
| 캐릭터 프롬프트 / LoRA / 위치 / 최종 캐릭터 파이프 | 번호별 캐릭터 설정을 조립해 샘플러·디테일러에 전달합니다. |
| 캐릭터 마스크 / 마스크 그리기 | 외부 마스크를 연결하거나 번호별 영역을 칠합니다. |
| 3D 포즈 마스크(실험적) | 3D 씬에서 번호별 실루엣을 만들고 지원 모델에 자세를 유도합니다. |
| OpenPose 마스크(실험적) / 캐릭터 상호작용 | 포즈에서 영역을 만들고 겹침 주변의 분리를 조절합니다. |
| 이미지 참조(실험적·비권장) | 캐릭터 번호에 참조 이미지를 연결합니다. |
| MultiCharacter Sampler / Load Image | 생성하고 저장된 설정을 복원합니다. |
| 점진적 해상도 샘플러 / 통합 카메라 컨트롤 | 해상도를 단계적으로 높이거나 카메라 시점을 지정합니다. |
| MultiCharacter Detailer / Detection Combine Loader / Character Tagger Loader | 인물을 감지·매칭하고 부분 보정합니다. |
| MultiCharacter Prompts · 구형 | 기존 워크플로 호환용 통합 입력입니다. 새 워크플로에는 역할별 노드를 사용하세요. |

## 한계와 문제 해결

- 실행당 이미지 1장, 입력은 최대 10슬롯입니다. 밀집 배치·교차하는 소품은 인물 중복·누락·외형 혼합·칸 분리를 만들 수 있습니다. 캐릭터가 하나면 전체 화면을 사용하므로 좌표만 옮겨도 인물이 이동하지는 않습니다.
- 캐릭터 파이프에 슬롯별 네거티브가 있으면 해당 마스크 안에서만 공통 네거티브에 더합니다. 비워 두면 공통 네거티브만 사용합니다. 시간별 텍스트 컨디셔닝은 지원하지 않습니다.
- 영역 샘플러에서 SD2·인페인트/Refiner 체크포인트·FLUX Fill/Control·외부 ControlNet/attention 패치는 지원하지 않습니다. 선택 기능인 이미지 참조는 별도의 방식과 제한을 따릅니다.
- 샘플러는 **1~10000스텝·CFG 0~100**을 받습니다. 프리셋은 모델을 자동 판별하거나 품질을 보장하지 않습니다. 모델별 예제부터 시작하세요.
- 복원에는 원본 메타데이터와 같은 모델·실행 환경이 필요합니다. SNS 등은 메타데이터를 지울 수 있고 자동 저장은 관련 없는 EXIF·GPS·카메라 정보를 유지하지 않습니다.
- 오류 제보에는 확장·코어 버전, 정확한 체크포인트·LoRA 버전, 워크플로 JSON과 전체 오류 로그를 [이슈](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/issues)에 첨부하세요.

[문서·검증 색인](docs/README.md)에서 실제 생성 시험, 어댑터 수치 검증, CPU·CI 호환성 검사를 나누어 확인할 수 있습니다.

## Thanks to everyone using my code

| 프로젝트 | 샘플러 활용 방식 |
| --- | --- |
| [chang-nagato-meng/createpicture](https://github.com/chang-nagato-meng/createpicture) | 두 인물을 좌우 또는 위아래로 배치하고 [프롬프트와 LoRA를 각각 지정합니다](https://github.com/chang-nagato-meng/createpicture/blob/c0789c4f8dc22d6c6ac5fe6eff068fb1a1440b3f/auto_gen.py#L585-L624). |
| [BoltBlue121/dsh-moss-draw](https://github.com/BoltBlue121/dsh-moss-draw) | RS 위치 노드와 샘플러를 연결한 [MOSS-Image 2인 워크플로](https://github.com/BoltBlue121/dsh-moss-draw/blob/f761c6854de74f70c47c23911d1faf4489cc65fc/plugin/templates/characters.json#L200-L261) |
| [loliRuriruri/gemmastudio](https://github.com/loliRuriruri/gemmastudio) | [Anima](https://github.com/loliRuriruri/gemmastudio/blob/476eeed56d5abcc94b41266abb8a0e734849fed5/asar_live/src/main.js#L2483-L2525)와 [MOSS-Image](https://github.com/loliRuriruri/gemmastudio/blob/476eeed56d5abcc94b41266abb8a0e734849fed5/asar_live/src/moss-workflow.js#L153-L195)에서 2~6명을 왼쪽부터 순서대로 배치합니다. |
| [KeLuoVs/lu-lora-picker](https://github.com/KeLuoVs/lu-lora-picker) | 점진적 해상도 샘플러로 [두 인물 중 한 명에게만 캐릭터 LoRA를 적용합니다](https://github.com/KeLuoVs/lu-lora-picker/blob/903160c1977742edb53250ddfdb7c6f106d16ae3/lib/generate.js#L197-L226). |
| [guaideyak/ST-BaiBai-Image](https://github.com/guaideyak/ST-BaiBai-Image) | [만화 콘티의 인물별 설명과 영역을 RS 슬롯으로 변환](https://github.com/guaideyak/ST-BaiBai-Image/blob/c8242e425f3de5e9a664e063b3434f7b308aafc0/src/backends/rsLayout.ts#L137-L161) · [Anima 워크플로](https://github.com/guaideyak/ST-BaiBai-Image/blob/c8242e425f3de5e9a664e063b3434f7b308aafc0/examples/rs-multicharacter-anima-api.json#L112-L131) |
| [mhbzhy-lost/yugang](https://github.com/mhbzhy-lost/yugang) | [Anima 2.9B 2인 워크플로](https://github.com/mhbzhy-lost/yugang/blob/80700a2e246ba0983d9b0716d4dd9d76a03dd360/src/tools/draw/backends/anima2.9b/multi.json#L286-L295) · [RS 샘플러에 마스크 기반 img2img를 추가하는 패치](https://github.com/mhbzhy-lost/yugang/blob/80700a2e246ba0983d9b0716d4dd9d76a03dd360/experiments/anima-interaction-v1/patches/rs-img2img.patch#L167-L185) |

**빌드와 3D 리소스**

- [nasburi/mugi-comfyui-video](https://github.com/nasburi/mugi-comfyui-video) · [Docker 이미지에 특정 커밋의 RS를 설치](https://github.com/nasburi/mugi-comfyui-video/blob/542ae7b769ffebbecbc9343d59fcfc7076095491/Dockerfile.rs#L17-L23)하고 [CI에서 노드 등록을 확인합니다](https://github.com/nasburi/mugi-comfyui-video/blob/542ae7b769ffebbecbc9343d59fcfc7076095491/.github/workflows/build-rs.yml#L34-L51).
- [joykst96/comfyui-kludge](https://github.com/joykst96/comfyui-kludge) · 3D 포즈용 MHR 인체 메시가 없으면 [RS에 포함된 메시도 찾습니다](https://github.com/joykst96/comfyui-kludge/blob/dba098377c20e664ff86b7f849fd9e00a9204d96/pose3d.py#L39-L42).

## 개발과 라이선스

Torch·NumPy·Pillow가 설치된 환경에서 저장소 루트 기준으로 실행합니다.

```sh
python -m unittest discover -s tests -p 'test_*.py' -v
node tests/test_ui.cjs
```

네이티브 통합 검사는 `RS_MC_TEST_COMFYUI`에 ComfyUI 경로를 지정합니다. JavaScript UI 검사와 코어·OS 조합은 [CI 설정](.github/workflows/tests.yml)에 있습니다.

GPL-3.0-only. [COPYING](COPYING) · [서드파티 고지](THIRD_PARTY_NOTICES.md) · [소스 계보](docs/source-lineage.json)
