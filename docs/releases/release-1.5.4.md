# 1.5.4 · Detector checks before loading

**RS MultiCharacter Detection Loader** now inspects selected YOLO `.pt` and `.pth` files before handing them to standard Impact Subpack. Existing workflows keep their model names and connections. Update the extension and restart ComfyUI. No separate scanner or new dependencies are required.

**RS 감지 모델 통합 로더**에서 선택한 얼굴·눈·영역 검출용 YOLO 파일을 일반 Impact Subpack에 넘기기 전에 검사합니다. 기존 워크플로와 모델 이름은 그대로 사용하세요. 업데이트 후 ComfyUI를 다시 시작하면 적용됩니다.

## What changes

- The scanner reads ZIP entries, pickle instructions, model settings and tensor storage metadata without unpickling. Suspicious references, corrupt archives, unsupported structures and incomplete scans stop the load.
- All 17 catalog entries also require a matching size and SHA-256. Five known older files are accepted only when already installed under their corresponding names. Downloads must match the current version and pass inspection before installation.
- Custom YOLO files undergo the same structural checks. RS has no trusted digest for custom names. Use only files from sources you trust.
- SnapRef verifies the pinned `isnetis.onnx` foreground model. The loader also supports ComfyUI versions with the older progress API.

## If a model stops loading

| Message | What to check |
| --- | --- |
| `DETECTION_MODEL_MISMATCH` | Inspect the path that took priority. Move a conflicting file outside the model folders and queue again to fetch the current catalog copy. |
| `DETECTION_MODEL_SCAN` | Check the reported reason and source. Unsupported formats include legacy non-ZIP files and model classes outside the supported YOLO subset. An unsupported result alone does not identify malware. |
| `DETECTION_MODEL_READ` | Check the path, permissions and file size. The scanner accepts regular files up to 512 MiB. |

검사에 실패하면 원본을 그대로 두고 로딩을 멈춥니다. `unsupported`는 지원 범위 밖이라는 뜻입니다. 카탈로그에 없는 파일의 출처는 별도로 확인하세요.

**Scope.** Standard Impact reopens the file and may unpickle it. A successful scan cannot guarantee safety. Keep model folders trusted and stable during loading. The check excludes SAM, direct calls to other loaders and detectors already loaded elsewhere. An optional RS PT Safe provider continues to verify its local safetensors exports without opening or downloading the original PT files. This release contains no converter or weights.

**검사 범위**는 이 노드가 직접 선택한 YOLO 검출 모델입니다. SAM과 다른 노드가 직접 읽는 파일은 제외됩니다. 일반 Impact는 검사 후 파일을 다시 열어 역직렬화할 수 있습니다. 검사 통과만으로 파일의 안전성이 보장되지는 않습니다.

## Project layout

Runtime modules are grouped under `src/`. See the [workflow index](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/blob/v1.5.4/examples/README.md) and [documentation index](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/blob/v1.5.4/docs/README.md). The [v1.5.3 experiment archive](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/releases/download/v1.5.3/RS-MultiCharacter-v1.5.3-experiments.zip) preserves the original measurements and images.
