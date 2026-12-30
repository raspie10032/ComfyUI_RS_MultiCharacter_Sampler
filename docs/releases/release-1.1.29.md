# RS MultiCharacter Sampler 1.1.29 Hangeul · Image Folder Import

`ComfyUI/input`의 하위 폴더에서 1~3인 이미지를 읽어 개인 3D 장면 프리셋을 만듭니다. RT-DETR이 인물을 찾고, SAM 3D Body가 추정한 포즈를 하나의 카메라에 맞춰 저장합니다.

공개 배포본에는 G·S 프리셋 각 400개가 들어 있습니다. Q·E 장면은 폴더 가져오기에서 등급을 지정하거나 편집기에서 직접 만들어 개인 목록에 추가할 수 있습니다. [폴더 가져오기와 모델 설치](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/blob/v1.1.29/docs/pose3d.md#import-a-folder-of-images)

[English](../pose3d-presets.md) · [한국어](../pose3d-presets.ko.md) · [日本語](../pose3d-presets.ja.md) · [简体中文](../pose3d-presets.zh-CN.md) · [繁體中文](../pose3d-presets.zh-TW.md)

## English

Import images from a subfolder of `ComfyUI/input` as personal 3D scene presets. The script uses RT-DETR to detect one to three people per image, then estimates the poses with SAM 3D Body and fits them to a shared camera. The preset catalogue stores geometry and camera settings. The release bundles 400 G scenes and 400 S scenes. [Setup and usage](https://github.com/raspie10032/ComfyUI_RS_MultiCharacter_Sampler/blob/v1.1.29/docs/pose3d.md#import-a-folder-of-images)
