# RS MultiCharacter Sampler 1.1.26 Hangeul

카메라가 인물을 거의 옆면에서 볼 때, 얇게 투영된 마스크가 프로그레시브 생성의 낮은 해상도에서 사라져 샘플링이 중단될 수 있었습니다. 기존 기준으로 남는 셀이 하나도 없을 때는 마스크가 닿은 셀을 사용합니다. 평소처럼 면적의 절반을 넘는 셀이 있으면 기존 방식으로 계산합니다.

실제로 실패했던 프로그레시브 워크플로 2건을 다시 실행해 이미지 생성과 디테일러까지 완료했습니다. 회귀 테스트에서는 얇은 실루엣과 작은 마스크가 어텐션에 전달되는지, 일반 마스크의 계산 결과가 그대로인지 확인합니다.

## English

An edge-on camera can project a character into a silhouette too thin to survive downsampling at an early progressive stage. If the usual majority-coverage rule leaves no cells, the sampler now keeps cells touched by the mask. Masks that already have majority coverage in at least one cell use the same support as before.

Both affected ComfyUI workflows completed through the progressive sampler and detailer after the fix. Regression tests cover thin silhouettes, single-pixel masks, and the existing majority-coverage path.
