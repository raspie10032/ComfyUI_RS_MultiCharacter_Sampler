# 1.2.8 Hangeul · Multi-slot acceleration

Update the node package, restart ComfyUI and refresh the browser. Existing graphs keep their settings. Enable **Model Boost** and use token LoRA mode for the slot optimizations. The default loader and the workflow schema stay the same.

## Compatibility

- The standard and progressive samplers accept an empty legacy SnapRef adapter as Auto. They ignore the Two characters switch when no character reference is active, including style-only runs. Active SnapRef references still require compatible model and adapter settings.
- On SM89 and SM120, Anima can share regional attention work with token LoRAs and SnapRef. Eligible BF16 projections with 3–10 adapters combine ordered updates for ranks 8, 16, 32, 64 and 128. Each slot keeps its original scale and BF16 rounding. Two compatible rank-32 adapters can share a down projection.
- The sampler compares new layouts with the original operations on first use. Unsupported cases and failed checks fall back. Rank 64 with output width 8192 on SM120 uses the original projection, while compatible neighbours may still run together. Large ranks with fewer than 16 rows also use the original path.
- Large joint attention masks can reuse one bias row per region. This reduces peak allocation on tested high-resolution FLUX.2 Klein runs.

## Measurements

Both sides used Boost. Each row compares the build immediately before and after that optimization during development. These improvements cannot be added together. Numbers are iterations per second from median four-step sampling times, excluding loading, encoding, decoding and saving.

| Anima 1.2 Turbo BF16 at 1024² | RTX 4070 Ti SUPER | RTX 5060 Ti |
| --- | ---: | ---: |
| Two rank-32 token LoRAs with two SnapRef images | 1.734 → 2.156 | 0.596 → 0.671 |
| Ten rank-32 token LoRAs | 1.216 → 1.911 | 0.463 → 0.624 |
| Ten rank-32 token LoRAs with ten SnapRef images | 0.903 → 1.263 | 0.382 → 0.468 |
| Ten mixed-rank token LoRAs with ten SnapRef images, default loader | 0.484 → 0.595 | 0.287 → 0.330 |

Anima used Euler ancestral, SGM Uniform, CFG 4, overlapping boxes and dynamic VRAM disabled. Each condition used three or four alternating pairs. The mixed-rank run included all five ranks and had substantial file access variance. Same-GPU step and final latent hashes matched in these tests. This does not establish equivalence across devices, drivers or arbitrary inputs.

Against v1.2.7, the regional changes alone reduced peak allocated memory by 201 MiB with overlapping boxes on FLUX.2 Klein 4B FP8 at 1280² on the 4070 Ti SUPER. Throughput went from 2.025 to 2.104 it/s. At 1024² it went from 3.244 to 3.239 it/s with 132 MiB less peak allocation.

## 한국어 안내

노드 업데이트 후 ComfyUI를 재시작하고 브라우저를 새로고침하세요. 기존 워크플로우에서 모델 부스트와 토큰 LoRA를 사용하면 지원 조건에 따라 자동으로 가속합니다. 일반·프로그레시브 샘플러 모두 이전 워크플로우의 빈 SnapRef 어댑터를 자동으로 처리합니다. 캐릭터 참조가 없으면 2인 설정이 남아 있어도 캐릭터 이미지를 요구하지 않습니다.

위 표는 개발 단계마다 해당 최적화 적용 전후를 부스트가 켜진 상태에서 비교한 수치입니다. 혼합 랭크는 기본 파일 로더 기준이며 저장장치에 따라 편차가 큽니다. 같은 GPU에서 단계별 잠재값과 최종 잠재값을 비교했고, 지원하지 않는 조합이나 첫 검증에서 차이가 난 연산은 기존 계산을 사용합니다.
