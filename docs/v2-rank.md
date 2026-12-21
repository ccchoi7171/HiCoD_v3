# HiCoD v2 LoRA 배분 결정 기록

> V2 시점의 실험 기록입니다. 현재 실행 방법과 체크포인트 규격은 [V3 Stage 2 문서](stage2.md)를 참고하세요.

2026-12-21부터 Rank 변경 관련 기록은 개인 HiCoD_v2에서 관리한다. HiCoD_v1은 분기 시점의 코드와 설정을 보존한다.

## Stage 1

| 대상 | 분기 시점 Rank | 선택한 Rank | Alpha |
|---|---:|---:|---:|
| Video Self-Attention | 128 | 128 | 128 |
| Video Text Cross-Attention | 128 | 64 | 64 |
| Video AdaLN Linear | 128 | 128 | 128 |
| Video FFN 두 선형층 | 64 | 128 | 128 |

Dropout은 0이다. Q/K Rank 256은 검토 후보로만 남겼다. 이 배분은 V2의 Stage 1과 Stage 2 모두에 적용한다. 아래 수치는 V2 통합 전의 배분 비교 실험이다. [통합 후 측정 결과](v2.md)는 별도로 기록했다.

## H100 메모리 검증

768×768, Active 16개, BF16, 배치 1, 누적 4회, gradient checkpointing과 AdamW를 사용했다. 별도 실험에서 첫 업데이트로 optimizer 상태를 만든 뒤 기존 과적합 학습 59번째 스텝의 영상, Active ID, 마스크, σ, 캡션 드롭 여부, VAE 입력 프레임 수를 맞췄다.

| 지표 | 기존 | 선택한 배분 |
|---|---:|---:|
| 학습 파라미터 | 533,725,184 | 558,891,008 |
| PyTorch 최대 할당 GiB | 57.5115 | 57.8865 |

새 배분의 최대 예약량은 63.60 GiB, nvidia-smi 표본 최댓값은 64.35 GiB였다. 검증용 업데이트 2회로 메모리와 실행 경로를 확인했다. 생성 품질 차이 및 전체 학습의 최대 메모리는 미검증이다. 원본 실측 파일은 프로젝트 형제 폴더 HiCoD_rank128_vQV5go의 results.json, gpu.log, nv.csv에 보관했다.
