# visionarch (한국어 요약)

> 비공식 요약본입니다. 모든 정식 내용은 영어 문서가 기준이며, 이 문서는 세부 사항을 담지 않습니다.
> 시작점: [README.md](README.md) · 진행 상황: [ROADMAP](docs/ROADMAP.md) · 결정 사항: [DECISIONS](docs/DECISIONS.md)

**모델 비종속(Model-Agnostic) · 저지연 엣지 비전 추론 프레임워크**

AI 모델은 언제든 교체 가능한 부품으로 취급하고, 그 주변 시스템에 집중합니다.

- **모델 비종속 경계** — 추론 런타임, 전/후처리, 비즈니스 로직, I/O를 Protocol 뒤로 분리
- **AI 불확실성 방어** — 모든 모델 출력은 가드레일과 폴백 정책을 통과한 뒤에만 사용
- **저지연 · 자원 최적화** — 비동기 파이프라인, 재현 가능한 벤치마크로 성능을 증명

첫 프로젝트는 배구 영상 포즈 추정입니다: [projects/volleyball_pose](projects/volleyball_pose/README.md)
