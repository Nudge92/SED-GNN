# ARCHITECTURE — 모델 설계
v0.4 / **구현된 것과 설계가 갈린 지점을 뒤에 기록** (v0.1 원문은 그대로 둔다)

## MVP
원본 데이터 → source adapter → identity/quality validation → manifest → split → feature extraction/cache → train-fitted preprocessing → XGBoost regressor → pKd prediction → evaluation.
입력은 복합체별 수치 벡터 X[N,F], 출력은 pKd[N]. feature 그룹은 DATA_SPEC 참조. 정답 y는 실험 pKd. 모델마다 입력 그룹을 변경하되 동일 matched cohort/split 사용. 학습 목표는 회귀 오차 최소화(초기 squared error), validation MAE로 선택. median predictor와 ligand-only baseline 포함. 결측은 native missing 또는 train-only imputation. ID, 실험 정답, 실험 출처 식별자는 기본 예측 피처에서 제외; 출처/결측만 사용한 진단 모델 별도.

## 확장 (MVP 이후 승인)
- Static GNN: 정적 pocket 8Å 후보, node 원자 특성, edge 거리 RBF/결합 종류. 거리 기반 message passing 3–4 layers, hidden 128 후보, ligand/protein/interface pooling → scalar pKd. 이동/회전 및 원자 순서 불변성 테스트.
- Dynamic GNN: 복합체별 frame graph를 공유 encoder로 처리, replica별 masked mean pooling 후 시스템 pooling. frame 16–32개 후보, VRAM 8GB에 맞춰 batch 1–4부터 실측. 전체 frame 통계 피처는 별도 활용. 동일 frame의 에너지만 frame fusion, 평균 성분은 global branch. 결측 마스크.
- Auxiliary learning: 실험 라벨 없는 훈련 시스템의 구조에서 에너지/접촉 통계 예측. masked Huber, target energy 입력 금지. pKd와 계산 에너지 별도 heads.
- Student: static-only 입력, 실험 affinity loss와 frozen teacher distillation. 학습 그룹만 활용; MD로 선정한 pocket이나 에너지 입력 금지. 비증류 동일 구조와 비교.

## 실행 계약
Python package src/sedgnn; CLI `python -m sedgnn <command> --config <path>` (구현 목표): inspect-data, prepare, split, featurize, train, evaluate, predict, smoke. configs/smoke.yaml, baseline.yaml. outputs: artifacts/splits, features, models, reports. 모델 저장 시 feature schema, config, split hash, seed, package versions 기록. 추론에 필요한 modality를 명시하고 미지원 입력은 오류 처리한다. MVP는 MD/에너지 입력이 있는 경우의 예측이지 정적 구조만으로 MD를 추론하는 모델이 아니다.


---

# v0.4 추가 (2026-11-29) — 설계 대비 실제 구현

## 7개 모델 전부 실행 완료

| 모델 | 구현 | test MAE |
|---|---|---|
| XGBoost + 정적 구조 | `static_ligand` | **1.099** ← 전체 최고 |
| XGBoost + Energy | `static_ligand_energy` | 1.106 |
| XGBoost + MD | `static_ligand_md` | 1.113 |
| XGBoost + MD + Energy | `full_tabular` | 1.105 |
| Static GNN | `static_gnn` ×3 사다리 | val 1.226/1.223/1.233 |
| **Dynamic GNN** | `teacher_dynamic` | 교사 비교로 판정 |
| **SED-GNN** | `teacher_sed` | 교사 비교로 판정 |

추가 대조 3종: `teacher_static`(구조 대조) · `teacher_sed_SHUFFLED`(음성 대조) ·
`student_control`(비증류 학생).

## ★ Dynamic GNN 이 설계와 다르게 구현된 지점

v0.1 원문: *"Dynamic GNN: 복합체별 frame graph를 공유 encoder로 처리, replica별
masked mean pooling 후 시스템 pooling. frame 16–32개 후보"*

실제: **프레임 인코더를 만들지 않았다.** 동적 **요약** 그래프로 갔고, 그마저
에지가 아니라 **리간드 원자 노드 특징 15열**이다. 이유는 측정이다 —

| | |
|---|---|
| 색인으로 이은 계면 에지 | 1a28 의 11,057개 중 **0개** |
| 리간드 원자 순서 일치 | 2,535개 중 **24개 (0.9%)** |
| 단백질 원자 대응 | **불가** (AI3 전원자 3,818 vs PDBbind 포켓 중원자 580, 정적 그래프에 잔기 색인 없음) |

그래서 리간드 중원자만 **분자 그래프 동형사상**으로 잇고(`features/ligand_atom_map.py`,
성공 2,565/2,580), 단백질 파트너는 원자별로 집계한다(`features/dynamic_nodes.py`).
노드 특징 폭 46 → 61.

모델 코드는 고치지 않았다. `DynamicTeacher.node_embed` 가 이미 `[특징, 마스크]` 를
받으므로(`2 * n_node_features`), 동적 블록과 그 마스크를 뒤에 붙이면 '관측된 0' 과
'모름' 이 그대로 구분된다.

## 학생 — 설계대로, 다만 store 를 분리해야 했다

v0.1: *"Student: static-only 입력 … MD로 선정한 pocket이나 에너지 입력 금지"*

교사와 **같은 graph store** 를 주면 학생이 동적 블록을 입력으로 받는다. 권한 가드
(`assert_static_only`)는 표 Feature 만 보므로 이 실수를 잡지 못한다. → 학생은
정적 store 로 분리했다(`run_distillation` 의 `static_store`).

교사 예측은 단백질 군집 3-fold out-of-fold 다(`groups_disjoint: True` 전부 확인).

## 판정 결과 — 설계가 기대한 것과 다르다

- **증류는 작동한다**: 비증류 대조보다 −0.170 (p_BH 0.0005).
- **동적 블록은 external 에서만 유의하다**: −0.210 (p_BH 0.037). test 는 구분 안 됨.
- **에너지 분기는 어느 축에서도 기여하지 않는다**: 추가 효과 4건 전부 비유의.
- **음성 대조를 통과하지 못한다**: 동적 블록을 섞어도 성능이 같다
  → MD 는 돕더라도 **원자 수준 해상도로 돕는 것이 아니다.**
- **최고 모델은 여전히 XGBoost** `static_ligand` 다. 어떤 GNN 변형도 못 이겼다.

## 미구현 (한 척하지 않는다)
- 프레임 인코더 + replica pooling (v0.1 설계의 Dynamic GNN 원안)
- Auxiliary learning (라벨 없는 시스템에서 에너지/접촉 통계 예측)
- 에지 수준 단백질–리간드 동역학 (featurize 재실행 + 서열 정렬 필요)
- attention pooling 비교 (`pooling: mean` 으로만 실행)
