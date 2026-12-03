# 3단계 — Feature Engineering

| | |
|---|---|
| **입력** | 정규 테이블 + 구조 파일(`pocket.pdb`, `ligand.sdf`) + (있으면) 궤적·에너지 |
| **처리** | 리간드 → 단백질 서열 → 정적 구조 → MD(스트리밍) → 에너지 → 융합, 시스템별 캐시 |
| **출력** | `artifacts/features/<name>/features.parquet`, `ecfp4.npz`, `graphs/*.npz`, `feature_registry.json`, `coverage.json` |
| **명령** | `python -m sedgnn featurize` |

---

## 3.0 두 가지 설계 규칙

**규칙 1: 결측은 결측이다. 0이 아니다.**
MD가 없는 시스템의 MD Feature는 `NaN`으로 남고 `has_md=False` 마스크가 붙는다.
0을 넣으면 "접촉이 전혀 없었다"는 **물리적 주장**이 되어 버린다.
XGBoost는 결측을 그대로 받아 분기할 수 있으므로 대치하지 않는다.

**규칙 2: 좌표는 표에 넣지 않는다.**
원자 좌표는 분자의 방향에 따라 바뀐다. 트리 모델에 넣으면 결정 좌표계를 외운다.
표에는 **회전·평행이동에 불변인 스칼라**만 넣는다. 좌표가 필요한 모델(GNN)은
별도의 그래프 NPZ를 쓴다.

## 3.1 리간드 (`lig_*`, 12개 + ECFP4 2048비트)

RDKit 기술자: 중원자 수, 분자량, logP, TPSA, HBD, HBA, 회전가능결합,
고리 수, 방향성 고리 수, 형식전하, Fsp3, 지방족 고리 수.
지문은 ECFP4(Morgan radius 2) 2048비트, `ecfp4.npz`에 따로 저장한다.

## 3.2 단백질 서열 (`prot_*`, 25개)

아미노산 20종 조성 비율 + 길이 + 평균 소수성(Kyte-Doolittle) + 전하/방향족 비율 +
미지잔기 비율.

이 블록은 **성능을 올리기 위한 게 아니다.** `protein_only` 베이스라인을 만들어
"이 점수가 그냥 표적을 외운 결과인가?"를 재는 데 쓴다.
500개 실측에서 `protein_only`의 Spearman은 **−0.325** — 표적 조성만으로는 방향조차 틀린다.
좋은 신호다.

## 3.3 정적 구조 (`st_*`, 24개)

포켓 정의: **리간드 중원자로부터 8 Å 안의 단백질 잔기 전체**.

| Feature | 정의 |
|---|---|
| `st_n_contacts_{4.0,4.5,5.0}` | 임계거리 안의 단백질–리간드 중원자 쌍 수 |
| `st_n_contact_residues_*` | 접촉하는 잔기 수 |
| `st_min_interface_distance` | 계면 최소거리 |
| `st_mean_min_ligand_distance` | 리간드 원자별 최근접 단백질 거리의 평균 |
| `st_n_pocket_residues` | 8 Å 안 잔기 수 |
| `st_ligand_radius_of_gyration`, `st_ligand_max_extent` | 리간드 크기·형태 |
| `st_centroid_to_nearest_protein` | 매몰 깊이 대리 |
| `st_n_hbonds` | 수소결합 수 (아래 참고) |
| `st_hbond_used_hydrogens` | 수소를 실제로 썼는지 (0/1) |
| `st_ligand_sasa`, `st_buried_sasa`, `st_buried_fraction` | FreeSASA |
| `st_interface_protein_{C,N,O,S}` | 계면 원소 조성 |

### 수소결합을 "수소결합"이라 부를 수 있는 조건
수소가 있으면 **D–A 거리 ≤ 3.5 Å이고 D–H···A 각도 ≥ 150°** 를 모두 본다.
수소가 없으면 거리 기준만 쓰고 `st_hbond_used_hydrogens = 0`으로 표시한다.
그 경우 이건 수소결합이 아니라 **극성 원자 근접**이다. 이름을 섞지 않는다.

### 매몰 SASA 정의
`SASA(단백질) + SASA(리간드) − SASA(복합체)`, 같은 좌표에서 계산.

## 3.4 MD 앙상블 (`md_*`, 약 330개) — 한 프레임씩만 메모리에

전체 궤적을 RAM에 올리지 않는다. 복제본 하나당 **2-pass 스트리밍**:

```
pass 1  후보 원자쌍 선별(어느 프레임에서든 6 Å 안에 들어온 쌍)
        + 정렬된 좌표의 합/제곱합 누적(RMSF용)
        + 프레임별 전역 스칼라
pass 2  상한이 걸린 후보 쌍의 거리 시계열 + 같은 프레임에서 수소결합 점유율
```

메모리는 "한 프레임 + 후보 쌍 시계열"로 **유계**다. 5,000개 복합체로 늘려도 같다.

### 정렬 규칙
단백질 백본으로 **단백질만** 중첩하고, 리간드는 그 변환을 따라간다.
리간드를 따로 정렬하면 측정하려던 pose RMSD가 사라진다.

### 주기경계 (PBC)
최소이미지 없이 거리를 재면 감긴 프레임에서 **리간드가 포켓을 떠난 것처럼** 보인다.
단백질 중심 기준으로 unwrap한 뒤에만 거리를 쓴다. 테스트로 고정했다
(감긴 프레임에서 naive 거리 > 15 Å, unwrap 후 2.0 Å).

### 주요 Feature
- 전역: 포켓 RMSD, 리간드 pose RMSD, 리간드 변위, 접촉수, 계면 최소거리, 수소결합 수
  → 각각 mean/std/median/q10/q90
- 원자별 RMSF → 단백질/리간드 분리 요약
- 잔기별: RMSF, 접촉 점유율, 평균/최소 거리, 수소결합 점유율 → 스칼라로 집계
- 원자쌍별: 거리 mean/std/q10/q50/q90, RBF 평균, 임계별 점유율, 수소결합 점유율
  → 쌍 분포를 스칼라로 집계
- 리간드 torsion의 **원형 통계**(sin/cos 평균, 결과 길이) — 각도를 산술평균하면 틀린다
- SASA는 프레임 일부에서만 계산하고 **몇 프레임에서 했는지 기록**
- `md_pose_rmsd_ess`: 자기상관을 고려한 유효 표본 수. 5 미만이면 한계로 기록

### 복제본 처리
복제본마다 동일 가중으로 요약한 뒤 평균하고, **복제본 간 표준편차**를
`*__between_replica_std`로 따로 남긴다. 복제본이 서로 다른 말을 하는 시스템이
모델과 보고서 양쪽에서 보여야 한다.

### 후보 쌍 상한
`max_candidate_pairs`(기본 2000)를 넘으면 참조 구조에서 가까운 쌍부터 자르고
`md_candidate_pairs_truncated=1`과 원래 개수를 남긴다. 조용히 자르지 않는다.

## 3.5 계산 에너지 (`en_*`, 약 60개)

이건 **계산값이지 실험값이 아니다.** MM-PBSA류 점수는 프록시다.
`feature_registry.json`의 모든 에너지 열에 `measured: "no (computed proxy, not an
experimental free energy)"`가 붙는다.

코드가 강제하는 세 가지:

1. **복제본 평균만 있으면 분산·분위수·공분산을 만들지 않는다.** 평균만 돌려준다.
   (`mean_only` 입력에 `en_e_vdw_std`가 아예 생성되지 않는다. 테스트로 고정.)
2. **평균을 프레임에 퍼뜨리지 않는다.** `level`이 `frame`이 아닌 행은 `frame_uid`를
   가질 수 없다(스키마가 거부).
3. **분모를 보호한다.** 중원자/접촉수/매몰SASA 당 정규화에서 분모가 0 이하이거나
   결측이면 `NaN`이다. `inf`가 설계 행렬에 들어가지 않는다.

파생: `net_polar = elec + polar`, `net_nonpolar = vdW + nonpolar`.
성분 간 상관은 **프레임 정렬된 시계열이 있을 때만** 계산한다.

단위는 행마다 `units_raw`를 보고 kcal/mol로 변환한다. `units_raw`가 없으면 **거부**한다 —
단위를 추측하지 않는다.

## 3.6 구조–에너지 융합 (`fus_*`, 약 12개)

구조 시계열과 에너지 시계열의 Pearson/Spearman. **같은 복제본의 같은 프레임에서만.**
짝은 `frame_uid`로만 맞춘다 — 길이가 같은 두 시계열을 그냥 붙이는 것이
바로 이 모듈이 막으려는 실수다.

쌍: pose RMSD~total, 접촉수~vdW, 수소결합수~elec, 매몰SASA~nonpolar, 최소거리~vdW.

상수 시계열이나 프레임 5개 미만이면 **결측**으로 둔다(0이 아니다).
복제본 안에서 계산한 뒤 복제본 간 요약한다.

> 이건 서술자다. 접촉수~vdW 상관이 −1에 가까운 것은 **기계적으로 당연**하고 발견이 아니다.

## 3.7 쌍 에너지 프록시 (선택, `pair_energy.py`)

Lennard-Jones `4ε[(σ/r)¹²−(σ/r)⁶]`와 직접 Coulomb `k·qᵢqⱼ/(εᵣ·r)`.
**PME도 아니고 MM-PBSA 분해도 아니다.** 출력에 그 문구가 라벨로 붙는다.

- 파라미터가 **검증됨으로 표시되지 않으면 거부**한다. 임의의 전하·반경을 대입하면 날조다.
- 원자 타입에 파라미터가 없으면 `MissingParameterError`
- 혼합규칙(Lorentz-Berthelot/기하), 제외쌍, 1–4 스케일링, PBC 최소이미지 모두 적용
- 잔기 에너지 = 검증된 계면 쌍 항의 **합**. 이건 MM-PBSA 도구의 분해와
  **다른 정의**다. 한 열에 섞지 않는다.

## 3.8 캐시와 재현

시스템별로 `cache/<system_id>.json`에 저장한다. 캐시 키는
**입력 파일의 크기·mtime + 설정 해시 + 코드 버전**이다.

- 재실행 시 재계산 0건 (통합 테스트로 고정)
- 캐시가 깨져 있으면 신뢰하지 않고 다시 계산한다
- 시스템 하나가 실패해도 run을 중단하지 않고 `errors.jsonl`에 남긴다

실측: PDBbind 500개 **21.7초** (37 ms/복합체), 최대 메모리 372 MB.

## 3.9 Feature 레지스트리

`feature_registry.json`에 열마다 기록한다: modality, dtype, 결측 수, 단위, 정의,
**measured 여부**, 복제본 간 분산 여부.

실측 열 수: PDBbind(MD 없음) **72개**, 합성 fixture(전 modality) **455개**.
