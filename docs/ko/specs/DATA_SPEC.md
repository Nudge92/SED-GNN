# DATA_SPEC — 데이터 및 피처 명세
v0.3 / 실제 스키마 확인 완료 + **두 소스의 원자 대응 실측** (뒤에 추가)
변경 이력: CHANGELOG.md

## 소스
- PDBbind https://www.pdbbind-plus.org.cn/ : 실험 Kd와 정적 구조. 라이선스 및 접근 확인, 사용자 로컬 파일 지원.
- PLAS-20k https://registry.opendata.aws/ai3/ : 초기 구조, 계산 에너지 및 버전별 MD 데이터. 먼저 V1 메타데이터/에너지, V2 필요한 시스템만. 버전별 필드 및 실제 파일 크기 확인. V3 전체 제외.
- MISATO https://github.com/t7morgen/misato-dataset : 선택적 MD/QM 보강. MVP에서 필수 아님. 다른 trajectory를 PLAS와 frame 단위 결합 금지.
- BindingDB/ChEMBL/PLINDER: 후속 확장. LP-PDBBind 등 외부 검증은 접근 및 중복 확인 후 사용.

## 정제 및 통합
system_id는 단백질 construct/chain/assembly, 리간드 입체화학과 결합 instance를 식별한다. PDB ID만으로 연결하지 않는다. assay_id 별도로 실험 출처/측정 조건/endpoint/값/단위/부등호 보존. 정확한 양수 Kd를 M 단위로 변환하여 pKd=-log10(Kd[M]). Ki/IC50 혼합 금지. 호환되는 반복 측정만 집계하고 분산/개수 기록. 불명확한 매핑, 공유결합, 지원 불가 구조는 제외 사유 기록. 온도/pH 결측을 관측값으로 꾸미지 않는다.

trajectory_id, replica_id, frame_id, time_ps, topology hash 및 atom mapping 유지. 에너지와 구조는 동일 trajectory/replica/frame 및 계산 프로토콜이 확인된 경우만 frame 단위 결합. 평균 성분만 있다면 평균만 사용. 독립 trajectory는 시스템별 요약을 별도 보존. 모든 원본 단위와 변환 근거 기록(거리 Å, 에너지 kcal/mol).

## 피처 사전 (초기)
| 그룹 | 피처 | 계산/조건 |
|---|---|---|
| 리간드 | MW, heavy atoms, logP, TPSA, HBD/HBA, rotatable bonds, charge, ECFP4 | RDKit; fingerprint 2048 bit 후보 |
| 정적 | 접촉 수, 최소거리, 거리 histogram, 잔기 유형별 접촉, H-bond | heavy atom 4.5Å 접촉 기준 후보; H-bond donor/acceptor와 방향 검증 |
| MD global | ligand pose RMSD, pocket RMSD, RMSF, SASA/buried SASA | PBC 처리, 단백질 정렬 후 계산; ligand 독립 정렬 금지 |
| MD local | contact occupancy, H-bond occupancy, 거리 mean/std/q10/q90 | 프레임 내 접촉 여부 평균; 잔기/원자쌍 요약; 결측 마스크 |
| 에너지 | vdW, electrostatic, polar/nonpolar solvation, total score | 실제 제공 성분만; 평균 및 검증된 시계열 통계 |
| 파생 에너지 | elec+polar, vdW+nonpolar, heavy atom당 에너지 | 단위/프로토콜 일치, 0 분모 방지; 원값 병행 |
| 구조-에너지 | RMSD–total, contact–vdW 등 상관 | 동일 frame 시계열만; 상수/짧은 시계열은 결측 |

MD는 replica별 요약 후 시스템별 집계(초기 동일 가중). 시간 순서와 간격이 확인되지 않으면 lifetime 금지. 물 좌표 없이 water bridge 계산 금지. 짧은 bound MD는 결합 자유에너지/kinetics/비결합 entropy의 직접 측정이 아니다. MM-PBSA는 계산 점수이며 실험 라벨이 아니다. 잔기/원자쌍 에너지는 검증된 topology와 force field가 있을 때 후속 구현; 임의 파라미터 금지.

## 저장 계약
- systems.parquet: system_id, source/version, protein sequence/hash, chain, ligand SMILES/InChIKey/instance, structure path, quality flags.
- assays.parquet: assay_id, system_id, endpoint, raw_value/unit/relation, pKd, conditions, provenance.
- trajectories.parquet: trajectory/replica/frame IDs, system_id, topology/coordinate path, time, units, protocol.
- energies.parquet: system_id, trajectory/replica/frame IDs(nullable), granularity, components, units, protocol.
- features.parquet: system_id, feature values/masks, feature version; labels는 별도 관리.
- join_audit.parquet: match status, identity evidence, exclusion reason. coverage 보고서에 출처별 수와 실제 교집합 기록.
원본은 data/raw, 가공은 data/processed, 대형 배열은 HDF5/NPZ. 피처 정의/버전/결측률 저장. 50개 검증 후 확대. 32GB RAM을 고려하여 복합체 단위 처리.

---

# v0.2 추가 (2026-11-29) — 실제 파일을 읽고 확정한 스키마

## PDBbind v2020 (로컬 사본, 다운로드 0 GB)
색인 하나(`INDEX_general_PL_data.2020`, 19,443행)에 구조 디렉터리 둘
(`refined-set` 5,316 + `v2020-other-PL` 14,127). 두 디렉터리의 **서로소 여부를 적재 시점에
검증**한다(겹치면 에러). 어느 세트인지는 `source_version` 에 남긴다 — refined 는 큐레이션된
부분집합이므로 데이터 품질 공변량이다.

| | 값 |
|---|---|
| systems | **18,308** (제외 1,135) |
| pKd / pKi / pIC50 | 7,066 / 4,586 / 6,656 — **합치지 않음** |
| 주요 제외 사유 | 공유결합 의심 1,071 · 미지원 원소 29 · mol2 SMILES 실패 26 · **네이티브 크래시 4** · ligand_not_in_pocket 1 |

★ `native_parser_crash`: `Chem.MolToSmiles` 가 철 유기금속 리간드에서 힙을 깨뜨려
프로세스가 죽는다(3p44·3p55·4jfv·4jfw). try/except 로 못 잡으므로 읽기를 워커로 돌리고
죽은 묶음을 이분 분할해 범인만 제외로 기록한다.

## AI3 / PLAS (s3://ai3data) — 실제 객체 구조
v0.1 은 "V1 메타데이터/에너지" 라고 적었지만, **V1 tar.gz 안에는 PDB 한 개뿐**이다.
에너지는 완전히 다른 경로에 있다.

| 객체 | 크기 | 내용 |
|---|---|---|
| `version1/<pdbid>.tar.gz` | ~0.66 MiB | 초기 용매화 구조 PDB 1프레임 (수소 포함) |
| `version1/BFE_data/average_energy.csv` | 0.7 MB | 16,000 × `DELTA_TOTAL,VDWAALS,EEL,EPB,ENPOLAR` 평균 |
| `version2/BFE_data/model{0..4}/{5개}.csv` | 각 5 MB | 16,000 × **프레임 0~39** · 복제본 5개 |
| `version2/<pdbid>.tar.gz` | ~78 MiB | 궤적 (전체 1,213 GiB) |

**복합체 단위 선택 다운로드 가능.** 우리와 겹치는 것은 7,278개(39.8%).

### 받은 것 / 안 받은 것
| | 용량 | 상태 |
|---|---|---|
| 에너지 CSV 26개 | 118 MB | ✅ |
| V1 구조 (교집합 7,278) | 4.62 GiB | ✅ |
| V2 궤적 | 교집합 전체 539 GiB | ⬜ **별도 승인 사안** |

## 에너지 저장 계약 — 이번 데이터에 어떻게 적용되나
- `energies.parquet` 의 granularity: 성분 시계열은 `replica` 축으로 둔다.
  **`frame_uid` 를 붙이지 않는다** — CSV 의 열 `0..39` 가 궤적의 어느 프레임인지 문서를
  못 봤기 때문이다. v0.1 의 "동일 frame 확인된 경우만 frame 단위 결합" 조항 그대로다.
- 계산 가능한 것: 복제본별 평균·표준편차·분위수, 복제본 간 표준편차, 성분 파생
  (elec+polar, vdW+nonpolar, 중원자당 에너지).
- 계산 금지: 구조–에너지 frame 상관(궤적 없음), 잔기/원자쌍 에너지(검증된 topology·FF 없음).

## 받은 데이터 자체 검증
| 검사 | 결과 |
|---|---|
| 25개 CSV 모양·Pdbid 집합 | 전부 16,000 × 41, 동일 |
| 성분합 = 총합 (프레임 단위) | 640,000칸 중 어긋난 칸 **0** |
| 200프레임 평균 = `average_energy.csv` | 상관 **1.000000** |

마지막 줄은 평균 파일이 독립 정보가 아님을 뜻한다. 둘 다 피처로 넣으면 완전 공선이다.

## 라이선스
AI3 License v1.0 (Apache 2.0 계열). 재배포 허용, 귀속 고지 유지, 인용 3건 의무.
**본문이 이 데이터를 "synthetic data"(계산 생성)라고 부른다** → Feature 로만 쓰고
라벨은 PDBbind 실험값만. `data/raw/ai3/NOTICE.md`.


---

# v0.3 추가 (2026-11-29) — 두 소스의 원자 대응

## ★★ 색인으로 이으면 안 된다 (실측)

PDBbind 결정구조와 AI3 MD 계는 **같은 리간드를 다른 순서로 담는다.**

| 측정 | 결과 |
|---|---|
| 리간드 중원자 **수** 일치 | 50/50 (궤적 검증이 이미 요구함) |
| 리간드 원자 **순서** 일치 | **0/50** → 전 시스템 24/2,535 (0.9%) |
| 1a28 원소 순서 | PDBbind `CCCOCCCCCCCCCCCCCCCCCOC` / AI3 `OOCCCCCCCCCCCCCCCCCCCCC` |
| 색인 join 으로 맞은 계면 에지 | 1a28 의 11,057개 중 **0개** |

0개라 안전해 보이지만 **운이 좋았을 뿐**이다. 색인 오프셋이 달랐다면 엉뚱한 원자에
MD 통계가 조용히 붙었을 것이고, 그것이 AGENTS 가 금지한 잘못된 매핑이다.

## 쓰는 방법 — 분자 그래프 동형사상

`features/ligand_atom_map.py`. 두 가지를 의도적으로 버린다.

| 버리는 것 | 이유 |
|---|---|
| 수소 | AMBER 양성자화와 PDBbind 파일의 수소가 달라 **전체 원자 수가 30/50 에서 어긋난다** |
| 결합 차수 | AI3 궤적 PDB 에 CONECT 가 없어 공유결합 반지름 **추정값**이다 |

버리면 대칭 때문에 대응이 여럿 나온다(수소 포함 시 중앙값 864개 → 중원자만 6개).
**분자 내부 거리행렬**로 고른다(좌표계가 달라도 내부거리는 불변).

| 전 시스템 (2,580) | |
|---|---|
| 성공 | 2,565 (99.4%) |
| 거부 | 15 — 내부거리 과대 12 · 원소 불일치 2 · 동형사상 없음 1 |
| 내부거리 RMSD | 중앙값 0.377 Å · 최대 2.49 (상한 2.5 에서 거부) |
| 쌍표 행 중 미대응 | 0 |

## 단백질 측은 이을 수 없다

| | AI3 | PDBbind |
|---|---|---|
| 원자 | 전원자 축소단위 3,818 | 포켓 중원자 580 |
| 잔기 색인 | 있음 (`residue_index`) | **정적 그래프 NPZ 에 없음** |

→ MD 는 에지가 아니라 **리간드 원자 노드 특징 15열**로 들어간다. 단백질 파트너는
원자별로 집계한다(접촉 수·최소거리·거리 표준편차=국소 유연성·수소결합 점유).
얻는 것은 리간드 원자별 동역학, 잃는 것은 "어느 단백질 잔기와" 라는 정보다.

## 양성 대조 (검사가 실제로 도는지)

`ligand_atom_map.self_match_control` — 자기 자신과 맞추면 항등 순열이 반드시 나와야
하고, 중원자가 2개 이상인데 결합이 0개면 중단한다.

★ 이 대조가 없어서 **거짓 성공을 한 번 통과시켰다.** `ligand_bond_index` 는 리간드
**국소** 색인(0..n_ligand−1)인데 전역 색인으로 다뤄 56개 결합이 전부 버려졌고, 결국
원자만 있고 결합이 없는 그래프끼리 원소 개수만 맞춰 "동형사상 50/50 성공" 이라는
무의미한 값이 나왔다. 1a28(비대칭 스테로이드)의 자기동형사상이 정확히 **1개** 나오는지가
지금의 확인 기준이다.
