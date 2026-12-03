# 데이터 출처 기록 (AGENTS.md §3)

> 규칙: **공식 페이지에 적힌 것만 적는다.** 적혀 있지 않은 것은 "페이지에 없음"이라고 쓴다.
> 추정치를 사실처럼 적지 않는다. 다운로드는 사용자 승인 후에만 한다.

최종 확인: 2026-11-29

---

## 1. PDBbind v2020 — 보유 중, 다운로드 불필요

| 항목 | 값 |
|---|---|
| 공식 URL | https://www.pdbbind-plus.org.cn/ |
| 로컬 경로 | `~/다운로드/PDBbind_v2020_refined`, `~/다운로드/PDBbind_v2020_plain_text_index`, `~/다운로드/PDBbind_v2020_other_PL` |
| 실측 용량 | refined 2.6 GiB (21,277 파일) / index 13 MB / general 7.4 GiB |
| 복합체 수 | refined-set 디렉터리 5,318개, 색인 레코드 5,316개 (실측) |
| 접근 조건 | 등록 필요. 사용자가 이미 받아 둔 사본을 읽는다. |
| **재배포** | **금지로 간주.** 공개 GitHub에 데이터 파일을 넣지 않는다. `.gitignore`가 `data/`를 전부 제외한다. |

### 실제 스키마 (실측)
복합체별 디렉터리 `refined-set/<pdb_id>/`:
- `<pdb_id>_protein.pdb` — 단백질 전체 (서열 추출용)
- `<pdb_id>_pocket.pdb` — 포켓만 (정적 Feature 계산용)
- `<pdb_id>_ligand.sdf`, `<pdb_id>_ligand.mol2` — 리간드

색인 `index/INDEX_refined_data.2020` 열 구성(헤더 주석 기준):
`PDB code, resolution, release year, -logKd/Ki, Kd/Ki, reference, ligand name`

예시 행 (**형식만** — 실제 측정값은 적지 않는다):
```
<PDB코드>  <해상도>  <공개연도>  <-logKd/Ki>  <Kd/Ki=값>   // <참고문헌> (<리간드>)
```

> ★ **2026-12-01 정정 — 여기에는 실제 색인 행 하나가 그대로 적혀 있었다**
> (PDB 코드 + 측정 -logKd + Kd 값). 형식을 보여주는 데 실측값은 필요하지 않고,
> PDBbind 의 **개별 실험 친화도는 재배포 허가가 확인되지 않았다**. 그래서
> 자리표시로 바꿨다. 익명화가 아니라 **제거**다 — 가렸다는 이유로 재배포가
> 허용된다고 판단하지 않는다. 검사: `scripts/verify_public_no_labels.py`

### 단위와 처리
- `Kd=10mM` 토큰을 **직접 다시 파싱**해서 M 단위로 변환하고 pKd = −log10(Kd[M])을 계산한다.
- PDBbind가 제공하는 `-logKd/Ki` 열은 **검증용으로만** 쓴다. 50개 표본에서 50/50이
  0.15 이내로 일치했다(`plog_mismatch` 플래그 0건).
- `Kd` → `pKd`, `Ki` → `pKi`, `IC50` → `pIC50`으로 **분리**한다. 합치지 않는다.
- 온도·pH는 **PDBbind가 항목별로 제공하지 않는다.** 따라서 `temperature_k = null`,
  `temperature_assumed = false`로 둔다. 298.15 K를 넣어 ΔG로 바꾸지 않는다.
- MD·에너지: **없음.**

### 제외 기준 (코드에 구현됨)
구조 파일 부재 / 친화도 토큰 파싱 실패 / 리간드 4경로 모두 실패 /
지원하지 않는 원소 / 리간드-단백질 최소거리 < 1.85 Å(**공유결합 리간드 의심 → 제외**) /
최소거리 > 6.0 Å(포켓에 리간드가 없음) / 단백질 서열 없음.
제외 사유는 `exclusions.parquet`에 전부 남긴다.

---

## 2. CASF-2016 — 보유 중, 외부 평가셋 후보

| 항목 | 값 |
|---|---|
| 로컬 경로 | `~/Project/binding_affinity/data/raw/CASF-2016` |
| 실측 용량 | 11 GiB |
| 내용 | `coreset`, `decoys_docking`, `decoys_screening`, `power_*` |
| 용도 | 외부 평가. **학습 전에 격리하고, 같은 단백질/리간드 군집을 전부 학습에서 제외한다.** |

주의(이전 프로젝트에서 실측된 함정): CASF 배포본의 리간드 SDF는 X-TOOL이 쓴 비표준
V2000으로, 같은 분자를 PDBbind 쪽에서 읽을 때와 지문이 달라진다. 누수 감사를 하려면
**양쪽 리간드를 같은 출처에서 읽어야** 한다. 아직 연결하지 않았다.

---

## 3. AI3 / PLAS (AWS Open Data) — 미보유, 승인 필요

읽은 페이지: https://registry.opendata.aws/ai3/ , https://devalab.in/AI3.html

| 항목 | 페이지에 적힌 값 |
|---|---|
| S3 버킷 | `s3://ai3data` (ARN `arn:aws:s3:::ai3data`), 리전 `us-east-1` |
| 접근 | `aws s3 ls --no-sign-request s3://ai3data/` — AWS 계정 불필요 |
| requester-pays | **페이지에 없음** |
| 복합체 수 | "about 20,000 protein-ligand complexes" |
| 관리 | IIIT Hyderabad (devalab@iiit.ac.in), "Not updated" |
| 라이선스 | https://devalab.in/assets/files/AI3-LICENSE.pdf 로 링크. **PDF 본문을 아직 읽지 못했다. 다운로드 전에 반드시 직접 읽어야 한다.** |
| 인용 요구 | "AI3 Protein-Ligand Binding Affinity Dataset was accessed on DATE from https://registry.opendata.aws/ai3." |
| **재배포 허용 여부** | **확인 못 함** (라이선스 PDF 미독). 확인 전에는 공개 저장소에 넣지 않는다. |

### 버전별 용량 (페이지 명시값)
| 버전 | 용량 | 내용 (페이지 표현) |
|---|---|---|
| Version 1 | **10.4 GiB** | 초기 구조 + 평균 결합친화도 + **평균 에너지 성분** |
| Version 2 | **1.2 TiB** | 5개 궤적(총 200 snapshot) + 가장 가까운 물 2분자 + **친화도 시계열** + 평균 에너지 성분 |
| Version 3 | **10.7 TiB** | 완전 용매화된 복합체의 5개 궤적(총 200 snapshot) + 친화도 시계열 + 평균 에너지 성분 |

형식: 좌표는 "pdb) in tar.gz files", 에너지는 CSV.

### ★★ 정정 (2026-11-29, 버킷을 직접 보고) — 앞 문단은 틀렸다

이 절에는 원래 **"V2에서도 에너지 성분은 평균값이고, 시계열은 총 결합친화도뿐"**이라고
적혀 있었다. **틀렸다.** 프로젝트 페이지의 산문만 읽고 적은 것이고, 버킷을 직접 열어
보니 성분별·복제본별 CSV 가 따로 있다.

| 실제 객체 | 크기 | 내용 |
|---|---|---|
| `version1/BFE_data/average_energy.csv` | 0.7 MB | 16,000행 × `DELTA_TOTAL, VDWAALS, EEL, EPB, ENPOLAR` **평균** |
| `version2/BFE_data/model{0..4}/{BFE,EEL,ENPOLAR,EPB,VDWAALS}.csv` | 각 5 MB | 16,000행 × **프레임 0~39** |
| `version1/<pdbid>.tar.gz` | ~0.66 MiB | 초기 용매화 구조 PDB 1개 (수소 포함) |
| `version2/<pdbid>.tar.gz` | ~78 MiB | 궤적 |

5 복제본 × 40 프레임 = **200 snapshot**. 페이지의 "5 trajectories, total 200 snapshots"와
맞는다.

**결과적으로 AGENTS.md §6.3 의 "프레임 정렬된 성분 시계열"은 가능하다.** 그리고 비용이
전혀 다르다: 궤적 1,213 GiB 를 받지 않고 **CSV 125 MB** 만으로 성분 시계열을 얻는다.

### ★ 선택 다운로드 가능 (이것도 "미확인"이었다)
객체가 복합체 단위(`version{1,2}/<pdbid>.tar.gz`)로 분리돼 있다. 우리 18,308개와 겹치는
것은 **7,278개(39.8%)** 이고, 그만 받으면 V1 은 4.62 GiB, V2 는 539 GiB 다.

### 받은 것 / 안 받은 것 (2026-11-29)
| | 용량 | 상태 |
|---|---|---|
| 에너지 CSV 26개 (V1 평균 + V2 성분 시계열) | 118 MB | ✅ 받음 |
| V1 구조 (겹치는 7,278개) | 4.62 GiB | ✅ 받음 |
| V2 궤적 | 복합체당 78 MiB | ⬜ 미수령 — MD **구조** Feature 가 필요할 때만 |
| V3 | 10.7 TiB | ⬜ 계획 없음 |

### 라이선스 (PDF 직접 읽음) — `data/raw/ai3/NOTICE.md`
AI3 License v1.0, Apache 2.0 계열. **재배포 허용**(§3), 저작권·귀속 고지 유지 조건.
§9 인용 의무 3건.

**★★ 라이선스 본문이 이 데이터를 일관되게 "synthetic data"(계산 생성 데이터)라고 부른다.**
친화도는 MM-PBSA 계산값이다. 따라서 이 저장소에서 AI3 는 **Feature 로만** 쓰고 라벨은
PDBbind 실험값만 쓴다 — AGENTS.md §7D 의 "No pseudo experimental affinity from MM-PBSA"와
같은 요구다. 우리 스키마의 `is_synthetic`(이 저장소가 지어낸 fixture)과는 다른 개념이라
AI3 는 `is_synthetic=False` 이고 출처로 계산 유래를 구분한다.

### 데이터 자체 검증 (받은 뒤 실측)
| 검사 | 결과 |
|---|---|
| 25개 CSV 모양·Pdbid 집합 | 전부 16,000 × 41, 동일 |
| 성분합 = 총합 (프레임 단위) | 640,000칸 중 0.01 초과 **0칸** (최대차 0.002) |
| 200프레임 평균 = `average_energy.csv` | 상관 **1.000000**, 최대차 0.001 |

마지막 줄은 평균 파일이 독립 정보가 아님을 뜻하고, 동시에 `model0..4 × frame0..39` 구조를
데이터 스스로 확인해 준다.

### ★ 아직 확인 못 한 것
CSV 의 열 `0..39`가 궤적의 어느 프레임인지, `model0..4`가 어느 복제본 파일인지에 대한
**문서를 못 봤다.** 증거 없이 묶으면 AGENTS.md 가 금지한 잘못된 MD–에너지 매핑이다.
확인 전까지 성분 시계열은 `level='replica'` 로만 쓴다.

### 페이지와 실제가 다른 점
- 페이지 "about 20,000 complexes" → 실제 객체 **16,000개**.
- 페이지 "에너지는 CSV" → 맞다. 단 tar.gz 안이 아니라 `BFE_data/` 에 따로 있다.

## 4. MISATO — 미보유, 현재 계획에서는 보류

읽은 페이지: https://github.com/t7morgen/misato-dataset , https://zenodo.org/record/7711953

| 항목 | 페이지에 적힌 값 |
|---|---|
| 복합체 수 | MD 16,972개 ("10 ns each"), QM 리간드 19,443개 |
| 파일 | `MD.hdf5` **132.8 GB** / `QM.hdf5` 343.1 MB / 전자밀도 5.7 GB / 토폴로지·restart 54.3 GB (Zenodo 합계 193.2 GB) |
| 다운로드 | `wget -O data/MD/h5_files/MD.hdf5 https://zenodo.org/record/7711953/files/MD.hdf5` |
| 선택 다운로드 | **불가.** MD는 132.8 GB 단일 파일. 복합체별 다운로드가 페이지에 없음 |
| 라이선스 | Zenodo: **CC BY 4.0** (저장소 코드는 LGPL-2.1; 데이터에 적용되는지는 페이지에 없음) |
| 에너지 | **페이지에 없음.** MM-PBSA나 프레임별 에너지 성분 언급 없음 |
| 복합체당 프레임 수·복제본 수 | **페이지에 없음** |

### 판단
- 단일 132.8 GB 파일이라 "필요한 복합체만 선택 다운로드"가 불가능하다.
  200 GB 예산 안에는 들어가지만, **3,000~5,000개만 쓰려는 목적에 비해 전송량이 낭비**다.
- 에너지 성분이 제공되지 않으므로 AGENTS.md §6.3의 에너지 축을 채우지 못한다.
- 따라서 **AI3/PLAS를 먼저 확인하고, MISATO는 MD 전용 보강이 필요할 때 재검토**한다.
- CC BY 4.0이면 재배포 자체는 허용되지만, 132.8 GB를 GitHub에 넣는 것은 비현실적이다.
  공개 저장소에는 **코드와 집계 결과만** 올린다.

---

## 5. 공개 저장소에 넣을 것 / 넣지 않을 것

| 넣는다 | 넣지 않는다 |
|---|---|
| 소스코드, 설정, 테스트 | 모든 원본 데이터셋 파일 |
| 분할 manifest(JSON, system_id 목록) | PDBbind/CASF 구조·색인 파일 |
| 집계 지표·보고서·그림 | 궤적, HDF5, 좌표 |
| 합성 fixture **생성기** | 합성 fixture **출력물** (seed로 재생성 가능) |
| `docs/` 문서 | 원본에서 복사한 텍스트 |

`.gitignore`가 `data/`, `artifacts/features/`, `artifacts/models/`, `artifacts/reports/`를
제외한다. 분할 manifest(`artifacts/splits/`)만 예외로 추적한다 — 재현성의 핵심이고
system_id 목록뿐이어서 재배포 문제가 없다.

---

## 6. 재배포 조건 최종 점검 (2026-11-30) — TASKS v1.0 마지막 항목

점검 도구 **`scripts/check_redistribution.py`** (git 이 **추적 중인 파일만** 본다.
= 공개하면 함께 나가는 것). 위반이 있으면 **종료코드 1** 이라 CI 게이트로 쓸 수 있다.

### 6.1 결과 — 위반 3건을 찾았다

| 추적 파일 | 행 | 시스템 | 문제 열 |
|---|---|---|---|
| `artifacts/audit/20261129_distill/distill_predictions.parquet` | 14,780 | 4,070 | `y_true` |
| `artifacts/audit/20261130_gnn/live_backup_1seed_mean/distill_predictions.parquet` | 14,780 | 4,070 | `y_true` |
| `artifacts/audit/20261130_tuning/tuned_predictions.parquet` | 19,920 | 1,660 | `y_true` |

★ 노출되는 **(시스템, 실험 pKd) 고유 쌍 4,070개** = PDBbind 색인 19,443 레코드의
**20.9%**. 이것은 §5 가 "넣지 않는다"로 분류한 **PDBbind 색인의 내용 그 자체**다.
`.gitignore` 가 `data/` 와 `artifacts/{features,models,reports}/` 를 막고 있어서
안전하다고 적어 뒀는데, **`artifacts/audit/` 를 예외로 추적하기로 한 결정이
그 구멍을 열었다.** 예외를 둔 이유("판정의 근거를 남긴다")는 지금도 타당하지만,
예외 안에 라벨이 섞여 들어오는 것은 점검하지 않았다.

### 6.2 문제 아님으로 확인된 것

| 추적 대상 | 판단 |
|---|---|
| 분할 manifest (`artifacts/splits/*.json`) | ✅ `system_id` 목록 + 통계뿐 (키 검사 통과) |
| `pdbbind_all_registry.parquet` | ✅ `system_id` · `protein_group` · `ligand_group` 만 |
| 유사도 감사 CSV (`ligand_tanimoto_nearest`, `protein_cross_fold_*`) | ✅ 유사도 수치와 id 뿐 — SMILES·서열 없음 |
| 피처 통계 (`feature_stats.csv`) | ✅ 열 단위 집계 |
| AI3 에너지 | ✅ 라이선스상 재배포 허용. 단 저장소에 원본을 넣지 않는다 |

### 6.3 공개 전 절차 (아직 실행하지 않았다 — 원격 저장소가 없다)

```bash
python scripts/check_redistribution.py            # 점검 (위반 시 exit 1)
python scripts/check_redistribution.py --sanitize # 익명화
```

익명화는 `system_id` 를 salt 섞은 해시 12자로 바꾸고 `protein_group` 을 함께 넣는다.
→ **집계 수치와 군집 순열검정은 그대로 재현되고**, 어떤 PDB 항목의 친화도인지는
이을 수 없다. salt 는 `.redistribution_salt`(gitignore)에 남아 **로컬에서만** 복원
가능하다. 원본은 `artifacts/audit/_private_backup/`(gitignore)에 먼저 복사한다 —
`tuned_predictions.parquet` 은 **추적본이 유일본**이라 백업 없이 덮어쓰면 되돌릴 수 없다.

지금은 실행하지 않았다. 이 저장소에 **원격이 없어 공개된 적이 없고**(`git remote -v`
비어 있음), 익명화하면 로컬 감사에서 시스템 단위 추적이 불편해지기 때문이다.
**공개(= remote 추가·push) 직전에 반드시 돌린다.**
