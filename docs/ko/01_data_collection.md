# 1단계 — 데이터 수집

| | |
|---|---|
| **입력** | 사용자가 보유한 PDBbind v2020 / CASF-2016 로컬 사본, 공개 데이터셋 공식 페이지 |
| **처리** | 용량·라이선스·실제 스키마 확인 → 어댑터 작성 → 정규 테이블 변환 |
| **출력** | `data/processed/<name>/{systems, affinity, trajectories, frames, frame_energies}.parquet`, `join_audit.parquet`, `exclusions.parquet`, `coverage.json` |
| **명령** | `python -m sedgnn inspect-data` → `python -m sedgnn prepare` |

---

## 1.1 왜 "수집"을 따로 떼어 놓았나

이 단계에서 틀리면 뒤의 모든 숫자가 조용히 틀린다. 그래서 두 가지 원칙만 지킨다.

1. **공식 페이지에 적힌 것만 적는다.** 적혀 있지 않으면 "페이지에 없음"이라고 쓴다.
   용량을 추정해서 적지 않는다.
2. **다운로드 전에 용량과 이용 조건을 먼저 보고한다.** 승인 없이 대용량을 받지 않는다.

측정 결과는 전부 [`data_sources.md`](data_sources.md)에 있다. 이 문서는 "그래서 무엇을
어떻게 읽었나"를 설명한다.

## 1.2 지금 쓰고 있는 데이터 (다운로드 0 GB)

| 데이터 | 실측 용량 | 내용 | 역할 |
|---|---|---|---|
| PDBbind v2020 refined | 2.6 GiB (21,277 파일) | 5,316 복합체 | **학습·평가 본체 (3단계)** |
| PDBbind v2020 general(other-PL) | 7.4 GiB | 14,127 복합체 | **학습셋 확장 (4단계)** |
| CASF-2016 | 11 GiB | core set 285개 + 도킹 decoy | **외부 평가셋 (ID 목록만)** |

사용자가 이미 받아 둔 사본을 읽는다. 경로는 코드에 박지 않고 환경변수로 주입한다.

```bash
export SEDGNN_PDBBIND_ROOT=.../PDBbind_v2020_refined
export SEDGNN_PDBBIND_INDEX=.../index/INDEX_refined_data.2020
export SEDGNN_CASF_CORESET=.../CASF-2016/power_scoring/CoreSet.dat
# 4단계(전체 세트)에서 추가로:
export SEDGNN_PDBBIND_GENERAL_ROOT=.../PDBbind_v2020_other_PL
export SEDGNN_PDBBIND_INDEX=.../index/INDEX_general_PL_data.2020   # ★ general 색인
```

### 두 세트를 하나의 색인으로 읽는 구조 (4단계)
PDBbind는 general set을 "other-PL"로 배포한다 = **general 빼기 refined**. 그리고
`INDEX_general_PL_data.2020`은 19,443개 **전부**를 담고 있다. 즉 색인은 하나, 구조
디렉터리만 둘이다.

| | 디렉터리 | 복합체 수 |
|---|---|---|
| refined | `refined-set/` | 5,316 |
| general(other) | `v2020-other-PL/` | 14,127 |
| | **합계** | **19,443** = 색인 행 수와 정확히 일치 |

두 디렉터리가 **서로소임을 적재 시점에 검증한다**. 같은 PDB ID가 양쪽에 있으면
에러를 던진다 — 어느 사본을 쓸지 추측하면 중복 시스템이 systems 테이블에 두 번
들어가고 모든 분할 fold에 한 번씩 들어간다. (실측: 겹침 0개. 겹쳐 보이는 `index`,
`readme`는 4글자 디렉터리가 아니라서 애초에 복합체로 세지 않는다.)

어느 세트에서 왔는지는 `source_version`(`v2020/refined-set` 또는
`v2020/v2020-other-PL`)에 남긴다. 이건 기록용이 아니라 **실제 공변량**이다:
refined는 큐레이션된 부분집합(해상도·친화도 기준이 더 엄격)이라 "refined vs general"은
평가에서 조건으로 걸 수 있는 데이터 품질 축이다.

## 1.3 PDBbind를 실제로 어떻게 읽나

복합체 하나의 디렉터리는 이렇게 생겼다 (실측):

```
refined-set/1a30/
  1a30_protein.pdb   ← 단백질 전체. 서열 추출에만 쓴다
  1a30_pocket.pdb    ← 포켓만. 정적 Feature 계산에 쓴다
  1a30_ligand.sdf    ← 리간드
  1a30_ligand.mol2   ← 리간드(다른 포맷)
```

색인 한 줄은 이렇게 생겼다 (**형식만** — 실제 측정값은 적지 않는다):

```
<PDB코드>  <해상도>  <공개연도>  <-logKd/Ki>  <Kd/Ki=값>   // <참고문헌> (<리간드>)
```

> ★ **2026-12-01 정정** — 여기에 실제 색인 행 하나가 측정값까지 그대로 적혀 있었다.
> PDBbind 의 개별 실험 친화도는 재배포 허가가 확인되지 않았으므로 **제거**했다
> (가렸다는 이유로 허용 판단하지 않는다). 검사: `scripts/verify_public_no_labels.py`

### 친화도를 두 번 읽는다
`Kd=10mM` **토큰을 직접 다시 파싱**해서 M 단위로 바꾸고 pKd = −log10(Kd[M])을 계산한다.
PDBbind가 제공하는 `-logKd/Ki` 열은 **검증용으로만** 쓴다.

- 50개 표본에서 50/50이 0.15 이내 일치 (`plog_mismatch` 플래그 0건)
- CASF-2016의 `logKa` 열과도 285/285가 **최대 차이 0.005**로 일치

즉 우리 파서는 서로 독립인 두 출처와 일치한다. 이게 "읽기가 맞다"는 유일한 근거다.

### 엔드포인트를 합치지 않는다
`Kd → pKd`, `Ki → pKi`, `IC50 → pIC50`으로 **분리해서** 저장한다.
PDBbind가 `-logKd/Ki`라는 한 열로 섞어 놓았다고 해서 우리도 섞으면,
서로 다른 실험량을 같은 타깃으로 학습하게 된다.

실측 (500개 표본): pKd 224개, pKi 273개, pIC50 3개.

### ★ 검열(censoring) 방향
`Kd>10mM`은 **약한** 결합이다. pKd = −log10이므로 pKd는 2보다 **작다**.
pX는 X의 감소함수라서 부등호가 뒤집힌다.

처음 구현에서 농도 쪽 부등호를 그대로 p값에 붙여 저장했다 → 모든 검열 레코드가
반대를 가리켰다. 지금은 `relation`(p값 기준)과 `relation_space`(어느 양에 대한 관계인지),
`raw_measurement`(원문)를 모두 남긴다.

### 온도·pH를 만들어 넣지 않는다
PDBbind는 항목별 온도·pH를 제공하지 않는다. 따라서 `temperature_k = null`,
`temperature_assumed = false`로 둔다. 298.15 K를 가정해 ΔG로 바꾸지 않는다.
(바꾸려면 `units.standard_delta_g`가 온도를 **반드시 인자로 요구**하고,
가정값이면 그렇게 표시해야 한다.)

## 1.4 CASF-2016을 외부 평가셋으로 쓰는 방법

**CASF에서 가져오는 것은 PDB ID 285개 목록뿐이다.** 구조와 친화도는 전부 PDBbind에서 읽는다.

이유: 같은 core set 리간드가 두 배포본에서 **다른 화학 상태**로 들어 있다.
CASF 쪽 SDF는 X-TOOL이 쓴 비표준 V2000이고 수소가 명시되어 있다. 그래서 같은 분자인데도
지문이 달라지고, 한쪽에서 test 리간드를 읽고 다른 쪽에서 학습 pool 리간드를 읽으면
**누수율이 파일 출처의 산물로 나온다.** ID만 가져오면 이 함정이 아예 생기지 않는다.

CASF의 `logKa` 열은 버리지 않고 **우리 파서를 교차검증하는 데만** 쓴다(§1.3).

예약 규칙: 이 285개와 **단백질 군집이나 리간드 군집을 공유하는 시스템은 학습에서 전부
제외**된다. 한 복합체에 리간드 인스턴스가 여러 개면 전부 예약한다 — 하나는 빼고 하나로
학습하면 그게 누수다.

## 1.5 MD·에너지 데이터 (미보유, 승인 대기)

공식 페이지 확인 결과 중 **설계에 직접 영향을 주는 사실**:

> AI3/PLAS **V2에서도 에너지 "성분"은 평균값만** 제공한다. 시계열로 제공되는 것은
> 총 결합친화도뿐이다.

따라서 AGENTS.md §6.3이 요구한 "프레임 정렬된 성분 시계열"은 그 데이터로 **만들 수 없다.**
우리 코드는 이 경우 성분을 `level='replica'`로 저장하고, 설계대로 분산·분위수·
성분 간 공분산 산출을 **거부**한다.

용량: V1 10.4 GiB / V2 1.2 TiB / V3 10.7 TiB. 200 GB 예산에서는 V2 전체가 불가능하다.
제안은 [`data_sources.md` §3](data_sources.md)에 적었다 — **V1(10.4 GiB)부터**.

## 1.6 이 단계의 출력물

```
data/processed/pdbbind_500/
  systems.parquet         ← 시스템 1행씩 (단백질 구조체 + 리간드 인스턴스)
  affinity.parquet        ← 측정 1행씩 (assay_id)
  trajectories.parquet    ← 비어 있음 (PDBbind는 MD 없음)
  frames.parquet          ← 비어 있음
  frame_energies.parquet  ← 비어 있음
  systems_side.parquet    ← 사슬별 서열 (군집화용)
  exclusions.parquet      ← 제외된 항목과 사유
  join_audit.parquet      ← 무엇을 짝지었고 무엇을 왜 안 짝지었나
  coverage.json           ← 집계
  run_manifest_prepare.json ← 설정 해시·git revision·패키지 버전·하드웨어
```

`system_id`는 `pdbbind:<pdb_id>:<ligand_comp_id>` 형태다. **PDB ID 하나로는 부족하다** —
한 구조에 리간드 인스턴스가 여러 개일 수 있다.
