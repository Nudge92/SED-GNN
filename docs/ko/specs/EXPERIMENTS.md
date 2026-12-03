# EXPERIMENTS — 비교 실험 사전 계획
v0.4 / **E0~E5 전부 실측 · 교사·학생 판정 완료** (v0.2 의 'E3~E5 공백' 해소)
변경 이력: CHANGELOG.md

## 가설 및 비교
H1: 정적 피처에 MD를 추가하면 일반화 성능이 개선된다. H2: 에너지 추가가 유효하다. H3: 두 정보의 통합이 단독 추가보다 유효하다.
| 실험 | 입력 |
|---|---|
| E0 | train median |
| E1 | ligand descriptors/fingerprint |
| E2 | static + ligand |
| E3 | static + ligand + MD |
| E4 | static + ligand + energy |
| E5 | static + ligand + MD + energy |
| 진단 | MD-only, energy-only, protein-only, missingness/source-only |
모두 동일한 완전 모달리티 교집합과 split에서 비교. 각 데이터 사용 가능 범위의 결과는 별도 표. XGBoost 동일 탐색 예산. 향상 없는 결과도 기록.

## 분할
라벨/프레임/replica/중복 구조는 시스템 단위로 묶는다. 단백질 sequence cluster 기반 cold protein을 주요 평가로 제안(30% identity 및 alignment coverage 설정을 데이터 조사 후 확정). cold ligand는 scaffold 그룹과 fingerprint 유사도 감사. cold both는 양쪽 그룹 중복을 제거하며 표본 수 보고. grouped random은 진단용. 초기 train/validation/test 70/15/15 목표, 그룹 때문에 달라지는 비율 보고. 평가 데이터는 모든 사전학습에서 제외. split manifest 고정, overlap assertion. train에서만 scaler/imputer/feature selection 학습. validation에서만 튜닝. test는 최종 비교. pKd 표본 부족 시 임의로 endpoint를 혼합하지 말고 범위 재검토.

## 지표 및 보고
주요 MAE(pKd), 보조 RMSE/Pearson/Spearman, 표본 수, 독립 그룹 수. 가능하면 3개 seed와 cluster bootstrap 신뢰구간, 동일 테스트 사례 paired error 차이. 상수 예측 상관계수는 정의 불가로 기록. 산점도, 잔차, 피처 그룹별 ablation, permutation importance(상관 피처 주의), 분자 크기/타깃별 오류, 실제 다운로드·처리 시간 및 메모리. 성능 기준을 임의로 정하지 않으며 재현성과 누출 없는 비교를 완료 조건으로 한다.

## 확장
Static GNN vs static XGBoost, Dynamic vs Static GNN, energy fusion vs dynamic-only, distilled vs non-distilled student. 동일 split 유지. 연구 결과가 확보되기 전에는 어떤 성능 향상도 주장하지 않는다.

---

# v0.2 추가 (2026-11-29) — 실험별 실행 가능 여부

| 실험 | 입력 | 실행 가능? | 이유 |
|---|---|---|---|
| E0 train median | — | ✅ | |
| E1 ligand | 리간드 서술자/지문 | ✅ | |
| E2 static + ligand | + 계면 기하 | ✅ | |
| E3 + MD | + MD 요약 | ❌ **차단** | 궤적 미보유 (V2 539 GiB, 승인 필요) |
| E4 + energy | + 계산 에너지 | 🔄 **이제 가능** | AI3 성분 CSV 수령. 교집합 7,278 |
| E5 + MD + energy | 둘 다 | ❌ 차단 | E3 와 같은 이유 |
| 진단 MD-only | | ❌ 차단 | |
| 진단 energy-only | | 🔄 이제 가능 | |
| 진단 protein-only / missingness / source-only | | ✅ | |

★ v0.1 까지 E3·E4·E5 는 "돌아갔지만" 해당 열이 전부 결측이라 **E2 와 같은 모델**이었다.
ΔMAE 가 정확히 0.000 으로 찍힌 것은 성능이 같아서가 아니라 **같은 모델이라서**다.

## 완전 모달리티 교집합
v0.1 은 "모두 동일한 완전 모달리티 교집합에서 비교" 를 요구한다. 에너지가 들어오면
그 교집합은 **7,278개**(PDBbind ∩ AI3)이고, 여기서 다시 CASF 예약·pKd 필터를 통과한
것만 남는다. `complete_case` 코호트가 이 역할을 한다.

## 사전 관측 (모델 아님, 서술 통계)
AI3 MM-PBSA 평균 ΔG vs PDBbind 실험 pKd, n=2,139:

| 성분 | Spearman | 리간드 크기 통제 후 |
|---|---|---|
| DELTA_TOTAL | −0.480 | **−0.332** (p=4e-56) |
| VDWAALS | −0.478 | −0.328 |
| ENPOLAR | −0.440 | −0.252 |
| EEL (정전기) | −0.042 | **+0.016 (p=0.47)** |
| EPB (극성 용매화) | +0.080 | **−0.007 (p=0.74)** |

겉보기 상관의 약 1/3 이 리간드 크기 효과다(DELTA_TOTAL↔크기 −0.693). 남는 신호는
전부 비극성 쪽이고 정전기 두 성분은 크기를 빼면 0 과 구분되지 않는다.
**군집 분할을 쓰지 않은 서술 통계다. H2 에 대한 판정은 E2 vs E4 쌍대 비교에서만 한다.**
`artifacts/reports/ai3_energy_vs_experiment.json`


---

# v0.4 추가 (2026-11-29) — 실측 결과

## E0~E5 (test MAE, 3 시드 평균, cold_protein)

| 실험 | 입력 | test MAE | v0.2 예상 |
|---|---|---|---|
| E0 | train median | 1.272 | ✅ |
| E1 | ligand | 1.183 | ✅ |
| **E2** | **static + ligand** | **1.099** ← 최고 | ✅ |
| E3 | + MD | 1.113 | v0.2 "차단" → **실행됨** |
| E4 | + energy | 1.106 | v0.2 "이제 가능" → **실행됨** |
| 음성대조 | energy 셔플 | **1.106** | |
| E5 | + MD + energy | 1.105 | v0.2 "차단" → **실행됨** |
| 진단 | MD only | 1.277 | |
| 진단 | energy only | 1.275 | |

### 가설 판정
- **H1 (MD 추가가 개선한다): 기각.** E2 1.099 → E3 1.113. 방향이 악화이고 CI 가 겹친다.
- **H2 (에너지 추가가 유효하다): 기각.** E2 1.099 → E4 1.106. 셔플 대조 1.106 과
  **차이 0.0006**. 에너지가 기여하는 것이 거의 없다는 직접 증거.
- **H3 (통합이 단독보다 유효하다): 기각.** E5 1.105 는 E2 와 구분되지 않는다.

진단 모델이 중요하다. MD only(1.277)·energy only(1.275)가 **기준선 1.272 보다 나쁘다.**
두 modality 는 단독으로 학습셋 중앙값을 못 이긴다.

## 확장 실험 — 교사·학생 (v0.1 "확장" 항목)

v0.1 은 "Static GNN vs static XGBoost, Dynamic vs Static GNN, energy fusion vs
dynamic-only, distilled vs non-distilled student" 를 요구했다. 네 비교를 같은 분할에서
실행했고, **각 비교에 같은 구조·시드를 쓰는 대조를 붙였다.**

| 변형 | 동적 | 에너지 | 역할 |
|---|---|---|---|
| `teacher_static` | ✗ | ✗ | **구조 대조** — 없으면 '동적 효과' 와 '교사 구조 효과' 가 섞인다 |
| `teacher_dynamic` | ✓ | ✗ | Dynamic GNN |
| `teacher_sed` | ✓ | ✓ | SED-GNN (+ 학생 2종) |
| `teacher_sed_SHUFFLED` | 섞음 | 섞음 | **음성 대조** |

### 판정 — 군집 순열검정 20,000회 + BH-FDR (비교 20건 중 6건 생존)

| 비교 | 범위 | fold | ΔMAE | p_BH | |
|---|---|---|---|---|---|
| ④ distilled vs non-distilled | 전체 | test | **−0.170** | 0.0005 | ★ |
| ⑤ 최고 학생 vs `static_ligand` | 전체 | test | +0.112 | 0.0005 | ★ |
| ⑤ 최고 학생 vs `static_ligand` | 전체 | external | +0.163 | 0.0110 | ★ |
| **① dynamic vs static 교사** | 전체 | external | **−0.210** | 0.0366 | ★ |
| ⑤ 최고 학생 vs `static_ligand` | MD보유 | external | +0.205 | 0.0366 | ★ |
| ④ distilled vs non-distilled | MD보유 | test | −0.197 | 0.0400 | ★ |
| ① dynamic vs static 교사 | MD보유 | external | −0.232 | 0.0757 | — |
| ② energy fusion vs dynamic-only | 4건 | | +0.029 ~ +0.049 | 0.09~0.90 | — |
| **③ 음성 대조** | 4건 | | −0.078 ~ +0.010 | 0.81~0.82 | — |

### ★★ ① 과 ③ 의 긴장 — 이것이 이번 회차의 핵심 결과

①: **동적 블록은 외부 셋에서 유의하게 개선한다.**
③: **그런데 동적 블록을 섞어도 성능이 같다.**

둘이 양립하는 해석은 하나다 — **MD 는 돕지만 원자 수준 해상도로 돕는 것이 아니다.**
시스템 수준 요약이면 충분하고, 어느 리간드 원자에 붙었는지는 무관하다.

이것은 음성 결과다. 리간드 원자 대응(동형사상, 2,565개 성공, 색인 join 0/50 발견)은
**잘못된 매핑을 막는 데는 필수였으나 예측 성능에는 기여하지 않았다.**

### 말할 수 없는 것
- ① 은 external 단일 fold(n=107, 군집 30)에서만 유의하다. test(n=757, 군집 322)는
  −0.022, p_BH 0.81. MD 보유분은 p_BH 0.076 으로 문턱 미달. **"MD 가 일반적으로
  돕는다" 는 주장 불가.**
- 동적 변형이 본 4,070 시스템 중 MD 블록 보유는 **980개(24%)** 뿐.
- 7개 모델을 다 만든 뒤의 최고 모델은 여전히 **E2 (static+ligand XGBoost, 1.099)** 다.
  어떤 GNN 변형도 이것을 이기지 못했다.

근거: `artifacts/reports/pdbbind_all/cold_protein/distill_verdicts_fdr.csv`,
`REPORT.md`, `artifacts/models/pdbbind_all/cold_protein/distill_summary.json`
