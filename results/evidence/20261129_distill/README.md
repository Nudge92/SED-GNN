# 2026-11-29 distill 회차 — 판정 근거

`artifacts/` 는 전부 .gitignore 대상이다(12 GB). 이 폴더만 예외로 커밋한다.
이유는 `artifacts/splits/` 와 같다 — **작고, 결론의 근거이고, 재실행하면 덮어쓰인다.**

| 파일 | 내용 |
|---|---|
| `distill_verdicts_fdr.csv` | 군집 순열검정 20,000회 + BH-FDR, 비교 20건 |
| `distill_summary.json` | 변형 4종 설정·노드 폭·에너지 열 수·inner fold 군집 분리 |
| `distill_predictions.parquet` | 교사 4변형 + 학생 2종의 fold별 예측 |
| `REPORT.md` | `evaluate` 가 생성한 보고서 |

## 한 줄 결론

7개 모델을 다 만든 뒤에도 **최고는 XGBoost `static_ligand` (test MAE 1.099)** 다.
MD 는 외부 셋에서 유의하게 돕지만(ΔMAE −0.210, p_BH 0.037) **음성 대조를 통과하지
못해** 원자 수준 해상도로 돕는다고는 말할 수 없다. 에너지는 어느 축에서도 기여하지
않는다. 증류는 작동한다(−0.170, p_BH 0.0005).

상세: `PROGRESS.md` §9, `SED-GNN_Development_Specs/CHANGELOG.md` v0.4.

---

## ⚠️ 2026-11-30 감사 결과 — 이 폴더의 `distill_verdicts_fdr.csv` 는 결함이 있다

**파일은 그 회차의 기록이므로 지우지 않는다.** 다만 그대로 인용하면 안 된다.

| 결함 | 내용 |
|---|---|
| `dMAE` 열 이름 | 값은 **군집평균**(군집별 Δae 평균의 평균)이지 ΔMAE 가 아니다. ①②④ 12행은 이 정의로 소수점 6자리까지 재현된다 |
| ③ 음성대조 부호 | 4행 전부 **부호가 반대**다(크기는 일치). 결론은 안 바뀐다 |
| ⑤ vs 표형최고 | 4행 **재현 불가.** 모델 23종 전수 탐색으로도 일치하는 정의가 없다 |
| **BH-FDR** | ⑤축을 고치면 **유의 6건 → 2건.** ① MD 효과가 0.0366 → **0.053** 으로 문턱 미달 |

정정된 판정: `artifacts/audit/20261130_final_audit/distill_verdicts_recomputed.csv`
재현: `python scripts/distill_verdicts_fdr.py --models … --features … --registry … --out …`
전체 감사: 저장소 루트 `FINAL_AUDIT.md`
