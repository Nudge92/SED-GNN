# Phase 1 통일 점수판 — 회차를 구분한 성적표

`scripts/phase1_scoreboard.py` 산출. 학습·튜닝은 다시 하지 않았고 **기존 예측 parquet 만** 읽었다.

## 1. 입력 (무엇을 읽었나)

회차를 합치지 않는 이유: 같은 `static_ligand_md` 라도 복제본 1개 피처로 학습한 것과 3개로 학습한 것은 **다른 모델**이다. 한 숫자로 섞으면 어느 쪽인지 말할 수 없다.

| run | family | feature_store | path | mtime | sha256_16 | rows | n_models | n_seeds | folds | status |
|---|---|---|---|---|---|---|---|---|---|---|
| tab_r1 | tabular | pdbbind_all | artifacts/models/pdbbind_all/cold_protein/predictions.parquet | 2026-11-29 15:42 | 7bd7387ca62386f7 | 212100 | 14 | 3 | external_test,test,train,val | 읽음 |
| tab_r3 | tabular | pdbbind_all_r3 | artifacts/models/pdbbind_all_r3/cold_protein/predictions.parquet | 2026-11-30 17:31 | ba6f4d57a85b0928 | 212100 | 14 | 3 | external_test,test,train,val | 읽음 |
| gnn_3seed | gnn | pdbbind_all | artifacts/models/pdbbind_all/cold_protein/distill_predictions.parquet | 2026-11-30 16:36 | 8e183b62b73faf76 | 44340 | 6 | 3 | external_test,test,train,val | 읽음 |
| gnn_ladder | gnn | pdbbind_all | artifacts/models/pdbbind_all/cold_protein/gnn_predictions__static_gnn_f025.parquet | 2026-11-29 12:08 | face3bcb4cf2f006 | 2262 | 1 | 1 | external_test,test,train,val | 읽음 |
| gnn_ladder | gnn | pdbbind_all | artifacts/models/pdbbind_all/cold_protein/gnn_predictions__static_gnn_f050.parquet | 2026-11-29 12:17 | 866d7491f0ae18e6 | 2865 | 1 | 1 | external_test,test,train,val | 읽음 |
| gnn_ladder | gnn | pdbbind_all | artifacts/models/pdbbind_all/cold_protein/gnn_predictions__static_gnn_f100.parquet | 2026-11-29 12:27 | 159496c1dc6b7dc3 | 4070 | 1 | 1 | external_test,test,train,val | 읽음 |
| gnn_1seed | gnn | pdbbind_all | artifacts/audit/20261129_distill/distill_predictions.parquet | 2026-11-30 00:08 | 2338d01a2650e115 | 14780 | 6 | 1 | external_test,test,train,val | 읽음 |
| gnn_attention | gnn | pdbbind_all | artifacts/audit/20261130_gnn/attention/distill_predictions.parquet | 2026-11-30 09:34 | 2e43c75d2a9ca90f | 11460 | 4 | 1 | external_test,test,train,val | 읽음 |
| tuned | tabular_tuned | pdbbind_all | artifacts/audit/20261130_tuning/tuned_predictions.parquet | 2026-11-30 08:54 | ea7db49ce1e64d2e | 19920 | 4 | 3 | external_test,test,val | 읽음 |

부트스트랩 재표본 2,000회 · 군집 = `protein_group` (행이 아니라 단백질 군집을 재표본한다).

## 2. external_test 순위 (가장 방어 가능한 축)

external 107개는 train 과 리간드 Tanimoto 1.0 **0건** · 단백질 identity ≥0.9 **0건**이다. ★ 단 이 집합은 이미 여러 번 들여다봤으므로 **새로운 독립 테스트셋이 아니다.**

| # | 모델 | 회차 | MAE(예측평균) | 95% CI | 시드별 MAE | 시드 폭 | n |
|---|---|---|---|---|---|---|---|
| 1 | `tuned_static` | tuned | **1.2176** | [1.034, 1.427] | 1.1835;1.2643;1.2105 | 0.081 | 107 |
| 2 | `tuned_static_energy` | tuned | **1.2176** | [1.034, 1.427] | 1.1835;1.2643;1.2105 | 0.081 | 107 |
| 3 | `tuned_static_md` | tuned | **1.2176** | [1.034, 1.427] | 1.1835;1.2643;1.2105 | 0.081 | 107 |
| 4 | `tuned_static_md_energy` | tuned | **1.2354** | [1.045, 1.456] | 1.2024;1.2297;1.2780 | 0.076 | 107 |
| 5 | `static_ligand` | tab_r1 | **1.2366** | [1.051, 1.448] | 1.2217;1.2574;1.2393 | 0.036 | 107 |
| 6 | `static_ligand` | tab_r3 | **1.2366** | [1.051, 1.448] | 1.2217;1.2574;1.2393 | 0.036 | 107 |
| 7 | `static_ligand_md` | tab_r3 | **1.2456** | [1.054, 1.460] | 1.2645;1.2258;1.2586 | 0.039 | 107 |
| 8 | `static_ligand_energy_SHUFFLED` | tab_r3 | **1.2544** | [1.064, 1.466] | 1.2483;1.2684;1.2472 | 0.021 | 107 |

## 3. test 순위 (탐색적 — 유사도 오염 있음)

test 757개 중 train 과 리간드 Tanimoto 1.0 이 159건 · 단백질 identity ≥0.9 가 45건이다. 그래서 test 순위는 **탐색적**으로만 읽는다.

| # | 모델 | 회차 | MAE(예측평균) | 95% CI | 시드별 MAE | 시드 폭 | n |
|---|---|---|---|---|---|---|---|
| 1 | `tuned_static` | tuned | **1.0773** | [0.995, 1.160] | 1.0700;1.0946;1.0821 | 0.025 | 757 |
| 2 | `tuned_static_energy` | tuned | **1.0773** | [0.995, 1.160] | 1.0700;1.0946;1.0821 | 0.025 | 757 |
| 3 | `tuned_static_md` | tuned | **1.0773** | [0.995, 1.160] | 1.0700;1.0946;1.0821 | 0.025 | 757 |
| 4 | `static_ligand_md` | tab_r3 | **1.0884** | [0.998, 1.178] | 1.0989;1.0850;1.0959 | 0.014 | 757 |
| 5 | `tuned_static_md_energy` | tuned | **1.0889** | [1.000, 1.177] | 1.0795;1.0996;1.1045 | 0.025 | 757 |
| 6 | `static_ligand_energy_SHUFFLED` | tab_r3 | **1.0941** | [1.004, 1.182] | 1.1052;1.0965;1.0898 | 0.015 | 757 |
| 7 | `static_ligand` | tab_r1 | **1.0952** | [1.004, 1.186] | 1.0982;1.1085;1.0911 | 0.017 | 757 |
| 8 | `static_ligand` | tab_r3 | **1.0952** | [1.004, 1.186] | 1.0982;1.1085;1.0911 | 0.017 | 757 |

## 4. 시드 산포 vs 회차 차이

효과를 주장하려면 **시드 폭보다 커야** 한다. 아래는 회차별 시드 폭(test, cohort=full).

| run | family | n | median | max |
|---|---|---|---|---|
| gnn_3seed | gnn | 6 | 0.0622 | 0.1627 |
| tab_r1 | tabular | 14 | 0.0101 | 0.0345 |
| tab_r3 | tabular | 14 | 0.0091 | 0.0253 |
| tuned | tabular_tuned | 4 | 0.0246 | 0.0249 |

## 5. 읽을 때의 제한

1. 회차 간 MAE 차이는 **짝 비교가 아니다** — 유의성은 `compare_replica_features.py`(저장소끼리)와 `seed_spread.py`(시드별)가 낸다.
2. 유의하지 않다는 것은 **효과가 없다는 증명이 아니다.** 이 표의 n 은 external 107 · test 757 이고, 그 크기로 검출할 수 있는 차이에는 하한이 있다.
3. `gnn_ladder` 는 시드 1개다. 시드 폭을 낼 수 없으므로 다른 회차와 같은 자신감으로 읽으면 안 된다.
