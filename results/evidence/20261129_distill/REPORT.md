# 평가 보고서 — 실험 데이터

- 엔드포인트: `pKd`
- 분할 방식: `cold_protein` (hash `66b97d606622`)
- seed: [0, 1, 2]
- fold 크기: {'external_test': 107, 'test': 757, 'train': 2410, 'val': 796}
- 모델 수: 14, 코호트: ['complete_case', 'full']

## Feature 커버리지

- 시스템 수: 18305
- Feature 열 수: 446
- modality 보유: `{'has_energy': 7278, 'has_fusion': 2580, 'has_ligand': 18305, 'has_md': 2580, 'has_protein_sequence': 18305, 'has_static': 18305}`
- 실패: 3

## Modality 사다리 (test fold)

| 모델 | 설명 | n | MAE | 95% CI | RMSE | Pearson | Spearman | 표적내 Spearman |
|---|---|---|---|---|---|---|---|---|
| `train_median` | 학습셋 중앙값 (하한) | 757 | 1.272 | [1.165, 1.394] | 1.617 | 0.000 | – | – |
| `source_only` | 출처 지시자만 (대조) | 757 | 1.288 | [1.181, 1.409] | 1.629 | – | – | – |
| `missingness_only` | 결측 패턴만 (대조) | 757 | 1.289 | [1.182, 1.410] | 1.629 | -0.044 | -0.106 | -0.096 |
| `protein_only` | 단백질 서열 조성만 | 757 | 1.301 | [1.182, 1.416] | 1.640 | 0.045 | 0.019 | -0.020 |
| `ligand_only` | 리간드 기술자 + ECFP4 | 757 | 1.183 | [1.086, 1.288] | 1.475 | 0.409 | 0.333 | 0.156 |
| `static_only` | 정적 계면 기하 | 757 | 1.168 | [1.073, 1.273] | 1.471 | 0.433 | 0.360 | 0.144 |
| `md_only` | MD 요약만 | 757 | 1.277 | [1.169, 1.387] | 1.600 | 0.198 | 0.125 | 0.078 |
| `energy_only` | 계산 에너지만 | 757 | 1.275 | [1.167, 1.390] | 1.602 | 0.180 | 0.119 | 0.036 |
| `static_ligand` | 정적 + 리간드 (기준) | 757 | 1.099 | [1.005, 1.192] | 1.394 | 0.508 | 0.419 | 0.215 |
| `static_ligand_md` | 정적 + 리간드 + MD | 757 | 1.113 | [1.018, 1.211] | 1.410 | 0.491 | 0.407 | 0.220 |
| `static_ligand_energy` | 정적 + 리간드 + 에너지 | 757 | 1.106 | [1.008, 1.204] | 1.406 | 0.496 | 0.417 | 0.205 |
| `static_ligand_energy_SHUFFLED` | 에너지 셔플 (음성 대조) | 757 | 1.106 | [1.007, 1.197] | 1.406 | 0.495 | 0.417 | 0.218 |
| `full_tabular` | 전체 (정적+리간드+MD+에너지+융합) | 757 | 1.105 | [1.014, 1.198] | 1.404 | 0.497 | 0.410 | 0.232 |
| `full_tabular_ridge` | 전체, 선형 Ridge | 757 | 1.253 | [1.162, 1.347] | 1.603 | 0.331 | 0.306 | 0.143 |

### 완전 modality 코호트 (complete_case)

모든 modality가 존재하는 시스템만 남긴 결과다. 'MD가 도움이 된다'는 주장이
'MD가 있는 시스템이 쉬웠다'는 주장과 섞이지 않게 분리한다.

| 모델 | n | MAE | 95% CI | Spearman |
|---|---|---|---|---|
| `train_median` | 159 | 1.400 | [1.145, 1.703] | – |
| `source_only` | 159 | 1.404 | [1.152, 1.700] | – |
| `missingness_only` | 159 | 1.404 | [1.152, 1.700] | – |
| `protein_only` | 159 | 1.423 | [1.165, 1.714] | 0.058 |
| `ligand_only` | 159 | 1.345 | [1.124, 1.604] | 0.248 |
| `static_only` | 159 | 1.337 | [1.119, 1.597] | 0.338 |
| `md_only` | 159 | 1.337 | [1.115, 1.595] | 0.316 |
| `energy_only` | 159 | 1.343 | [1.114, 1.607] | 0.307 |
| `static_ligand` | 159 | 1.295 | [1.082, 1.538] | 0.372 |
| `static_ligand_md` | 159 | 1.289 | [1.079, 1.527] | 0.334 |
| `static_ligand_energy` | 159 | 1.293 | [1.062, 1.546] | 0.379 |
| `static_ligand_energy_SHUFFLED` | 159 | 1.316 | [1.093, 1.575] | 0.358 |
| `full_tabular` | 159 | 1.294 | [1.054, 1.564] | 0.357 |
| `full_tabular_ridge` | 159 | 1.555 | [1.329, 1.788] | 0.258 |

## 기준 모델과의 쌍대 비교 (cluster bootstrap)

`delta < 0` 이면 해당 모델이 기준보다 낫다는 뜻이다(MAE 기준).
CI가 0을 포함하면 **차이를 주장하지 않는다**.

| 코호트 | 모델 | 지표 | delta | 95% CI | 0 제외 |
|---|---|---|---|---|---|
| complete_case | `energy_only` | mae | 0.044 | [-0.034, 0.143] | 아니오 |
| complete_case | `energy_only` | spearman_r | -0.064 | [-0.215, 0.042] | 아니오 |
| complete_case | `full_tabular` | mae | -0.006 | [-0.069, 0.066] | 아니오 |
| complete_case | `full_tabular` | spearman_r | -0.003 | [-0.116, 0.093] | 아니오 |
| complete_case | `full_tabular_ridge` | mae | 0.263 | [0.107, 0.468] | 예 |
| complete_case | `full_tabular_ridge` | spearman_r | -0.122 | [-0.263, 0.007] | 아니오 |
| complete_case | `ligand_only` | mae | 0.050 | [-0.022, 0.123] | 아니오 |
| complete_case | `ligand_only` | spearman_r | -0.127 | [-0.289, 0.017] | 아니오 |
| complete_case | `md_only` | mae | 0.036 | [-0.025, 0.111] | 아니오 |
| complete_case | `md_only` | spearman_r | -0.045 | [-0.161, 0.056] | 아니오 |
| complete_case | `missingness_only` | mae | 0.111 | [0.015, 0.201] | 예 |
| complete_case | `missingness_only` | spearman_r | – | [–, –] | 아니오 |
| complete_case | `protein_only` | mae | 0.123 | [0.017, 0.221] | 예 |
| complete_case | `protein_only` | spearman_r | -0.312 | [-0.517, -0.021] | 예 |
| complete_case | `source_only` | mae | 0.111 | [0.015, 0.201] | 예 |
| complete_case | `source_only` | spearman_r | – | [–, –] | 아니오 |
| complete_case | `static_ligand_energy` | mae | -0.008 | [-0.072, 0.062] | 아니오 |
| complete_case | `static_ligand_energy` | spearman_r | 0.014 | [-0.087, 0.100] | 아니오 |
| complete_case | `static_ligand_energy_SHUFFLED` | mae | 0.019 | [-0.020, 0.059] | 아니오 |
| complete_case | `static_ligand_energy_SHUFFLED` | spearman_r | -0.010 | [-0.072, 0.048] | 아니오 |
| complete_case | `static_ligand_md` | mae | -0.009 | [-0.047, 0.034] | 아니오 |
| complete_case | `static_ligand_md` | spearman_r | -0.038 | [-0.112, 0.022] | 아니오 |
| complete_case | `static_only` | mae | 0.040 | [-0.006, 0.082] | 아니오 |
| complete_case | `static_only` | spearman_r | -0.037 | [-0.124, 0.060] | 아니오 |
| complete_case | `train_median` | mae | 0.108 | [0.009, 0.206] | 예 |
| complete_case | `train_median` | spearman_r | – | [–, –] | 아니오 |
| full | `energy_only` | mae | 0.179 | [0.104, 0.251] | 예 |
| full | `energy_only` | spearman_r | -0.288 | [-0.389, -0.187] | 예 |
| full | `full_tabular` | mae | 0.007 | [-0.014, 0.027] | 아니오 |
| full | `full_tabular` | spearman_r | -0.008 | [-0.029, 0.012] | 아니오 |
| full | `full_tabular_ridge` | mae | 0.158 | [0.100, 0.220] | 예 |
| full | `full_tabular_ridge` | spearman_r | -0.118 | [-0.180, -0.058] | 예 |
| full | `ligand_only` | mae | 0.086 | [0.037, 0.137] | 예 |
| full | `ligand_only` | spearman_r | -0.085 | [-0.162, -0.015] | 예 |
| full | `md_only` | mae | 0.180 | [0.104, 0.251] | 예 |
| full | `md_only` | spearman_r | -0.288 | [-0.389, -0.179] | 예 |
| full | `missingness_only` | mae | 0.193 | [0.107, 0.272] | 예 |
| full | `missingness_only` | spearman_r | -0.530 | [-0.692, -0.381] | 예 |
| full | `protein_only` | mae | 0.200 | [0.118, 0.284] | 예 |
| full | `protein_only` | spearman_r | -0.415 | [-0.572, -0.270] | 예 |
| full | `source_only` | mae | 0.193 | [0.106, 0.271] | 예 |
| full | `source_only` | spearman_r | – | [–, –] | 아니오 |
| full | `static_gnn_f025` | mae | 0.141 | [0.079, 0.207] | 예 |
| full | `static_gnn_f025` | spearman_r | -0.196 | [-0.286, -0.113] | 예 |
| full | `static_gnn_f050` | mae | 0.129 | [0.069, 0.194] | 예 |
| full | `static_gnn_f050` | spearman_r | -0.158 | [-0.244, -0.076] | 예 |
| full | `static_gnn_f100` | mae | 0.139 | [0.069, 0.219] | 예 |
| full | `static_gnn_f100` | spearman_r | -0.216 | [-0.310, -0.122] | 예 |
| full | `static_ligand_energy` | mae | 0.007 | [-0.012, 0.028] | 아니오 |
| full | `static_ligand_energy` | spearman_r | -0.001 | [-0.022, 0.017] | 아니오 |
| full | `static_ligand_energy_SHUFFLED` | mae | 0.004 | [-0.007, 0.014] | 아니오 |
| full | `static_ligand_energy_SHUFFLED` | spearman_r | -0.000 | [-0.015, 0.015] | 아니오 |
| full | `static_ligand_md` | mae | 0.013 | [-0.007, 0.033] | 아니오 |
| full | `static_ligand_md` | spearman_r | -0.010 | [-0.034, 0.013] | 아니오 |
| full | `static_only` | mae | 0.070 | [0.028, 0.108] | 예 |
| full | `static_only` | spearman_r | -0.058 | [-0.096, -0.020] | 예 |
| full | `student_control__teacher_sed` | mae | 0.309 | [0.214, 0.404] | 예 |
| full | `student_control__teacher_sed` | spearman_r | -0.168 | [-0.241, -0.091] | 예 |
| full | `student_distilled__teacher_sed` | mae | 0.108 | [0.047, 0.171] | 예 |
| full | `student_distilled__teacher_sed` | spearman_r | -0.107 | [-0.182, -0.027] | 예 |
| full | `teacher_dynamic` | mae | 0.149 | [0.080, 0.217] | 예 |
| full | `teacher_dynamic` | spearman_r | -0.134 | [-0.208, -0.060] | 예 |
| full | `teacher_sed` | mae | 0.181 | [0.110, 0.248] | 예 |
| full | `teacher_sed` | spearman_r | -0.194 | [-0.278, -0.112] | 예 |
| full | `teacher_sed_SHUFFLED` | mae | 0.162 | [0.099, 0.229] | 예 |
| full | `teacher_sed_SHUFFLED` | spearman_r | -0.210 | [-0.297, -0.123] | 예 |
| full | `teacher_static` | mae | 0.133 | [0.073, 0.193] | 예 |
| full | `teacher_static` | spearman_r | -0.147 | [-0.230, -0.067] | 예 |
| full | `train_median` | mae | 0.176 | [0.092, 0.258] | 예 |
| full | `train_median` | spearman_r | – | [–, –] | 아니오 |

!modality_ladder.png (`modality_ladder.png`, not published)
!predicted_vs_measured.png (`predicted_vs_measured.png`, not published)

## 읽는 방법

1. `train_median` 보다 못한 모델은 아무것도 학습하지 못한 것이다.
2. `source_only` / `missingness_only` 가 높게 나오면 그 점수는 데이터 출처나
   결측 패턴을 맞힌 결과다. modality 기여로 해석하면 안 된다.
3. `static_ligand_energy_SHUFFLED` 가 셔플 전과 비슷하면 에너지 Feature는
   실제로 쓰이지 않았다.
4. CI가 0을 포함하는 차이는 차이가 아니다.
