#!/usr/bin/env bash
# 학습셋 크기 사다리 25/50/100%. val·test·external 은 건드리지 않고 학습 fold 만 줄인다.
# rung 은 중첩집합(25% ⊂ 50% ⊂ 100%)이라 차이가 '추가된 데이터'이지 '다른 표본'이 아니다.
# 명세서 TASKS P8 — 2026-11-29 사용자 승인.
set -euo pipefail
cd "$(dirname "$0")/.."
export SEDGNN_PDBBIND_ROOT="${SEDGNN_PDBBIND_ROOT:-$HOME/다운로드/PDBbind_v2020_refined}"
export SEDGNN_PDBBIND_GENERAL_ROOT="${SEDGNN_PDBBIND_GENERAL_ROOT:-$HOME/다운로드/PDBbind_v2020_other_PL}"
export SEDGNN_PDBBIND_INDEX="${SEDGNN_PDBBIND_INDEX:-$HOME/다운로드/PDBbind_v2020_plain_text_index/index/INDEX_general_PL_data.2020}"
export SEDGNN_CASF_CORESET="${SEDGNN_CASF_CORESET:-<LOCAL>/Project/binding_affinity/data/raw/CASF-2016/power_scoring/CoreSet.dat}"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
PY="${PY:-$HOME/miniforge3/envs/sedgnn_gpu/bin/python}"
for F in 0.25 0.50 1.00; do
  NAME="static_gnn_f$(echo "$F" | tr -d '.')"
  echo "=== $(date -Is) rung train_fraction=$F name=$NAME ==="
  "$PY" -u -m sedgnn train-gnn --config configs/pdbbind_all.yaml --scheme cold_protein \
    --set "gnn.train_fraction=$F" --set "gnn.model_name=$NAME"
done
echo "=== $(date -Is) 사다리 완료 ==="
