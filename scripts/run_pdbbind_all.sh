#!/usr/bin/env bash
# 4단계 전체 실행: PDBbind v2020 전부(refined + general/other) 로 다시 채점한다.
#
# 목적은 하나다. 5,000개에서 Static GNN 이 학습셋 중앙값과 구분되지 않았는데,
# 그것이 "모델이 못 배운다"인지 "데이터가 모자란다"인지 가린다. 그래서 마지막에
# 학습셋 크기 사다리(25% / 50% / 100%)를 같은 val/test/external 에 대고 돌린다.
#
# 다운로드 0 GB. 전부 로컬 사본.
set -euo pipefail
cd "$(dirname "$0")/.."

export SEDGNN_PDBBIND_ROOT="${SEDGNN_PDBBIND_ROOT:-$HOME/다운로드/PDBbind_v2020_refined}"
export SEDGNN_PDBBIND_GENERAL_ROOT="${SEDGNN_PDBBIND_GENERAL_ROOT:-$HOME/다운로드/PDBbind_v2020_other_PL}"
export SEDGNN_PDBBIND_INDEX="${SEDGNN_PDBBIND_INDEX:-$HOME/다운로드/PDBbind_v2020_plain_text_index/index/INDEX_general_PL_data.2020}"
export SEDGNN_CASF_CORESET="${SEDGNN_CASF_CORESET:-<LOCAL>/Project/binding_affinity/data/raw/CASF-2016/power_scoring/CoreSet.dat}"
export PYTHONPATH="${PYTHONPATH:-}:$PWD/src"

CFG=configs/pdbbind_all.yaml
SCHEME="${SCHEME:-cold_protein}"
LOG="${LOG:-artifacts/reports/pdbbind_all_run.log}"
mkdir -p "$(dirname "$LOG")"

step () { echo "=== $(date -Is) $* ===" | tee -a "$LOG"; }

step "prepare"
python -u -m sedgnn prepare  --config "$CFG" 2>&1 | tee -a "$LOG"
step "split"
python -u -m sedgnn split    --config "$CFG" 2>&1 | tee -a "$LOG"
step "featurize"
python -u -m sedgnn featurize --config "$CFG" 2>&1 | tee -a "$LOG"
step "train (XGBoost roster)"
python -u -m sedgnn train    --config "$CFG" --scheme "$SCHEME" 2>&1 | tee -a "$LOG"

# 학습셋 크기 사다리. val/test/external 은 건드리지 않는다.
for F in 0.25 0.50 1.00; do
  NAME="static_gnn_f$(echo "$F" | tr -d '.')"
  step "train-gnn train_fraction=$F name=$NAME"
  python -u -m sedgnn train-gnn --config "$CFG" --scheme "$SCHEME" \
    --set "gnn.train_fraction=$F" --set "gnn.model_name=$NAME" 2>&1 | tee -a "$LOG"
done

step "evaluate"
python -u -m sedgnn evaluate --config "$CFG" --scheme "$SCHEME" 2>&1 | tee -a "$LOG"
step "done"
