"""SED-GNN: structure, energy and dynamics features for protein-ligand affinity."""

import os as _os

# ★ cuBLAS 를 결정적으로 돌리려면 이 변수가 **CUDA 컨텍스트가 생기기 전에** 있어야 한다.
# 없으면 torch.use_deterministic_algorithms(True) 를 켜도 행렬곱이 비결정적이고,
# 같은 seed 로 돌려도 결과가 달라진다(실행 중 경고만 뜨고 그냥 진행된다).
# 그래서 패키지를 import 하는 시점에, torch 가 올라오기 전에 세운다.
# 이미 설정돼 있으면 사용자의 선택을 존중한다.
_os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

__version__ = "0.1.0"
