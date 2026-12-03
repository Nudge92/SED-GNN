"""Static GNN training loop.

Deliberately writes its predictions in the **same schema** as the tabular
roster (``predictions.parquet`` with a ``model`` column), so the existing
grouped-bootstrap comparison and report code compares the GNN against XGBoost
with no special cases. A model that needs its own evaluation path is a model
whose numbers cannot be compared.

Resource shape for this machine (8 GB VRAM, 30 GB RAM):
  * graphs are read from disk per batch, never all at once;
  * batch size is in *graphs*, and a node budget caps pathological batches;
  * bf16 autocast on CUDA, a no-op on CPU;
  * gradient clipping and checkpoint resume.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import torch

from ..common.io import ensure_dir, read_npz, safe_name, write_json, write_parquet
from ..common.runctx import get_logger
from ..data.splits import Split
from ..data.targets import TargetSet
from ..models.frame_gnn import FrameGNN
from ..models.gnn import BatchedGraph, GnnConfig, StaticGNN, autocast_context, collate_graphs, device_for
from ..models.privilege import assert_static_only
from .losses import masked_huber, within_target_ranking_loss

log = get_logger("sedgnn.gnn")


@dataclass
class GnnTrainConfig:
    batch_size: int = 16
    max_nodes_per_batch: int = 40_000
    epochs: int = 60
    lr: float = 1e-3
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    patience: int = 12
    huber_delta: float = 1.0
    rank_weight: float = 0.1
    seeds: tuple[int, ...] = (0,)
    prefer_cuda: bool = True
    mixed_precision: bool = True
    num_global_features: int = 0
    #: fraction of the TRAINING fold actually used. val, test and external_test
    #: are never touched, so a ladder of fractions is a learning curve measured
    #: against one fixed yardstick. This exists to separate two explanations of
    #: a GNN that does not beat the training median: too little data, or the
    #: wrong model. A single large run cannot tell them apart.
    train_fraction: float = 1.0
    train_subsample_seed: int = 0
    #: 0 이면 시스템당 그래프 1개(정적). >0 이면 프레임 기반 — 시스템당 그래프 F 개를
    #: 같은 인코더로 통과시키고 임베딩을 평균한다(`models/frame_gnn.py`).
    #: ★ batch_size 는 **복합체 개수**이므로 프레임 수를 곱한 만큼 그래프가 들어간다.
    #:   8GB VRAM 에서 F=6 이면 batch_size 를 2~3 으로 내려야 한다.
    frames_per_system: int = 0
    #: ★ 기울기 누적. `batch_size` 개를 `accum_steps` 번 모아 한 번 갱신한다 →
    #: **유효 배치 = batch_size × accum_steps**. VRAM 은 batch_size 만큼만 쓴다.
    #: 왜 필요한가: 2026-12-01 진단에서 배치 4 → 32 로 오차가 17.6배 줄었는데
    #: (스텝은 6.5배 줄었다) 프레임 모델은 배치 32 를 8GB 에 올릴 수 없다.
    #: `artifacts/audit/20261201_diagnose/batch_sweep.csv`
    accum_steps: int = 1
    # ---------------------------------------------------------- Phase 3 보조 학습
    #: 보조 **정답**으로 쓸 에너지 열. 입력이 아니라 타깃이다 — 모델은 구조만 보고
    #: pKd 와 이 열들을 **동시에** 맞히도록 배운다.
    #: ★ 같은 열을 `global_columns` 로 입력에 넣으면 "정답을 보고 정답을 맞히는" 꼴이
    #:   되므로 학습기가 거부한다.
    aux_energy_columns: tuple[str, ...] = ()
    #: 보조 손실 가중치 λ. 0 이면 보조 학습 없음(= 대조군).
    aux_weight: float = 0.0
    #: 양수면 보조 정답을 시스템끼리 **섞는다**(음성 대조). 섞어도 좋아지면
    #: 그 이득은 에너지 정보가 아니라 정규화 효과다.
    aux_shuffle_seed: int | None = None
    #: pKd 라벨이 없지만 에너지가 있는 **train fold** 시스템을 보조 학습에만 추가한다.
    #: 분할이 단백질 군집 단위이므로 train fold 안이면 평가 군집과 겹치지 않는다.
    include_aux_only_train: bool = False
    model: GnnConfig = field(default_factory=GnnConfig)


class GraphStore:
    """Lazy per-system graph loader with an optional small in-memory cache."""

    def __init__(self, graph_dir: str | Path, cache_size: int = 512):
        self.dir = Path(graph_dir)
        self._cache: dict[str, dict[str, np.ndarray]] = {}
        #: 노드 수는 캐시 상한과 무관하게 전부 들고 있는다 (시스템당 정수 1개)
        self._n_nodes: dict[str, int] = {}
        self.cache_size = cache_size
        self.missing: list[str] = []

    def path_for(self, system_id: str) -> Path:
        return self.dir / f"{safe_name(system_id)}.npz"

    def available(self, system_ids: Iterable[str]) -> list[str]:
        out = []
        for s in system_ids:
            if self.path_for(s).exists():
                out.append(s)
            else:
                self.missing.append(s)
        return out

    def get(self, system_id: str) -> dict[str, np.ndarray]:
        hit = self._cache.get(system_id)
        if hit is not None:
            return hit
        data = read_npz(self.path_for(system_id))
        if len(self._cache) < self.cache_size:
            self._cache[system_id] = data
        self._n_nodes[system_id] = int(np.asarray(data["node_features"]).shape[0])
        return data

    def n_nodes(self, system_id: str) -> int:
        """노드 수만. 배치를 짜는 데 그래프 전체가 필요하지 않다.

        ★ 이게 없으면 `_make_batches` 가 매 epoch 마다 전 시스템의 NPZ 를
        통째로 읽는다. 2,410개 × (노드 46~61열 + 에지 11,000×19) 를 배치
        경계를 정하려고 읽는 셈이고, 실측에서 1 epoch 이 417초였다
        (정적 GNN 은 같은 데이터에서 9.3초/epoch). 노드 수는 변하지 않으므로
        한 번만 세면 된다.
        """
        hit = self._n_nodes.get(system_id)
        if hit is not None:
            return hit
        with np.load(self.path_for(system_id)) as z:
            n = int(z["node_features"].shape[0])
        self._n_nodes[system_id] = n
        return n


class FrameGraphStore(GraphStore):
    """시스템 하나가 그래프 **F 개**인 저장소 (프레임 기반).

    `GraphStore` 와 같은 규약(`available` / `get` / `n_nodes`)을 지키므로 학습 루프를
    복사하지 않고 그대로 쓴다. 다른 점은 두 가지뿐이다:

    * `n_nodes` 가 **프레임 전체의 노드 합**을 돌려준다. 그래야 배치 상한
      (`max_nodes_per_batch`)이 실제 메모리를 반영한다. 프레임 1개 기준으로 세면
      배치가 F 배 커져서 VRAM 이 터진다.
    * `available` 이 **프레임이 요구 개수만큼 있는** 시스템만 통과시킨다. 일부만 있는
      시스템을 섞으면 복합체마다 프레임 수가 달라지고, 평균의 분모가 달라진 것을
      성능 차이로 읽게 된다.
    """

    def __init__(
        self,
        graph_dir: str | Path,
        n_frames: int,
        n_frames_on_disk: int | None = None,
        cache_size: int = 32,
    ):
        super().__init__(graph_dir, cache_size=cache_size)
        self.n_frames = int(n_frames)
        #: 디스크에는 시스템당 이만큼 있다. 모델에는 그중 `n_frames` 개만 넣는다.
        #: ★ 고르는 방식이 **중첩**이어야 한다 — f1 이 f6 의 부분집합이 되도록
        #:   같은 `select_frame_indices` 로 고른다. 그러지 않으면 "프레임 1개 vs
        #:   6개" 차이에 '다른 프레임을 뽑았다'가 섞인다.
        self.n_frames_on_disk = int(n_frames_on_disk or n_frames)
        self._frames: dict[str, list[dict[str, np.ndarray]]] = {}
        self.wrong_frame_count: dict[str, int] = {}

    def all_paths_for(self, system_id: str) -> list[Path]:
        return sorted(self.dir.glob(f"{safe_name(str(system_id))}__f*.npz"))

    def paths_for(self, system_id: str) -> list[Path]:
        from ..features.frame_graphs import select_frame_indices

        paths = self.all_paths_for(system_id)
        if len(paths) != self.n_frames_on_disk:
            return paths
        if self.n_frames == self.n_frames_on_disk:
            return paths
        keep = select_frame_indices(self.n_frames_on_disk, self.n_frames)
        return [paths[i] for i in keep]

    def available(self, system_ids: Iterable[str]) -> list[str]:
        out = []
        for s in system_ids:
            n = len(self.all_paths_for(s))
            if n == self.n_frames_on_disk:
                out.append(s)
            else:
                self.missing.append(s)
                if n:
                    self.wrong_frame_count[str(s)] = n
        return out

    def get_frames(self, system_id: str) -> list[dict[str, np.ndarray]]:
        hit = self._frames.get(system_id)
        if hit is not None:
            return hit
        frames = [read_npz(p) for p in self.paths_for(system_id)]
        if len(frames) != self.n_frames:
            raise RuntimeError(
                f"{system_id}: 프레임 {len(frames)}개 (요구 {self.n_frames}개)"
            )
        if len(self._frames) < self.cache_size:
            self._frames[system_id] = frames
        self._n_nodes[system_id] = int(
            sum(np.asarray(f["node_features"]).shape[0] for f in frames)
        )
        return frames

    def get(self, system_id: str) -> dict[str, np.ndarray]:
        """첫 프레임. 모델 입력 폭을 재는 probe 용이다."""
        return self.get_frames(system_id)[0]

    def n_nodes(self, system_id: str) -> int:
        hit = self._n_nodes.get(system_id)
        if hit is not None:
            return hit
        total = 0
        for p in self.paths_for(system_id):
            with np.load(p) as z:
                total += int(z["node_features"].shape[0])
        self._n_nodes[system_id] = total
        return total


def _make_batches(
    store: GraphStore, system_ids: Sequence[str], cfg: GnnTrainConfig, rng: np.random.Generator | None
) -> list[list[str]]:
    ids = list(system_ids)
    if rng is not None:
        ids = [ids[i] for i in rng.permutation(len(ids))]
    batches: list[list[str]] = []
    current: list[str] = []
    nodes = 0
    for sid in ids:
        n = store.n_nodes(sid)
        too_many_graphs = len(current) >= cfg.batch_size
        too_many_nodes = current and nodes + n > cfg.max_nodes_per_batch
        if too_many_graphs or too_many_nodes:
            batches.append(current)
            current, nodes = [], 0
        current.append(sid)
        nodes += n
    if current:
        batches.append(current)
    return batches


def _collate(
    store: GraphStore,
    ids: Sequence[str],
    globals_frame: pd.DataFrame | None,
) -> BatchedGraph:
    if isinstance(store, FrameGraphStore):
        graphs: list[dict[str, np.ndarray]] = []
        owner: list[int] = []
        for k, s in enumerate(ids):
            frames = store.get_frames(s)
            graphs.extend(frames)
            owner.extend([k] * len(frames))
        gf = None
        if globals_frame is not None:
            # 표 Feature 는 복합체당 하나다. 프레임마다 **같은 값을 복제**한다 —
            # 임베딩 평균 뒤에도 값이 그대로여서 "풀링 뒤에 붙이는 것"과 같다.
            per_complex = globals_frame.reindex(list(ids)).to_numpy(dtype=float)
            gf = np.repeat(per_complex, [len(store.get_frames(s)) for s in ids], axis=0)
        return collate_graphs(
            graphs, system_ids=list(ids), global_features=gf, frame_owner=owner
        )
    graphs = [store.get(s) for s in ids]
    gf = None
    if globals_frame is not None:
        gf = globals_frame.reindex(list(ids)).to_numpy(dtype=float)
    return collate_graphs(graphs, system_ids=list(ids), global_features=gf)


def _targets_for(
    ids: Sequence[str], targets: TargetSet, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    have = targets.frame
    values, mask = [], []
    for s in ids:
        if s in have.index:
            values.append(float(have.loc[s, "value"]))
            mask.append(1.0)
        else:
            values.append(0.0)
            mask.append(0.0)
    return (
        torch.tensor(values, dtype=torch.float32, device=device),
        torch.tensor(mask, dtype=torch.float32, device=device),
    )


def aux_target_frame(
    features: pd.DataFrame,
    columns: Sequence[str],
    train_ids: Sequence[str],
    shuffle_seed: int | None = None,
) -> pd.DataFrame:
    """보조 정답 표. **train 통계로만** 표준화하고 결측은 NaN 으로 남긴다.

    NaN 을 0 으로 채우지 않는 이유: 0 은 "표준화 후 평균값"이라는 **관측된 값**이다.
    결측을 그렇게 채우면 모델에게 "이 복합체의 에너지는 평균"이라고 거짓을 가르친다.
    대신 NaN 은 마스크 0 이 되어 손실에서 빠진다.
    """
    cols = [c for c in columns if c in features.columns]
    missing = [c for c in columns if c not in features.columns]
    if missing:
        raise KeyError(f"보조 정답 열이 features 에 없다: {missing}")
    frame = features.loc[:, cols].astype(float)
    tr = frame.reindex([s for s in train_ids if s in frame.index])
    med = tr.median(numeric_only=True)
    std = tr.std(numeric_only=True).replace(0.0, 1.0)
    out = (frame - med) / std
    if shuffle_seed is not None:
        # ★ 값 자체는 그대로 두고 **시스템 대응만** 망가뜨린다. 분포는 같고
        #   정보만 없어지므로, 좋아진다면 그건 정규화 효과다.
        rng = np.random.default_rng(shuffle_seed)
        perm = rng.permutation(len(out))
        out = pd.DataFrame(out.to_numpy()[perm], index=out.index, columns=out.columns)
    return out


def _aux_for(
    ids: Sequence[str], aux: pd.DataFrame | None, device: torch.device
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if aux is None or not len(aux.columns):
        return None, None
    block = aux.reindex(list(ids)).to_numpy(dtype=float)
    mask = np.isfinite(block)
    block = np.where(mask, block, 0.0)
    return (
        torch.tensor(block, dtype=torch.float32, device=device),
        torch.tensor(mask.astype(np.float32), dtype=torch.float32, device=device),
    )


def global_feature_frame(
    features: pd.DataFrame, columns: Sequence[str], student_mode: bool = True
) -> pd.DataFrame:
    """Standardised tabular features to concatenate at the GNN head.

    ``student_mode`` runs the privilege guard, so a GNN meant to be static-only
    cannot be handed MD or energy columns by a careless config.
    """
    cols = [c for c in columns if c in features.columns]
    if student_mode:
        assert_static_only(cols)
    if not cols:
        return pd.DataFrame(index=features.index)
    sub = features[cols].astype(float)
    return sub


def train_static_gnn(
    features: pd.DataFrame,
    targets: TargetSet,
    split: Split,
    graph_dir: str | Path,
    out_dir: str | Path,
    cfg: GnnTrainConfig | None = None,
    *,
    global_columns: Sequence[str] = (),
    model_name: str = "static_gnn",
    is_synthetic: bool = False,
    store: GraphStore | None = None,
) -> dict[str, Any]:
    """Train one static GNN per seed and write predictions in the roster schema.

    ``store`` 를 주면 그걸 쓴다. 변종을 비교할 때 **학습 루프를 복사하지 않고**
    입력만 갈아끼우기 위한 구멍이다 (정적 그래프 / 동적 노드 / 프레임).
    """
    cfg = cfg or GnnTrainConfig()
    out = ensure_dir(out_dir)
    store = store if store is not None else (
        FrameGraphStore(graph_dir, cfg.frames_per_system)
        if cfg.frames_per_system > 0
        else GraphStore(graph_dir)
    )
    frame_mode = isinstance(store, FrameGraphStore)
    device = device_for(cfg.prefer_cuda)
    if cfg.prefer_cuda and device.type != "cuda":
        log.warning(
            "CUDA was requested but is unavailable (torch.cuda.is_available() is False); "
            "running on CPU. Mixed precision is disabled."
        )

    assign = split.assignment()
    labelled = set(targets.system_ids) & set(map(str, features.index))
    folds = {
        name: store.available(sorted(s for s in labelled if assign.get(s) == name))
        for name in ("train", "val", "test", "external_test")
    }
    if store.missing:
        log.warning("%d labelled systems have no graph NPZ and were dropped", len(store.missing))
    n_train_available = len(folds["train"])
    if not 0.0 < cfg.train_fraction <= 1.0:
        raise ValueError(f"train_fraction must be in (0, 1], got {cfg.train_fraction}")
    if cfg.train_fraction < 1.0:
        keep = max(10, int(round(n_train_available * cfg.train_fraction)))
        # One permutation per seed, truncated: the rungs of a ladder are then
        # NESTED (25% is a subset of 50% is a subset of 100%), so a difference
        # between two rungs is the extra data and not a different draw.
        sub_rng = np.random.default_rng(cfg.train_subsample_seed)
        folds["train"] = sorted(
            np.asarray(folds["train"], dtype=object)[
                sub_rng.permutation(n_train_available)[:keep]
            ].tolist()
        )
        log.info(
            "train_fraction=%.3f: using %d of %d trainable systems "
            "(val/test/external untouched)",
            cfg.train_fraction, len(folds["train"]), n_train_available,
        )
    if len(folds["train"]) < 10:
        raise RuntimeError(
            f"only {len(folds['train'])} trainable systems have graphs; refusing to train a GNN"
        )

    # ---------------------------------------------------------- Phase 3 보조 학습
    aux_cols = tuple(cfg.aux_energy_columns)
    aux_frame: pd.DataFrame | None = None
    aux_only_added: list[str] = []
    if aux_cols:
        overlap = sorted(set(aux_cols) & set(global_columns))
        if overlap:
            raise ValueError(
                f"보조 정답 열이 입력에도 들어 있다: {overlap} — "
                "정답을 보고 정답을 맞히는 꼴이므로 거부한다"
            )
        if cfg.include_aux_only_train:
            # pKd 는 없고 에너지는 있는 train fold 시스템. **train 안에서만** 고른다
            # (분할이 단백질 군집 단위이므로 평가 군집과 겹치지 않는다).
            have_aux = features.index[features.loc[:, list(aux_cols)].notna().any(axis=1)]
            cand = [
                s for s in map(str, have_aux)
                if assign.get(s) == "train" and s not in labelled
            ]
            aux_only_added = store.available(sorted(cand))
            bad = [s for s in aux_only_added if assign.get(s) != "train"]
            if bad:
                raise RuntimeError(f"보조 전용 시스템이 train 밖이다: {bad[:3]}")
            folds["train"] = sorted(set(folds["train"]) | set(aux_only_added))
            log.info(
                "보조 학습 전용 시스템 %d개 추가 (pKd 없음·에너지 있음·train fold). "
                "pKd 손실에서는 마스크 0 이라 빠진다",
                len(aux_only_added),
            )
        aux_frame = aux_target_frame(
            features, aux_cols, folds["train"], shuffle_seed=cfg.aux_shuffle_seed
        )

    globals_frame = global_feature_frame(features, global_columns)
    if len(globals_frame.columns):
        train_sub = globals_frame.loc[[s for s in folds["train"] if s in globals_frame.index]]
        med = train_sub.median(numeric_only=True)
        std = train_sub.std(numeric_only=True).replace(0.0, 1.0)
        globals_frame = (globals_frame.fillna(med) - med) / std   # train-only statistics
        globals_frame = globals_frame.fillna(0.0)
    n_global = int(globals_frame.shape[1])

    probe = store.get(folds["train"][0])
    model_cfg = GnnConfig(**{
        **cfg.model.__dict__,
        "n_global_features": n_global,
        "n_aux_energy": len(aux_cols),
    })

    pred_rows: list[dict[str, Any]] = []
    n_unlabelled_rows_skipped = 0
    histories: dict[str, list[dict[str, float]]] = {}
    t0 = time.time()

    for seed in cfg.seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = FrameGNN if frame_mode else StaticGNN
        model = net(
            probe["node_features"].shape[1], probe["edge_features"].shape[1], model_cfg
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=4)
        rng = np.random.default_rng(seed)
        best_val = math.inf
        best_state: dict[str, torch.Tensor] | None = None
        bad_epochs = 0
        history: list[dict[str, float]] = []
        t_seed = time.time()

        for epoch in range(cfg.epochs):
            model.train()
            total, n_batches = 0.0, 0
            accum = max(1, int(cfg.accum_steps))
            batches = _make_batches(store, folds["train"], cfg, rng)
            opt.zero_grad(set_to_none=True)
            for bi, ids in enumerate(batches):
                batch = _collate(store, ids, globals_frame if n_global else None).to(device)
                y, mask = _targets_for(ids, targets, device)
                with autocast_context(device, cfg.mixed_precision):
                    out_dict = model(batch)
                    pred = out_dict[targets.endpoint]
                    loss = masked_huber(pred, y, mask, delta=cfg.huber_delta)
                    if cfg.rank_weight > 0:
                        groups = ["ALL"] * len(ids)
                        loss = loss + cfg.rank_weight * within_target_ranking_loss(
                            pred, y, mask, groups, [targets.endpoint] * len(ids)
                        )
                    if aux_frame is not None and cfg.aux_weight > 0:
                        av, am = _aux_for(ids, aux_frame, device)
                        head = out_dict.get("aux_energy")
                        if head is None:
                            raise RuntimeError("보조 헤드가 없다 — n_aux_energy 설정 확인")
                        # 관측된 칸만 센다. 결측을 0 으로 세면 '평균값'을 정답으로
                        # 가르치는 것이 된다
                        se = (head - av) ** 2 * am
                        denom = am.sum().clamp(min=1.0)
                        loss = loss + cfg.aux_weight * (se.sum() / denom)
                # 누적할 때는 손실을 누적 수로 나눈다 — 그러지 않으면 기울기가
                # accum 배로 커져서 학습률을 바꾼 것과 같아진다(비교가 오염된다).
                (loss.float() / accum).backward()
                total += float(loss.detach())
                n_batches += 1
                last = bi == len(batches) - 1
                if ((bi + 1) % accum == 0) or last:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                    opt.step()
                    opt.zero_grad(set_to_none=True)

            val_mae = _evaluate_mae(model, store, folds["val"], targets, globals_frame if n_global else None, cfg, device)
            sched.step(val_mae if math.isfinite(val_mae) else 1e9)
            history.append(
                {"epoch": epoch, "train_loss": total / max(1, n_batches), "val_mae": val_mae}
            )
            # 긴 작업에 진행 표시가 없으면 몇 시간짜리 실행이 살아 있는지조차 알 수 없다.
            # 조기종료 때만 로그가 나와서 첫 사다리 실행 내내 아무것도 안 보였다.
            log.info(
                "seed %d epoch %2d/%d  train_loss %.4f  val_mae %.4f  best %.4f  "
                "(%.0fs/epoch, 경과 %.0f분)",
                seed, epoch + 1, cfg.epochs, total / max(1, n_batches), val_mae,
                min(best_val, val_mae), (time.time() - t_seed) / (epoch + 1),
                (time.time() - t0) / 60,
            )
            if val_mae + 1e-6 < best_val:
                best_val = val_mae
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= cfg.patience:
                    log.info("seed %d: early stop at epoch %d (best val MAE %.4f)", seed, epoch, best_val)
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        torch.save(
            {"state_dict": model.state_dict(), "model_config": model_cfg.__dict__, "seed": seed,
             "endpoint": targets.endpoint, "n_global_features": n_global,
             "global_columns": list(globals_frame.columns), "split_hash": split.hash,
             "is_synthetic": bool(is_synthetic)},
            ensure_dir(out / "fitted") / f"{model_name}_seed{seed}.pt",
        )
        histories[str(seed)] = history

        model.eval()
        for fold_name, ids in folds.items():
            if not ids:
                continue
            for pid, pv in _predict(model, store, ids, globals_frame if n_global else None, cfg, device, targets):
                # ★ 보조 학습 전용 시스템은 pKd 라벨이 없다. 예측 행에 y_true 를 쓸 수
                #   없으므로 **건너뛴다**(세어서 요약에 남긴다). 예전에는 여기서
                #   KeyError 로 죽었다 — 학습을 23 epoch 다 하고 저장 직전에.
                if pid not in targets.frame.index:
                    n_unlabelled_rows_skipped += 1
                    continue
                pred_rows.append(
                    {
                        "model": model_name,
                        "kind": "frame_gnn" if frame_mode else "static_gnn",
                        "cohort": "full",
                        "fold": fold_name,
                        "seed": int(seed),
                        "system_id": pid,
                        "endpoint": targets.endpoint,
                        "y_true": float(targets.frame.loc[pid, "value"]),
                        "y_pred": float(pv),
                        "is_synthetic": bool(is_synthetic),
                    }
                )

    predictions = pd.DataFrame(pred_rows)
    # One file per model name, so a ladder of runs (different train_fraction,
    # different width) accumulates instead of each one overwriting the last.
    # The default name is kept bare for backward compatibility with runs and
    # reports that already exist.
    suffix = "" if model_name == "static_gnn" else f"__{safe_name(model_name)}"
    write_parquet(predictions, out / f"gnn_predictions{suffix}.parquet")
    summary = {
        "model_name": model_name,
        "train_fraction": float(cfg.train_fraction),
        "n_train_used": len(folds["train"]),
        "n_train_available": int(n_train_available),
        "endpoint": targets.endpoint,
        "split_scheme": split.scheme,
        "split_hash": split.hash,
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "mixed_precision_active": bool(device.type == "cuda" and cfg.mixed_precision),
        "n_parameters": int(
            (FrameGNN if frame_mode else StaticGNN)(
                probe["node_features"].shape[1], probe["edge_features"].shape[1], model_cfg
            ).n_parameters()
        ),
        "frames_per_system": int(cfg.frames_per_system),
        "accum_steps": int(cfg.accum_steps),
        "effective_batch_size": int(cfg.batch_size * max(1, cfg.accum_steps)),
        "aux_energy_columns": list(aux_cols),
        "aux_weight": float(cfg.aux_weight),
        "aux_shuffled": cfg.aux_shuffle_seed is not None,
        "n_aux_only_train_systems": len(aux_only_added),
        "n_unlabelled_prediction_rows_skipped": int(n_unlabelled_rows_skipped),
        "n_train_with_pkd": int(len([s for s in folds["train"] if s in labelled])),
        "model_kind": "frame_gnn" if frame_mode else "static_gnn",
        "n_systems_with_wrong_frame_count": (
            len(getattr(store, "wrong_frame_count", {})) if frame_mode else 0
        ),
        "fold_sizes": {k: len(v) for k, v in folds.items()},
        "n_systems_without_graphs": len(store.missing),
        "n_global_features": n_global,
        "global_columns": list(globals_frame.columns),
        "seeds": [int(s) for s in cfg.seeds],
        "history": histories,
        "wall_seconds": float(time.time() - t0),
        "is_synthetic": bool(is_synthetic),
        "evidence_status": (
            "SYNTHETIC - plumbing check only, not a scientific result"
            if is_synthetic
            else "real experimental targets"
        ),
    }
    write_json(summary, out / f"gnn_train_summary{suffix}.json")
    return summary


def _predict(
    model: StaticGNN,
    store: GraphStore,
    ids: Sequence[str],
    globals_frame: pd.DataFrame | None,
    cfg: GnnTrainConfig,
    device: torch.device,
    targets: TargetSet,
) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    with torch.no_grad():
        for chunk in _make_batches(store, ids, cfg, rng=None):
            batch = _collate(store, chunk, globals_frame).to(device)
            with autocast_context(device, cfg.mixed_precision):
                pred = model(batch)[targets.endpoint]
            for sid, value in zip(chunk, pred.float().cpu().numpy().tolist()):
                out.append((sid, value))
    return out


def _evaluate_mae(
    model: StaticGNN,
    store: GraphStore,
    ids: Sequence[str],
    targets: TargetSet,
    globals_frame: pd.DataFrame | None,
    cfg: GnnTrainConfig,
    device: torch.device,
) -> float:
    if not ids:
        return float("nan")
    model.eval()
    preds = _predict(model, store, ids, globals_frame, cfg, device, targets)
    if not preds:
        return float("nan")
    errs = [abs(v - float(targets.frame.loc[s, "value"])) for s, v in preds]
    return float(np.mean(errs))
