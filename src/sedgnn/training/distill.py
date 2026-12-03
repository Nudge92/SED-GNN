"""Teacher -> static student distillation (AGENTS.md section 7E).

The question distillation is supposed to answer is narrow:

    does a model that sees only a static structure predict better because a
    multimodal teacher trained it?

Answering it requires three things that are easy to skip and are enforced here.

**Out-of-fold teacher predictions.** A teacher that saw system S during its own
training has partly memorised S's label. Distilling its in-fold prediction hands
that memorisation to the student and the comparison becomes meaningless. So the
teacher is trained K times on grouped inner folds of the training set, and each
training system is distilled against a teacher that never saw it. The inner
folds are grouped by **protein group**, not at random, for the same reason the
outer split is.

**A same-architecture control.** The student is trained twice: with and without
the distillation term, identical width, depth, seed and data. Without that
control, "the distilled student is good" cannot be separated from "this
architecture is good".

**A privileged-input guard.** The student's inputs pass through
``models.privilege.assert_static_only``. MD, energy and fusion columns cannot
reach it, by prefix and by substring, however they are named in a config.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch

from ..common.io import ensure_dir, write_json, write_parquet
from ..common.runctx import get_logger
from ..data.splits import Split
from ..data.targets import TargetSet
from ..models.gnn import StaticGNN, autocast_context, device_for
from ..models.privilege import assert_static_only
from ..models.teacher import DynamicTeacher, TeacherConfig, distillation_loss, student_from_teacher_config
from ..features.dynamic_nodes import DYNAMIC_NODE_COLUMNS
from ..common.io import read_npz, safe_name
from .gnn_trainer import GnnTrainConfig, GraphStore, _collate, _make_batches, _targets_for
from .losses import masked_huber

log = get_logger("sedgnn.distill")


#: 교사의 에너지 분기에 넣는 열. 152개 전부를 넣으면 분기 입력이 304차원이 되는데
#: 학습 시스템이 2,400개뿐이라 과하다. 성분별 mean/std/q10/q90 + 크기 정규화만 쓴다.
_ENERGY_QUANTITIES = (
    "e_vdw", "e_elec", "g_polar", "g_nonpolar", "net_polar", "net_nonpolar", "total_score",
)
DEFAULT_ENERGY_COLUMNS: tuple[str, ...] = (
    tuple(f"en_{q}_{m}" for q in _ENERGY_QUANTITIES for m in ("mean", "std", "q10", "q90"))
    + tuple(f"en_{q}_per_heavy_atom" for q in ("e_vdw", "e_elec", "g_polar", "g_nonpolar", "total_score"))
    + ("en_n_replicas",)
)


@dataclass
class VariantSpec:
    """교사 한 변형. 이름이 결과 파일의 model 열이 된다.

    ★ teacher_static 이 왜 필요한가: dynamic_gnn 을 static_gnn 과 비교하면
    '동적 블록의 효과' 와 '교사 구조(trunk·pooling·마스크 분기) 의 효과' 가
    섞인다. 같은 구조에서 동적 블록만 끄고 켜야 동적 블록의 효과가 분리된다.
    """

    name: str
    dynamic: bool = False
    energy: bool = False
    students: bool = False
    shuffle: bool = False


DEFAULT_VARIANTS: tuple[VariantSpec, ...] = (
    VariantSpec("teacher_static"),                                              # 구조 대조
    VariantSpec("teacher_dynamic", dynamic=True),                               # Dynamic GNN
    VariantSpec("teacher_sed", dynamic=True, energy=True, students=True),       # SED-GNN
    VariantSpec("teacher_sed_SHUFFLED", dynamic=True, energy=True, shuffle=True),  # 음성 대조
)


@dataclass
class DistillConfig:
    inner_folds: int = 3
    distill_weight: float = 1.0
    teacher_epochs: int = 40
    student_epochs: int = 60
    #: >0 이면 **전체 교사**를 val MAE 로 감시해 조기 종료하고 best 가중치를
    #: 되살린다. 0 이면 옛 동작(마지막 epoch 모델을 그대로 쓴다).
    #:
    #: ★ 왜 추가했나: 정적 GNN 경로(`gnn_trainer`)는 처음부터 val MAE 로
    #:   조기 종료했는데 이 경로는 하지 않았다. 그래서 헤드라인 비교
    #:   (`teacher_sed` vs `static_ligand`)의 두 팔이 **다른 모델 선택 절차**를
    #:   쓰고 있었고, 발산한 seed 가 걸러지지 않고 결론에 들어갔다
    #:   (seed 2 의 train fold 예측 표준편차가 0.0000 이었다).
    #:   이것은 테스트 점수를 보고 고친 것이 아니다 — 두 팔을 같게 만든 것이다.
    patience: int = 0
    seeds: tuple[int, ...] = (0,)
    train: GnnTrainConfig = field(default_factory=GnnTrainConfig)
    teacher: TeacherConfig = field(default_factory=TeacherConfig)
    variants: tuple[VariantSpec, ...] = DEFAULT_VARIANTS
    energy_columns: tuple[str, ...] = DEFAULT_ENERGY_COLUMNS
    shuffle_seed: int = 12345


class DynamicNodeStore(GraphStore):
    """정적 그래프에 동적 노드 블록을 이어 붙여 돌려준다.

    모델을 고치지 않는 이유: ``DynamicTeacher.node_embed`` 는 이미
    ``[노드특징, 노드마스크]`` 를 받는다(``2 * n_node_features``). 동적 블록과
    그 마스크를 각각 뒤에 붙이면 '관측된 0' 과 '모름' 이 그대로 구분된다.

    ``shuffle`` 은 시스템 **자신의** 리간드 노드끼리 동적 행을 섞는다. 이것이
    답하는 질문은 "원자 수준 해상도가 쓸모 있나" 다 — 시스템 수준 MD 요약은
    이미 E3 에서 무이득으로 나왔으므로(1.113 vs 1.099), 남은 가설은 원자 수준
    이고 그걸 깨는 대조가 이것이다. 분포는 그대로, 대응만 망가진다.
    """

    def __init__(
        self,
        graph_dir,
        dynamic_dir,
        *,
        enabled: bool = True,
        shuffle_seed: int | None = None,
        cache_size: int = 256,
    ):
        super().__init__(graph_dir, cache_size=cache_size)
        self.dynamic_dir = Path(dynamic_dir) if dynamic_dir else None
        self.enabled = bool(enabled and self.dynamic_dir is not None)
        self.shuffle_seed = shuffle_seed
        self.n_dynamic = len(DYNAMIC_NODE_COLUMNS)
        self.stats = {"with_dynamic": 0, "missing_file": 0, "node_count_mismatch": 0}
        self._seen: set[str] = set()

    def _dynamic_for(self, system_id: str, n_nodes: int, node_role: np.ndarray):
        zeros = (
            np.zeros((n_nodes, self.n_dynamic), dtype=np.float32),
            np.zeros((n_nodes, self.n_dynamic), dtype=bool),
        )
        if self.dynamic_dir is None:
            return zeros
        path = self.dynamic_dir / f"{safe_name(system_id)}.npz"
        first = system_id not in self._seen
        self._seen.add(system_id)
        if not path.exists():
            if first:
                self.stats["missing_file"] += 1
            return zeros
        d = read_npz(path)
        v = np.asarray(d["values"], dtype=np.float32)
        m = np.asarray(d["mask"], dtype=bool)
        if v.shape[0] != n_nodes:
            if first:
                self.stats["node_count_mismatch"] += 1
            return zeros
        if first:
            self.stats["with_dynamic"] += 1
        if self.shuffle_seed is not None:
            lig = np.where(np.asarray(node_role).reshape(-1) == 1)[0]
            if lig.size > 1:
                # 시스템 id 로 씨를 만들어 재현 가능하게, 그러나 시스템마다 다르게
                rng = np.random.default_rng(
                    (self.shuffle_seed * 1_000_003 + abs(hash(system_id))) % (2**32)
                )
                perm = rng.permutation(lig)
                v = v.copy(); m = m.copy()
                v[lig] = v[perm]
                m[lig] = m[perm]
        return v, m

    def get(self, system_id: str) -> dict[str, np.ndarray]:
        g = super().get(system_id)
        if not self.enabled:
            return g
        g = dict(g)
        nf = np.asarray(g["node_features"], dtype=np.float32)
        nm = np.asarray(
            g["node_mask"] if "node_mask" in g else np.ones_like(nf, dtype=bool), dtype=bool
        )
        v, m = self._dynamic_for(system_id, nf.shape[0], g["node_role"])
        g["node_features"] = np.hstack([nf, v])
        g["node_mask"] = np.hstack([nm, m])
        return g


def energy_source(
    features: pd.DataFrame,
    columns: Sequence[str],
    train_ids: Sequence[str],
    *,
    shuffle_seed: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """(값, 관측마스크, 쓰인 열). 표준화는 train 통계만으로 한다.

    마스크는 결측 여부 그 자체다. 교사의 ``MaskedBranch`` 가 전부 미관측인
    시스템에 대해 기여를 정확히 0 으로 만들기 때문에, 결측을 0 으로 채워
    '에너지가 0 이다' 라고 주장하는 일이 생기지 않는다.
    """
    cols = [c for c in columns if c in features.columns]
    if not cols:
        empty = pd.DataFrame(index=features.index)
        return empty, empty, []
    raw = features[cols].astype(float)
    mask = raw.notna()
    tr = raw.loc[[s for s in train_ids if s in raw.index]]
    med = tr.median(numeric_only=True)
    std = tr.std(numeric_only=True).replace(0.0, 1.0).fillna(1.0)
    vals = ((raw.fillna(med) - med) / std).fillna(0.0)
    if shuffle_seed is not None:
        # 기존 에너지 음성 대조와 같은 규약: train 시스템끼리만 행을 섞는다
        rng = np.random.default_rng(shuffle_seed)
        idx = [s for s in train_ids if s in vals.index]
        if len(idx) > 1:
            perm = list(rng.permutation(len(idx)))
            donor = [idx[i] for i in perm]
            vals.loc[idx, :] = vals.loc[donor, :].to_numpy()
            mask.loc[idx, :] = mask.loc[donor, :].to_numpy()
    return vals, mask.astype(float), cols


class Heartbeat:
    """epoch 마다 진행 상황을 파일로 남긴다.

    ★ 왜 필요한가. 1시간 47분짜리 실행에서 현황판이 "경과 59분" 만 보여줬고
    "얼마나 남았나" 에는 답하지 못했다. 로그는 스크래치패드에 있어 저장소 밖이고,
    산출물은 끝에 한 번만 쓰이므로 중간 상태를 알 수 없다. 그래서 모델 디렉터리에
    직접 쓴다 — 현황판이 읽을 수 있는 유일한 장소다.

    남은 시간은 **지금까지의 실측 평균**으로만 추정한다. 계획값으로 추정하면
    환경이 바뀌었을 때(CPU/GPU) 거짓 ETA 가 나온다.
    """

    def __init__(self, path: Path, total_epochs: int):
        self.path = Path(path)
        self.total = int(total_epochs)
        self.done = 0
        self.t0 = time.time()
        self.unit = ""

    def start_unit(self, unit: str, epochs: int) -> None:
        self.unit, self.unit_epochs, self.unit_done = unit, int(epochs), 0

    def tick(self) -> None:
        self.done += 1
        self.unit_done += 1
        el = time.time() - self.t0
        per = el / max(1, self.done)
        try:
            write_json(
                {
                    "command": "distill",
                    "unit": self.unit,
                    "unit_epoch": self.unit_done,
                    "unit_epochs": self.unit_epochs,
                    "epochs_done": self.done,
                    "epochs_total": self.total,
                    "seconds_per_epoch": round(per, 2),
                    "elapsed_seconds": round(el),
                    "eta_seconds": round(per * max(0, self.total - self.done)),
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                },
                self.path,
            )
        except OSError:
            pass   # 진행 표시가 실행을 죽이면 안 된다


def plan_total_epochs(cfg: "DistillConfig") -> int:
    """변형 로스터로부터 전체 epoch 수를 센다. ETA 의 분모."""
    n = 0
    for v in cfg.variants:
        per_seed = cfg.teacher_epochs                      # 전체 교사
        if v.students:
            per_seed += cfg.inner_folds * cfg.teacher_epochs   # inner fold 교사
            per_seed += 2 * cfg.student_epochs                 # 증류 학생 + 대조
        n += per_seed * len(cfg.seeds)
    return n


def _free(device: torch.device) -> None:
    """VRAM 8 GiB 에서 변형을 연달아 돌리므로 모델 사이에 캐시를 비운다."""
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _energy_batch(
    batch_ids: Sequence[str],
    energy: tuple[pd.DataFrame, pd.DataFrame] | None,
    device: torch.device,
    dtype: torch.dtype,
):
    if energy is None:
        return None, None
    vals, mask = energy
    v = torch.as_tensor(
        vals.reindex(list(batch_ids)).to_numpy(dtype=np.float32), dtype=dtype, device=device
    )
    m = torch.as_tensor(
        mask.reindex(list(batch_ids)).fillna(0.0).to_numpy(dtype=np.float32),
        dtype=dtype, device=device,
    )
    return torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0), m


def grouped_inner_folds(
    system_ids: Sequence[str], group_of: dict[str, str], k: int, seed: int
) -> list[list[str]]:
    """Split the training set into k folds that never share a group.

    Groups are shuffled then assigned largest-first to the emptiest fold, the
    same rule the outer split uses, so a system's group is never on both sides
    of an inner fold boundary.
    """
    by_group: dict[str, list[str]] = {}
    for sid in system_ids:
        by_group.setdefault(group_of.get(sid, f"UNKNOWN::{sid}"), []).append(sid)
    rng = np.random.default_rng(seed)
    groups = list(by_group)
    groups = [groups[i] for i in rng.permutation(len(groups))]
    groups.sort(key=lambda g: -len(by_group[g]))
    folds: list[list[str]] = [[] for _ in range(max(1, k))]
    for g in groups:
        target = min(range(len(folds)), key=lambda i: len(folds[i]))
        folds[target].extend(by_group[g])
    return [sorted(f) for f in folds]


def _train_one(
    model: torch.nn.Module,
    store: GraphStore,
    ids: Sequence[str],
    targets: TargetSet,
    globals_frame: pd.DataFrame | None,
    cfg: GnnTrainConfig,
    device: torch.device,
    epochs: int,
    *,
    is_teacher: bool,
    distill_targets: dict[str, float] | None = None,
    distill_weight: float = 0.0,
    seed: int = 0,
    energy: tuple[pd.DataFrame, pd.DataFrame] | None = None,
    label: str = "",
    heartbeat: "Heartbeat | None" = None,
    val_ids: Sequence[str] | None = None,
    patience: int = 0,
) -> list[dict[str, float]]:
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    watch = bool(val_ids) and patience > 0
    best_val, best_epoch, best_state, since_best = float("inf"), -1, None, 0
    rng = np.random.default_rng(seed)
    history: list[dict[str, float]] = []
    # ★ 진행 표시가 없으면 몇 시간짜리 실행이 살아 있는지조차 알 수 없다.
    #   정적 GNN 쪽에는 넣었는데 여기는 빠져 있어서, 연기 시험 13분 동안
    #   아무것도 안 보였다.
    t_start = time.time()
    for epoch in range(epochs):
        model.train()
        total, n = 0.0, 0
        for batch_ids in _make_batches(store, ids, cfg, rng):
            batch = _collate(store, batch_ids, globals_frame).to(device)
            y, mask = _targets_for(batch_ids, targets, device)
            opt.zero_grad(set_to_none=True)
            with autocast_context(device, cfg.mixed_precision):
                if is_teacher:
                    ev, em = _energy_batch(batch_ids, energy, device, batch.node_features.dtype)
                    out = model(batch, energy=ev, energy_mask=em, drop_modalities=True)
                else:
                    out = model(batch)
                pred = out[targets.endpoint]
                loss = masked_huber(pred, y, mask, delta=cfg.huber_delta)
                if distill_targets is not None and distill_weight > 0:
                    t_vals = torch.tensor(
                        [distill_targets.get(s, float("nan")) for s in batch_ids],
                        dtype=pred.dtype,
                        device=device,
                    )
                    finite = torch.isfinite(t_vals)
                    if bool(finite.any()):
                        loss = loss + distill_weight * distillation_loss(
                            pred[finite], t_vals[finite]
                        )
            loss.float().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            total += float(loss.detach())
            n += 1
        rec = {"epoch": epoch, "loss": total / max(1, n)}
        if watch:
            assert val_ids is not None
            vp = _predict(
                model, store, val_ids, globals_frame, cfg, device,
                targets.endpoint, is_teacher, energy=energy,
            )
            sids = list(vp)
            yv = targets.frame["value"].reindex(sids).to_numpy(dtype=float)
            err = [abs(a - vp[s]) for s, a in zip(sids, yv) if np.isfinite(a)]
            val_mae = float(np.mean(err)) if err else float("nan")
            # 예측이 상수로 붕괴했는지도 같이 센다 (학습 성립 검사).
            rec["val_mae"] = val_mae
            rec["val_pred_sd"] = float(np.std(list(vp.values())))
            if np.isfinite(val_mae) and val_mae < best_val - 1e-6:
                best_val, best_epoch, since_best = val_mae, epoch, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                since_best += 1
            model.train()
        history.append(rec)
        if heartbeat is not None:
            heartbeat.tick()
        el = time.time() - t_start
        log.info(
            "%s epoch %2d/%d  loss %.4f%s  (%.1f초/epoch · 경과 %.1f분 · 남은 %.1f분)",
            label or ("교사" if is_teacher else "학생"), epoch + 1, epochs,
            total / max(1, n),
            f"  val_mae {rec['val_mae']:.4f}  best {best_val:.4f}" if watch else "",
            el / (epoch + 1), el / 60,
            el / (epoch + 1) * (epochs - epoch - 1) / 60,
        )
        if watch and since_best >= patience:
            log.info("%s: early stop at epoch %d (best val MAE %.4f)",
                     label or "교사", best_epoch + 1, best_val)
            break
    if watch and best_state is not None:
        # ★ 마지막 epoch 가 아니라 **val 이 가장 좋았던** 가중치를 되살린다.
        model.load_state_dict(best_state)
        history.append({"epoch": -1, "restored_best_epoch": float(best_epoch),
                        "restored_best_val_mae": best_val})
    return history


def _predict(
    model: torch.nn.Module,
    store: GraphStore,
    ids: Sequence[str],
    globals_frame: pd.DataFrame | None,
    cfg: GnnTrainConfig,
    device: torch.device,
    endpoint: str,
    is_teacher: bool,
    energy: tuple[pd.DataFrame, pd.DataFrame] | None = None,
) -> dict[str, float]:
    model.eval()
    out: dict[str, float] = {}
    with torch.no_grad():
        for batch_ids in _make_batches(store, ids, cfg, rng=None):
            batch = _collate(store, batch_ids, globals_frame).to(device)
            with autocast_context(device, cfg.mixed_precision):
                if is_teacher:
                    ev, em = _energy_batch(batch_ids, energy, device, batch.node_features.dtype)
                    res = model(batch, energy=ev, energy_mask=em)
                else:
                    res = model(batch)
            for sid, v in zip(batch_ids, res[endpoint].float().cpu().numpy().tolist()):
                out[sid] = float(v)
    return out


def run_distillation(
    features: pd.DataFrame,
    targets: TargetSet,
    split: Split,
    registry_frame: pd.DataFrame,
    graph_dir: str | Path,
    out_dir: str | Path,
    cfg: DistillConfig | None = None,
    *,
    global_columns: Sequence[str] = (),
    is_synthetic: bool = False,
    dynamic_node_dir: str | Path | None = None,
) -> dict[str, Any]:
    """교사 변형들을 돌리고, SED 변형에서만 학생(증류/비증류)을 돌린다.

    ★ 학생은 **정적 store** 로 돌린다. 교사와 같은 store 를 쓰면 학생이 동적
    노드 블록을 입력으로 받아 버리고, 그러면 '정적 입력만으로 교사를 따라간다'
    는 증류의 전제가 깨진다. 권한 가드는 표 Feature 만 보므로 이 실수를 잡지
    못한다 — 그래서 store 를 분리한다.
    """
    cfg = cfg or DistillConfig()
    out = ensure_dir(out_dir)
    device = device_for(cfg.train.prefer_cuda)
    t0 = time.time()

    static_store = GraphStore(graph_dir)
    assign = split.assignment()
    labelled = set(targets.system_ids) & set(map(str, features.index))
    folds = {
        name: static_store.available(sorted(s for s in labelled if assign.get(s) == name))
        for name in ("train", "val", "test", "external_test")
    }
    if len(folds["train"]) < 3 * cfg.inner_folds:
        raise RuntimeError(
            f"{len(folds['train'])} trainable systems is too few for {cfg.inner_folds} "
            "inner folds; a teacher trained on a handful of systems cannot teach anything"
        )

    # student inputs: static only, checked rather than assumed
    cols = [c for c in global_columns if c in features.columns]
    assert_static_only(cols)
    globals_frame = features[cols].astype(float) if cols else pd.DataFrame(index=features.index)
    if len(globals_frame.columns):
        train_sub = globals_frame.loc[[s for s in folds["train"] if s in globals_frame.index]]
        med = train_sub.median(numeric_only=True)
        std = train_sub.std(numeric_only=True).replace(0.0, 1.0)
        globals_frame = ((globals_frame.fillna(med) - med) / std).fillna(0.0)
    n_global = int(globals_frame.shape[1])
    gframe = globals_frame if n_global else None

    probe_static = static_store.get(folds["train"][0])
    n_node_static = int(probe_static["node_features"].shape[1])
    n_edge = int(probe_static["edge_features"].shape[1])
    group_of = registry_frame.set_index("system_id")["protein_group"].to_dict()

    pred_rows: list[dict[str, Any]] = []
    report: dict[str, Any] = {"variants": [], "inner_folds": []}
    hb = Heartbeat(out / "run_progress.json", plan_total_epochs(cfg))

    for variant in cfg.variants:
        if variant.dynamic and dynamic_node_dir is None:
            raise RuntimeError(
                f"변형 {variant.name} 은 동적 노드 블록을 요구하는데 dynamic_node_dir 이 없다. "
                "`build-dynamic-nodes` 를 먼저 돌려야 한다"
            )
        store = DynamicNodeStore(
            graph_dir,
            dynamic_node_dir,
            enabled=variant.dynamic,
            shuffle_seed=cfg.shuffle_seed if variant.shuffle else None,
        )
        energy: tuple[pd.DataFrame, pd.DataFrame] | None = None
        e_cols: list[str] = []
        if variant.energy:
            ev, em, e_cols = energy_source(
                features,
                cfg.energy_columns,
                folds["train"],
                shuffle_seed=cfg.shuffle_seed if variant.shuffle else None,
            )
            if not e_cols:
                raise RuntimeError(
                    f"변형 {variant.name} 은 에너지를 요구하는데 features 에 해당 열이 없다"
                )
            energy = (ev, em)

        probe = store.get(folds["train"][0])
        n_node = int(probe["node_features"].shape[1])
        if variant.dynamic and n_node == n_node_static:
            raise RuntimeError(
                f"변형 {variant.name}: 동적을 켰는데 노드 특징 폭이 정적과 같다({n_node}). "
                "동적 블록이 실제로 붙지 않았다 — 조용히 정적 모델이 될 상황이다"
            )
        teacher_cfg = TeacherConfig(
            **{
                **cfg.teacher.__dict__,
                "n_global_features": n_global,
                "endpoints": (targets.endpoint,),
                "n_energy_features": len(e_cols),
            }
        )
        v_report: dict[str, Any] = {
            "name": variant.name,
            "dynamic": variant.dynamic,
            "energy": variant.energy,
            "shuffle": variant.shuffle,
            "students": variant.students,
            "n_node_features": n_node,
            "n_node_features_static": n_node_static,
            "n_energy_features": len(e_cols),
            "energy_columns": e_cols,
            "seeds": [],
        }
        log.info(
            "변형 %s: 노드특징 %d(정적 %d) · 에너지 %d열 · 학생 %s",
            variant.name, n_node, n_node_static, len(e_cols), variant.students,
        )

        try:
            for seed in cfg.seeds:
                torch.manual_seed(seed)
                np.random.seed(seed)
                seed_rec: dict[str, Any] = {"seed": int(seed)}
                oof: dict[str, float] = {}

                if variant.students:
                    inner = grouped_inner_folds(folds["train"], group_of, cfg.inner_folds, seed)
                    for k, held_out in enumerate(inner):
                        fit_ids = [s for j, f in enumerate(inner) if j != k for s in f]
                        if not fit_ids or not held_out:
                            continue
                        teacher = DynamicTeacher(n_node, n_edge, teacher_cfg).to(device)
                        hb.start_unit(f"{variant.name} inner{k}", cfg.teacher_epochs)
                        _train_one(
                            teacher, store, fit_ids, targets, gframe, cfg.train, device,
                            cfg.teacher_epochs, is_teacher=True, seed=seed * 100 + k,
                            energy=energy, label=f"{variant.name} inner{k}", heartbeat=hb,
                        )
                        got = _predict(
                            teacher, store, held_out, gframe, cfg.train, device,
                            targets.endpoint, True, energy=energy,
                        )
                        oof.update(got)
                        report["inner_folds"].append({
                            "variant": variant.name, "seed": int(seed), "fold": k,
                            "n_fit": len(fit_ids), "n_held_out": len(held_out),
                            "n_predicted": len(got),
                            "groups_disjoint": bool(
                                not ({group_of.get(s) for s in fit_ids}
                                     & {group_of.get(s) for s in held_out})
                            ),
                        })
                        del teacher
                        _free(device)

                full_teacher = DynamicTeacher(n_node, n_edge, teacher_cfg).to(device)
                seed_rec["teacher_parameters"] = full_teacher.n_parameters()
                hb.start_unit(f"{variant.name} 전체교사", cfg.teacher_epochs)
                hist = _train_one(
                    full_teacher, store, folds["train"], targets, gframe, cfg.train, device,
                    cfg.teacher_epochs, is_teacher=True, seed=seed, energy=energy,
                    label=f"{variant.name} 전체교사", heartbeat=hb,
                    val_ids=folds["val"], patience=cfg.patience,
                )
                # ★ 항목 3(정상 학습 확인)을 위해 학습 오차·검증 오차·예측 분포를
                #   시드마다 남긴다. 옛 실행에는 train loss 만 있었다.
                seed_rec["history"] = hist
                seed_rec["patience"] = int(cfg.patience)
                seed_rec["n_epochs_ran"] = int(sum(1 for r in hist if r.get("epoch", -1) >= 0))
                seed_rec["train_loss_first"] = float(hist[0]["loss"]) if hist else float("nan")
                _done = [r for r in hist if r.get("epoch", -1) >= 0]
                seed_rec["train_loss_last"] = float(_done[-1]["loss"]) if _done else float("nan")
                _restored = [r for r in hist if r.get("epoch", -1) == -1]
                if _restored:
                    seed_rec["best_epoch"] = int(_restored[-1]["restored_best_epoch"]) + 1
                    seed_rec["best_val_mae"] = float(_restored[-1]["restored_best_val_mae"])
                for fold_name in ("val", "test", "external_test"):
                    if not folds[fold_name]:
                        continue
                    preds = _predict(
                        full_teacher, store, folds[fold_name], gframe, cfg.train, device,
                        targets.endpoint, True, energy=energy,
                    )
                    for sid, v in preds.items():
                        pred_rows.append({
                            "model": variant.name, "kind": "dynamic_teacher", "cohort": "full",
                            "fold": fold_name, "seed": int(seed), "system_id": sid,
                            "endpoint": targets.endpoint,
                            "y_true": float(targets.frame.loc[sid, "value"]),
                            "y_pred": float(v), "is_synthetic": bool(is_synthetic),
                        })
                del full_teacher
                _free(device)

                if variant.students:
                    student_cfg = student_from_teacher_config(teacher_cfg)
                    seed_rec["n_oof_teacher_predictions"] = len(oof)
                    for name, weight in (
                        (f"student_distilled__{variant.name}", cfg.distill_weight),
                        (f"student_control__{variant.name}", 0.0),
                    ):
                        torch.manual_seed(seed)   # identical initialisation for the pair
                        student = StaticGNN(n_node_static, n_edge, student_cfg).to(device)
                        hb.start_unit(name, cfg.student_epochs)
                        hist = _train_one(
                            student, static_store, folds["train"], targets, gframe, cfg.train,
                            device, cfg.student_epochs, is_teacher=False,
                            distill_targets=oof if weight > 0 else None,
                            distill_weight=weight, seed=seed, label=name, heartbeat=hb,
                        )
                        seed_rec[name] = {"final_loss": hist[-1]["loss"] if hist else None}
                        for fold_name, ids in folds.items():
                            if not ids:
                                continue
                            preds = _predict(
                                student, static_store, ids, gframe, cfg.train, device,
                                targets.endpoint, False,
                            )
                            for sid, v in preds.items():
                                pred_rows.append({
                                    "model": name, "kind": "static_student", "cohort": "full",
                                    "fold": fold_name, "seed": int(seed), "system_id": sid,
                                    "endpoint": targets.endpoint,
                                    "y_true": float(targets.frame.loc[sid, "value"]),
                                    "y_pred": float(v), "is_synthetic": bool(is_synthetic),
                                })
                        torch.save(
                            {"state_dict": student.state_dict(),
                             "model_config": student_cfg.__dict__, "seed": seed,
                             "endpoint": targets.endpoint, "distill_weight": weight,
                             "global_columns": cols, "split_hash": split.hash,
                             "is_synthetic": bool(is_synthetic)},
                            ensure_dir(out / "fitted") / f"{name}_seed{seed}.pt",
                        )
                        del student
                        _free(device)
                v_report["seeds"].append(seed_rec)
        except torch.cuda.OutOfMemoryError as exc:                      # noqa: PERF203
            # ★ 명시적으로 잡는다. 잡지 않으면 변형 하나가 전체 실행을 죽이고,
            #   더 나쁘게는 부분 결과가 '완료' 로 보인다.
            v_report["status"] = "cuda_out_of_memory"
            v_report["error"] = str(exc)[:300]
            v_report["hint"] = (
                f"batch_size={cfg.train.batch_size}, "
                f"max_nodes_per_batch={cfg.train.max_nodes_per_batch} 로 8 GiB 를 넘었다. "
                "둘 중 하나를 줄여 다시 돌릴 것"
            )
            log.error("변형 %s: CUDA OOM — %s", variant.name, v_report["hint"])
            _free(device)
        else:
            v_report["status"] = "ok"
        v_report["graph_store_stats"] = dict(store.stats)
        report["variants"].append(v_report)

    predictions = pd.DataFrame(pred_rows)
    write_parquet(predictions, out / "distill_predictions.parquet")
    ok_variants = [v["name"] for v in report["variants"] if v.get("status") == "ok"]
    summary = {
        "endpoint": targets.endpoint,
        "split_scheme": split.scheme,
        "split_hash": split.hash,
        "device": str(device),
        "inner_folds": cfg.inner_folds,
        "distill_weight": cfg.distill_weight,
        "fold_sizes": {k: len(v) for k, v in folds.items()},
        "n_global_features": n_global,
        "student_global_columns": cols,
        "dynamic_node_dir": str(dynamic_node_dir) if dynamic_node_dir else None,
        "variants_ok": ok_variants,
        "variants_failed": [
            {"name": v["name"], "status": v.get("status")}
            for v in report["variants"] if v.get("status") != "ok"
        ],
        "models": sorted(predictions["model"].unique().tolist()) if len(predictions) else [],
        "report": report,
        "wall_seconds": float(time.time() - t0),
        "is_synthetic": bool(is_synthetic),
        "evidence_status": (
            "SYNTHETIC - plumbing check only, not a scientific result"
            if is_synthetic
            else "real experimental targets"
        ),
        "notes": [
            "teacher_static vs teacher_dynamic 이 동적 블록의 효과를 분리한다. "
            "구조·깊이·폭·시드가 같고 입력만 다르다.",
            "teacher_sed_SHUFFLED 는 음성 대조다. 동적 블록은 시스템 자신의 리간드 "
            "노드끼리 섞고, 에너지는 train 시스템끼리 섞는다. 셔플 후에도 이득이 "
            "남으면 그 이득은 MD/에너지에서 온 것이 아니다.",
            "동적 블록은 리간드 원자에만 붙는다. 단백질 원자는 두 계의 색인이 달라 "
            "이을 수 없다(실측: 색인 join 이 에지 11,057개 중 0개 매칭).",
            "학생은 정적 store 로 돌린다. 교사와 같은 store 를 쓰면 학생이 동적 "
            "블록을 입력으로 받아 증류의 전제가 깨진다.",
            "student_distilled vs student_control 만이 증류 효과를 분리한다: "
            "구조·시드·데이터가 같다.",
            "증류에 쓰인 교사 예측은 단백질 군집에 대해 out-of-fold 다.",
        ],
    }
    write_json(summary, out / "distill_summary.json")
    # ★ 끝났으면 심장박동을 지운다. 남겨두면 현황판이 끝난 실행의 ETA 를 계속 보여준다.
    try:
        (out / "run_progress.json").unlink(missing_ok=True)
    except OSError:
        pass
    return summary
