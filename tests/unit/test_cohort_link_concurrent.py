"""코호트 링크 폴더가 **동시 호출**을 견디는가.

★ 왜: 옛 판본은 폴더를 무조건 지우고 다시 만들었다.
    for old in out.glob("*.npz"): old.unlink()
  프로세스 4개를 동시에 돌리니 서로의 링크를 지워 FileNotFoundError 가 났다
  (원격 병렬 실행에서 phase2 4건 · phase3 11건이 이 때문에 죽었다).

여기서 검사하는 것:
  1. 같은 폴더로 두 번 불러도 결과가 같다 (멱등)
  2. 스레드 8개가 동시에 불러도 링크가 하나도 사라지지 않는다
  3. 옛 동작(무조건 삭제)이면 2번이 **실패해야** 한다 — 양성 대조
"""
from __future__ import annotations

import pathlib
import sys
import threading

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from run_phase2 import link_cohort_graphs  # noqa: E402


def _make(graphs: pathlib.Path, n: int) -> set[str]:
    graphs.mkdir(parents=True, exist_ok=True)
    names = set()
    for i in range(n):
        nm = f"sys{i:03d}"
        np.savez(graphs / f"{nm}.npz", x=np.zeros(2))
        names.add(nm)
    return names


def test_idempotent(tmp_path):
    g = tmp_path / "graphs"
    names = _make(g, 20)
    out = tmp_path / "cohort"
    a = link_cohort_graphs(g, out, names)
    before = {f.stem for f in out.glob("*.npz")}
    b = link_cohort_graphs(g, out, names)
    after = {f.stem for f in out.glob("*.npz")}
    assert a == b == 20
    assert before == after == names


def test_shrinks_when_cohort_shrinks(tmp_path):
    g = tmp_path / "graphs"
    names = _make(g, 20)
    out = tmp_path / "cohort"
    link_cohort_graphs(g, out, names)
    small = set(sorted(names)[:5])
    n = link_cohort_graphs(g, out, small)
    assert n == 5
    assert {f.stem for f in out.glob("*.npz")} == small


def test_concurrent_calls_never_lose_links(tmp_path):
    """동시 호출 8개 — 중간에 링크가 사라지면 실패다."""
    g = tmp_path / "graphs"
    names = _make(g, 60)
    out = tmp_path / "cohort"
    lost: list[str] = []
    stop = threading.Event()

    def watcher():
        # 돌아가는 동안 계속 세어 본다. 한 번이라도 부족하면 기록한다.
        while not stop.is_set():
            have = {f.stem for f in out.glob("*.npz")}
            if have and have != names:
                missing = names - have
                if missing:
                    lost.append(f"{len(missing)}개 사라짐")
            # 링크가 가리키는 대상이 실제로 있는지도 본다
            for f in list(out.glob("*.npz")):
                if not f.exists():          # 끊어진 링크
                    lost.append(f"끊어진 링크 {f.name}")

    link_cohort_graphs(g, out, names)       # 먼저 한 번 채운다
    w = threading.Thread(target=watcher, daemon=True)
    w.start()
    threads = [threading.Thread(target=link_cohort_graphs, args=(g, out, names))
               for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    stop.set()
    w.join(timeout=2)
    assert {f.stem for f in out.glob("*.npz")} == names
    assert not lost, f"동시 호출 중 링크가 흔들렸다: {lost[:4]}"


def test_old_behaviour_would_fail(tmp_path):
    """양성 대조: 옛 방식(무조건 삭제)이면 동시 호출에서 링크가 사라진다."""
    g = tmp_path / "graphs"
    names = _make(g, 60)
    out = tmp_path / "cohort"
    out.mkdir()

    def old_style(graphs, o, safe):
        for stale in o.glob("*.npz"):
            stale.unlink()
        for nm in sorted(safe):
            src = graphs / f"{nm}.npz"
            if src.exists():
                try:
                    (o / f"{nm}.npz").symlink_to(src)
                except FileExistsError:
                    pass

    old_style(g, out, names)
    seen_short = []
    stop = threading.Event()

    def watcher():
        while not stop.is_set():
            have = {f.stem for f in out.glob("*.npz")}
            if have != names:
                seen_short.append(len(have))

    w = threading.Thread(target=watcher, daemon=True)
    w.start()
    ts = [threading.Thread(target=old_style, args=(g, out, names)) for _ in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    stop.set()
    w.join(timeout=2)
    # 옛 방식은 반드시 중간에 부족한 상태를 만든다. 안 만들면 이 시험이 무의미하다.
    assert seen_short, "옛 방식이 흔들리지 않았다 — 이 대조가 작동하지 않는다"
