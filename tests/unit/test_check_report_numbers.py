"""문서 수치 체커 자체를 시험한다.

★ 이 테스트가 없으면 체커는 **항상 "0건"** 을 돌려줄 수 있다. 실제로 이 저장소에서
그런 일이 있었다: "0.xxx 칸이 있는 표 행은 건너뛴다"는 화이트리스트 한 줄 때문에
표 50줄이 조용히 검사에서 빠졌고, 그래도 출력은 "어긋난 줄 12건"으로 그럴듯했다.
→ [[verify-the-verifier]] · 그래서 **틀린 숫자를 심어** 잡히는지 먼저 본다.
"""
from __future__ import annotations

import pathlib
import sys

import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import check_report_numbers as crn  # noqa: E402


@pytest.fixture()
def allowed() -> dict[str, set[str]]:
    sb = pd.DataFrame([dict(
        model="static_ligand", run="tab_r1", cohort="full", fold="test",
        mae_predavg=1.0952, mae_seedmean=1.0993, mae_seedmin=1.0911, mae_seedmax=1.1085,
        mae_ci_low=1.0040, mae_ci_high=1.1860, rmse_predavg=1.3880,
        mae_seed_values="1.0982;1.1085;1.0911",
    )])
    return crn.allowed_values(sb)


def _doc(tmp_path: pathlib.Path, monkeypatch, text: str) -> tuple[pd.DataFrame, list[str]]:
    (tmp_path / "D.md").write_text(text, encoding="utf-8")
    monkeypatch.setattr(crn, "ROOT", tmp_path)
    return crn.scan(["D.md"], crn.allowed_values(pd.DataFrame([dict(
        model="static_ligand", run="r", cohort="full", fold="test",
        mae_predavg=1.0952, mae_seedmean=1.0993, mae_seedmin=1.0911, mae_seedmax=1.1085,
        mae_ci_low=1.0040, mae_ci_high=1.1860, rmse_predavg=1.3880,
        mae_seed_values="1.0982;1.1085;1.0911")])))


def test_planted_wrong_number_is_caught(tmp_path, monkeypatch):
    bad, _ = _doc(tmp_path, monkeypatch, "## 결과\n\n`static_ligand` 의 test MAE 는 1.2345 다.\n")
    assert len(bad) == 1, "심은 틀린 숫자를 못 잡았다"
    assert bad.iloc[0]["number"] == "1.2345"


def test_correct_numbers_pass(tmp_path, monkeypatch):
    bad, _ = _doc(tmp_path, monkeypatch,
                  "## 결과\n\n`static_ligand` 예측평균 1.0952 · 시드평균 1.0993 · "
                  "CI [1.004, 1.186] · RMSE 1.388\n")
    assert bad.empty, f"맞는 숫자를 틀렸다고 했다: {bad.to_dict('records')}"


def test_rounded_forms_pass(tmp_path, monkeypatch):
    """1.0952 를 1.095 로 적어도 통과해야 한다(문서는 3자리로 쓴다)."""
    bad, _ = _doc(tmp_path, monkeypatch, "## 결과\n\n`static_ligand` 1.095\n")
    assert bad.empty


def test_version_mark_on_the_line_excuses_an_old_number(tmp_path, monkeypatch):
    bad, _ = _doc(tmp_path, monkeypatch,
                  "## 결과\n\n`static_ligand` 1.2345 (시드0 판본)\n")
    assert bad.empty, "줄에 판본 표시가 있는데도 잡았다"


def test_version_mark_on_the_heading_covers_subsections(tmp_path, monkeypatch):
    """★ 하위 절이 상위 절의 표시를 물려받아야 한다(오탐 3건의 원인이었다)."""
    text = ("## 7.1 옛 표 — 2026-11-29 판본\n\n"
            "`static_ligand` 1.2345\n\n"
            "### 7.1.1 더 들어간 절\n\n"
            "`static_ligand` 1.3456\n")
    bad, skipped = _doc(tmp_path, monkeypatch, text)
    assert bad.empty, f"판본 표시된 절 안인데 잡았다: {bad.to_dict('records')}"
    assert len(skipped) == 1 and "판본 표시" in skipped[0]


def test_a_new_section_after_a_marked_one_is_checked_again(tmp_path, monkeypatch):
    """★ 음성 대조의 반대: 표시가 **끝나면** 다시 검사해야 한다.

    같은 깊이의 새 절이 오면 면제가 풀린다. 안 풀리면 문서 뒷부분 전체가
    조용히 검사에서 빠진다.
    """
    text = ("## 7.1 옛 표 — 2026-11-29 판본\n\n`static_ligand` 1.2345\n\n"
            "## 7.6 정본\n\n`static_ligand` 1.8765\n")
    bad, _ = _doc(tmp_path, monkeypatch, text)
    assert len(bad) == 1 and bad.iloc[0]["number"] == "1.8765", \
        "판본 면제가 다음 절까지 번졌다"


def test_numbers_outside_the_mae_range_are_ignored(tmp_path, monkeypatch):
    """p값·상관계수(<1.0)와 큰 값은 MAE 주장이 아니다."""
    bad, _ = _doc(tmp_path, monkeypatch,
                  "## 결과\n\n| `static_ligand` | 0.424 | 0.228 | 2.500 |\n")
    assert bad.empty


def test_missing_file_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(crn, "ROOT", tmp_path)
    bad, _ = crn.scan(["없는문서.md"], {})
    assert list(bad.status) == ["파일 없음"]
