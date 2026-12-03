"""공개 전 재배포 조건 점검 (TASKS v1.0 남은 항목).

규칙은 `docs/data_sources.md` §5 에 있다:
  · PDBbind / CASF = **재배포 금지로 간주** → 구조·색인·실험 친화도를 넣지 않는다
  · AI3 = 재배포 허용(저작권·귀속 고지 유지) 단 **"synthetic data"** → 라벨로 쓰지 않는다
  · 넣는 것: 코드 · 분할 manifest(system_id 목록) · **집계** 지표 · 문서

★★ 2026-12-01 정정 — **익명화를 재배포 허가의 근거로 삼지 않는다.** 시스템 ID 를
   해시로 가려도 실험값 자체는 그대로 넘어간다. 공개 사본에서는 해당 파일을
   **제외**하고, `scripts/verify_public_no_labels.py` 로 따로 확인한다.

이 스크립트는 **git 이 추적 중인 파일만** 검사한다(= 공개되면 함께 나가는 것).

  python scripts/check_redistribution.py            # 점검만
  python scripts/check_redistribution.py --sanitize # 위반 파일을 익명화해 덮어쓴다

익명화: `system_id` → salt 를 섞은 해시 12자. salt 는 `.redistribution_salt`
(gitignore 대상)에 남으므로 **로컬에서는 되돌릴 수 있고 공개본에서는 못 잇는다.**
집계 수치(MAE·군집 순열검정)는 그대로 재현된다 — `protein_group` 을 함께 넣는다.
"""
from __future__ import annotations
import argparse, hashlib, json, pathlib, secrets, subprocess
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
SALT_FILE = ROOT / ".redistribution_salt"
# 실험 친화도를 시스템 단위로 담은 열 (PDBbind 색인의 내용 그 자체)
LABEL_COLS = {"y_true", "value", "value_molar", "pX", "affinity"}
# 구조·분자 동정 정보
STRUCT_COLS = {"ligand_smiles", "ligand_inchikey", "smiles", "inchikey",
               "protein_sequence", "sequence"}


def tracked_files() -> list[pathlib.Path]:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout
    return [ROOT / f for f in out.splitlines() if f and (ROOT / f).exists()]


def read_cols(p: pathlib.Path):
    ext = p.name.lower()
    try:
        if ext.endswith(".parquet"):
            return pd.read_parquet(p)
        if ext.endswith(".csv") or ext.endswith(".csv.gz"):
            return pd.read_csv(p)
    except Exception:
        return None
    return None


def salt() -> str:
    if not SALT_FILE.exists():
        SALT_FILE.write_text(secrets.token_hex(16))
    return SALT_FILE.read_text().strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sanitize", action="store_true")
    a = ap.parse_args()

    findings = []
    for p in tracked_files():
        df = read_cols(p)
        if df is None:
            continue
        cols = {str(c) for c in df.columns}
        lab = sorted(cols & LABEL_COLS)
        stc = sorted(cols & STRUCT_COLS)
        has_sid = "system_id" in cols
        if (lab or stc) and has_sid:
            findings.append(dict(
                file=str(p.relative_to(ROOT)), rows=len(df),
                n_systems=int(df.system_id.nunique()),
                라벨열=",".join(lab), 구조열=",".join(stc),
            ))

    print("=== 추적 파일 중 '시스템 ↔ 실험값/구조' 를 함께 담은 것 ===")
    if not findings:
        print("  없음 ✅")
    else:
        print(pd.DataFrame(findings).to_string(index=False))
        pairs = set()
        for f in findings:
            df = read_cols(ROOT / f["file"])
            for c in f["라벨열"].split(","):
                if c:
                    pairs |= set(zip(df.system_id, df[c].round(6)))
        print(f"\n★ 노출되는 (시스템, 실험값) 고유 쌍: {len(pairs):,}")
        print("  PDBbind 색인 19,443 레코드 대비 "
              f"{len({s for s, _ in pairs}) / 19_443:.1%}")
        print("\n→ `docs/data_sources.md` §5 는 PDBbind 를 **재배포 금지로 간주**한다.")
        print("   ★ 이 종료코드 1 은 '포장이 잘못됐다' 가 아니라 **로컬 저장소에는")
        print("     실험 라벨이 그대로 있다** 는 정상 신호다. 공개하면 안 되는 것은")
        print("     이 저장소 자체이고, 공개 사본은 따로 만든다.")
        print("   ★★ 익명화로 갈음하지 않는다 — 시스템 ID 를 해시로 가려도 **실험값")
        print("     자체는 그대로 넘어간다**. 공개 사본에서는 그 파일을 **제외**한다.")
        print("     만드는 쪽: `scripts/build_public_release.py` ·")
        print("                `scripts/build_portfolio_review.py`")
        print("     확인하는 쪽: `scripts/verify_public_no_labels.py` (독립 재검사)")

    if a.sanitize and findings:
        s = salt()
        reg = pd.read_parquet(ROOT / "artifacts/splits/pdbbind_all_registry.parquet")
        gmap = dict(zip(reg.system_id, reg.protein_group))
        backup = ROOT / "artifacts/audit/_private_backup"
        backup.mkdir(parents=True, exist_ok=True)
        for f in findings:
            p = ROOT / f["file"]
            df = read_cols(p)
            # ★ 익명화 전 원본을 gitignore 경로에 남긴다. tuned_predictions 처럼
            #   추적본이 유일본인 파일이 있어서, 백업 없이 덮어쓰면 되돌릴 수 없다.
            b = backup / f["file"].replace("/", "__")
            if not b.exists():
                (df.to_parquet(b, index=False) if p.name.endswith(".parquet")
                 else df.to_csv(b, index=False))
            df["protein_group"] = df.system_id.map(gmap)
            df["system_id"] = [
                hashlib.sha256((s + str(x)).encode()).hexdigest()[:12] for x in df.system_id]
            if p.name.endswith(".parquet"):
                df.to_parquet(p, index=False)
            else:
                df.to_csv(p, index=False)
            print(f"  익명화 {f['file']}")
        print(f"\nsalt 저장 {SALT_FILE}  (gitignore 확인 필요)")

    # 참고: 분할 manifest 는 system_id 목록뿐인지 확인
    sp = json.loads((ROOT / "artifacts/splits/pdbbind_all__cold_protein.json").read_text())
    extra = set(sp) - {"counts", "discarded", "external_test", "scheme",
                       "split_hash", "stats", "test", "train", "val"}
    print(f"\n분할 manifest 추가 키: {sorted(extra) or '없음 ✅ (system_id 목록과 통계뿐)'}")
    return 1 if findings and not a.sanitize else 0


if __name__ == "__main__":
    raise SystemExit(main())
