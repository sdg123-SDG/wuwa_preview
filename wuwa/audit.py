"""Perform read-only checks against primary data and frozen experiment ledgers."""

import json
from pathlib import Path
import subprocess

from .contracts import (
    ROOT,
    TIMELINE,
    KEYFRAMES,
    REPORT,
    SITE,
    VERSIONS,
    audit_episode,
    digest,
    read,
    require,
)


def check_hashes(base, manifest):
    for rel, sha in manifest.items():
        path = base / rel
        require(path.is_file() and digest(path) == sha, f"缺失或校验失败 {rel}")
    print(f"{base.name} 通过 {len(manifest):,} 项校验")


def audit(work: Path):
    r = work / "research"
    rows = [audit_episode(work, v) for v in VERSIONS]
    require(rows == read(ROOT / "results/episodes.json"), "逐期产量与冻结版本不一致")
    check_hashes(r / TIMELINE, read(r / TIMELINE / "verification/inventory.json")["sha256"])
    check_hashes(work, read(r / TIMELINE / "survey.json")["sha256"])
    check_hashes(r / KEYFRAMES, read(r / KEYFRAMES / "verification/cold_extended_hashes.json"))
    check_hashes(r / KEYFRAMES, read(r / KEYFRAMES / "verification/code.json"))
    report = r / REPORT
    ledger = (report / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    check_hashes(report, {path: sha for sha, path in (s.split("  ", 1) for s in ledger)})
    baseline = report / "bench/site.json"
    new = subprocess.check_output(
        ["node", str(ROOT / "tools/site_metrics.cjs"), str(r / SITE / "first")]
    )
    metrics = json.loads(new)
    public = read(ROOT / "results/alignment.json")
    for row, expected in zip(metrics, public, strict=True):
        require({k: row[k] for k in expected} == expected, f"{row['v']} 公开对齐数据不符")
    require(metrics == read(baseline)["metrics"], "前端配图重排与评测不符")
    print("9 期交付、网页与报告校验通过")
