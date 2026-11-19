"""Audit the 11/22 final ablation status.

Checks Panel A against the already-audited paper-v1 JSON, Panel B against the
frozen-model document, and the Markdown table against both.

A PASS here does not mean S6 is complete: the script must report PARTIAL when
S6 is still PENDING_ASSET.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "results" / "ablation_final.json"
PAPER = ROOT / "results" / "ablation_paper_v1.json"
DOC = ROOT / "docs" / "ablation-final.md"
FREEZE = ROOT / "docs" / "MODEL_FREEZE.md"

ROW = re.compile(
    r"^\|\s*(S[0-7])\s*\|\s*([^|]+?)\s*\|\s*(\d+)\*?\s*\|"
    r"\s*([0-9.]+)\s*±\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*±\s*([0-9.]+)\s*\|"
    r"\s*([0-9.]+)\s*±\s*([0-9.]+)\s*\|"
)


def main() -> int:
    final = json.loads(FINAL.read_text(encoding="utf-8"))
    paper = json.loads(PAPER.read_text(encoding="utf-8"))
    paper_rows = {row["id"]: row for row in paper["rows"]}
    panel_a = {row["id"]: row for row in final["panels"]["genimage_shard0"]["rows"]}
    failures: list[str] = []

    if list(panel_a) != ["S0", "S1", "S2", "S3", "S4", "S7"]:
        failures.append(f"Panel A ids: {list(panel_a)}")

    for sid, row in panel_a.items():
        base = paper_rows[sid]
        for field in ("system", "dim"):
            if row[field] != base[field]:
                failures.append(f"{sid}.{field}: {row[field]!r} != {base[field]!r}")
        for metric in ("seen", "adm", "glide"):
            if row[metric] != base[metric]:
                failures.append(f"{sid}.{metric}: {row[metric]} != {base[metric]}")

    wild = {row["id"]: row for row in final["panels"]["wildfake_final"]["rows"]}
    if wild["S5"]["val_auroc"] != 0.9785:
        failures.append("S5 val AUROC mismatch")
    if wild["S5"]["test_auroc"] != 0.9761:
        failures.append("S5 test AUROC mismatch")
    if wild["S5"]["test_tpr_at_1pct_fpr"] != 0.6837:
        failures.append("S5 TPR mismatch")
    if wild["S6"]["status"] != "PENDING_ASSET":
        failures.append("S6 must remain PENDING_ASSET in this revision")

    f1 = {row["id"]: row for row in final["panels"]["f1_fusion_canonical"]["rows"]}
    expected_f1 = {
        "F1-native": (0.9506, 0.0030, 0.9255, 0.0049),
        "F1-canonical": (0.9435, 0.0033, 0.9079, 0.0062),
    }
    for sid, expected in expected_f1.items():
        got = (
            f1[sid]["all_real"]["mean"],
            f1[sid]["all_real"]["std"],
            f1[sid]["matched_real"]["mean"],
            f1[sid]["matched_real"]["std"],
        )
        if got != expected:
            failures.append(f"{sid}: {got} != {expected}")

    freeze = FREEZE.read_text(encoding="utf-8")
    for value in ("0.9785", "0.9761", "0.6837"):
        if value not in freeze:
            failures.append(f"MODEL_FREEZE missing S5 value {value}")

    text = DOC.read_text(encoding="utf-8")
    seen_a: set[str] = set()
    for line in text.splitlines():
        match = ROW.match(line)
        if not match:
            continue
        sid = match.group(1)
        seen_a.add(sid)
        doc = (
            match.group(2).strip(),
            int(match.group(3)),
            float(match.group(4)),
            float(match.group(5)),
            float(match.group(6)),
            float(match.group(7)),
            float(match.group(8)),
            float(match.group(9)),
        )
        row = panel_a[sid]
        want = (
            row["system"],
            row["dim"],
            row["seen"]["mean"],
            row["seen"]["std"],
            row["adm"]["mean"],
            row["adm"]["std"],
            row["glide"]["mean"],
            row["glide"]["std"],
        )
        if doc != want:
            failures.append(f"{sid} Markdown {doc} != JSON {want}")

    if seen_a != set(panel_a):
        failures.append(f"Markdown Panel A ids {sorted(seen_a)} != {list(panel_a)}")

    for value in (
        "0.9785",
        "0.9761",
        "0.6837",
        "PENDING_ASSET",
        "0.9506",
        "0.9435",
        "0.9255",
        "0.9079",
        "0.0071",
        "0.0176",
    ):
        if value not in text:
            failures.append(f"ablation-final.md missing {value}")

    if failures:
        print("FAIL")
        for failure in failures:
            print(" -", failure)
        return 1

    print("PASS: Panel A matches paper-v1 JSON; Panel C F1 fusion/canonical is complete")
    print("PASS: S5 matches freeze")
    print("PARTIAL: frozen S6 is PENDING_ASSET; the S5/S6 comparison is still incomplete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
