"""Audit the 11/22 final ablation package.

Panel A is checked against the already-audited paper-v1 JSON. Panel B is checked
against the detailed five-seed S5/S6 JSON, including the seed-0 reproduction of
the frozen model. Panel C is checked against the F1 native-vs-canonical result.
The Markdown tables are checked against the JSON.

A PASS means the final package is complete: S6 is no longer pending.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "results" / "ablation_final.json"
S5S6 = ROOT / "results" / "ablation_s5_s6_final.json"
PAPER = ROOT / "results" / "ablation_paper_v1.json"
DOC = ROOT / "docs" / "ablation-final.md"
FREEZE = ROOT / "docs" / "MODEL_FREEZE.md"

PANEL_A_ROW = re.compile(
    r"^\|\s*(S[0-7])\s*\|\s*([^|]+?)\s*\|\s*(\d+)\*?\s*\|"
    r"\s*([0-9.]+)\s*±\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*±\s*([0-9.]+)\s*\|"
    r"\s*([0-9.]+)\s*±\s*([0-9.]+)\s*\|"
)
PANEL_B_ROW = re.compile(
    r"^\|\s*(S5|S6)\s*\|\s*([^|]+?)\s*\|"
    r"\s*([0-9.]+)\s*±\s*([0-9.]+)\s*\|"
    r"\s*([0-9.]+)\s*±\s*([0-9.]+)\s*\|"
    r"\s*([0-9.]+)\s*±\s*([0-9.]+)\s*\|"
)

FROZEN_S5 = (0.9785, 0.9761, 0.6837)


def close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(float(a) - float(b)) <= tol


def main() -> int:
    final = json.loads(FINAL.read_text(encoding="utf-8"))
    s5s6 = json.loads(S5S6.read_text(encoding="utf-8"))
    paper = json.loads(PAPER.read_text(encoding="utf-8"))
    freeze = json.loads(
        (ROOT / "artifacts" / "models" / "clipdino_mean_latefusion_v1.json").read_text(
            encoding="utf-8"
        )
    )
    paper_rows = {row["id"]: row for row in paper["rows"]}
    panel_a = {row["id"]: row for row in final["panels"]["genimage_shard0"]["rows"]}
    panel_b = {row["id"]: row for row in final["panels"]["wildfake_final"]["rows"]}
    panel_c = {row["id"]: row for row in final["panels"]["f1_fusion_canonical"]["rows"]}
    detailed = {
        system: s5s6["summary"][system] for system in ("s5", "s6")
    }
    failures: list[str] = []

    # --- Panel A ---------------------------------------------------------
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

    # --- Panel B: five-seed source and summary ---------------------------
    if s5s6.get("status") != "COMPLETE":
        failures.append(f"S5/S6 source status: {s5s6.get('status')}")
    if s5s6.get("protocol", {}).get("seeds") != [0, 1, 2, 3, 4]:
        failures.append("S5/S6 source seeds are not 0-4")
    if final["panels"]["wildfake_final"]["seed_set"] != [0, 1, 2, 3, 4]:
        failures.append("Panel B seed_set is not 0-4")
    if final["panels"]["wildfake_final"]["evidence_status"] != "REPRODUCED-FROM-CACHE":
        failures.append("Panel B evidence_status is not REPRODUCED-FROM-CACHE")
    if set(panel_b) != {"S5", "S6"}:
        failures.append(f"Panel B ids: {sorted(panel_b)}")

    expected = {
        "S5": {
            "val_auroc": detailed["s5"]["val_auroc"],
            "test_auroc": detailed["s5"]["test_auroc"],
            "test_tpr_at_1pct_fpr": detailed["s5"]["test_tpr_at_1pct_fpr"],
        },
        "S6": {
            "val_auroc": detailed["s6"]["val_auroc"],
            "test_auroc": detailed["s6"]["test_auroc"],
            "test_tpr_at_1pct_fpr": detailed["s6"]["test_tpr_at_1pct_fpr"],
        },
    }
    for sid, metrics in expected.items():
        row = panel_b[sid]
        if row["status"] != "REFIT-PER-SEED":
            failures.append(f"{sid}.status: {row['status']}")
        for metric, values in metrics.items():
            for field in ("mean", "std"):
                got = row[metric][field]
                if not close(got, values[field], 5e-5):
                    failures.append(
                        f"{sid}.{metric}.{field}: {got} != {values[field]}"
                    )
        if row["seed_set"] != [0, 1, 2, 3, 4]:
            failures.append(f"{sid}.seed_set: {row['seed_set']}")

    frozen_ref = panel_b["S5"]["frozen_single_split"]
    for field, value in zip(
        ("val_auroc", "test_auroc", "test_tpr_at_1pct_fpr"), FROZEN_S5
    ):
        if not close(frozen_ref[field], value):
            failures.append(f"S5 frozen {field}: {frozen_ref[field]} != {value}")

    repro = final["panels"]["wildfake_final"]["seed0_frozen_reproduction"]
    if not repro.get("passed"):
        failures.append("seed-0 frozen reproduction did not pass")
    if repro["selected_c"] != {
        "clip": freeze["model"]["clip_selected_c"],
        "dino_native": freeze["model"]["dino_selected_c"],
    }:
        failures.append("seed-0 selected C differs from the freeze report")
    for field in ("s5_val_auroc", "s5_test_auroc", "s5_test_tpr_at_1pct_fpr"):
        want = repro["expected"][field]
        got = repro["observed"][field]
        tol = (
            repro["tolerance"]["tpr_at_1pct_fpr"]
            if field == "s5_test_tpr_at_1pct_fpr"
            else repro["tolerance"]["auroc"]
        )
        if abs(got - want) > tol:
            failures.append(f"seed-0 {field}: delta {abs(got - want):.3g} > {tol}")

    delta = final["panels"]["wildfake_final"]["delta_s6_minus_s5"]
    if not close(
        delta["test_auroc"]["mean"],
        detailed["s6"]["test_auroc"]["mean"]
        - detailed["s5"]["test_auroc"]["mean"],
        5e-5,
    ):
        failures.append("Panel B test AUROC delta does not match the source")
    if not close(
        delta["test_tpr_at_1pct_fpr"],
        detailed["s6"]["test_tpr_at_1pct_fpr"]["mean"]
        - detailed["s5"]["test_tpr_at_1pct_fpr"]["mean"],
        5e-5,
    ):
        failures.append("Panel B TPR delta does not match the source")

    # --- Panel C ---------------------------------------------------------
    expected_f1 = {
        "F1-native": (0.9506, 0.0030, 0.9255, 0.0049),
        "F1-canonical": (0.9435, 0.0033, 0.9079, 0.0062),
    }
    for sid, values in expected_f1.items():
        got = (
            panel_c[sid]["all_real"]["mean"],
            panel_c[sid]["all_real"]["std"],
            panel_c[sid]["matched_real"]["mean"],
            panel_c[sid]["matched_real"]["std"],
        )
        if got != values:
            failures.append(f"{sid}: {got} != {values}")

    # --- Frozen report and Markdown --------------------------------------
    freeze_text = FREEZE.read_text(encoding="utf-8")
    for value in ("0.9785", "0.9761", "0.6837"):
        if value not in freeze_text:
            failures.append(f"MODEL_FREEZE missing S5 value {value}")

    text = DOC.read_text(encoding="utf-8")
    if "Status: **COMPLETE**" not in text:
        failures.append("ablation-final.md is not marked COMPLETE")
    if "PENDING_ASSET" in text:
        failures.append("ablation-final.md still mentions PENDING_ASSET")

    seen_a: set[str] = set()
    seen_b: set[str] = set()
    for line in text.splitlines():
        match = PANEL_A_ROW.match(line)
        if match:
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
            continue
        match = PANEL_B_ROW.match(line)
        if not match:
            continue
        sid = match.group(1)
        seen_b.add(sid)
        doc_b = (
            match.group(2).strip(),
            float(match.group(3)),
            float(match.group(4)),
            float(match.group(5)),
            float(match.group(6)),
            float(match.group(7)),
            float(match.group(8)),
        )
        row = panel_b[sid]
        want_b = (
            row["system"],
            row["val_auroc"]["mean"],
            row["val_auroc"]["std"],
            row["test_auroc"]["mean"],
            row["test_auroc"]["std"],
            row["test_tpr_at_1pct_fpr"]["mean"],
            row["test_tpr_at_1pct_fpr"]["std"],
        )
        if doc_b != want_b:
            failures.append(f"{sid} Panel B Markdown {doc_b} != JSON {want_b}")

    if seen_a != set(panel_a):
        failures.append(f"Markdown Panel A ids {sorted(seen_a)} != {list(panel_a)}")
    if seen_b != {"S5", "S6"}:
        failures.append(f"Markdown Panel B ids {sorted(seen_b)} != ['S5', 'S6']")

    for value in (
        "0.9785",
        "0.9761",
        "0.6837",
        "0.9768",
        "0.9707",
        "0.0061",
        "0.0007",
        "0.1152",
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

    print("PASS: Panel A matches paper-v1 JSON")
    print("PASS: Panel B five-seed S5/S6 matches the detailed source")
    print("PASS: seed-0 reproduces the frozen S5 report at the selected C")
    print("PASS: Panel C F1 fusion/canonical is complete")
    print("PASS: no PENDING cells remain; Markdown tables match JSON")
    return 0


if __name__ == "__main__":
    sys.exit(main())
