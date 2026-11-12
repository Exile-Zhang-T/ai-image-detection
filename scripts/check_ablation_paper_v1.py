"""Audit the paper-v1 ablation table against its sources.

Checks:
1. `results/ablation_paper_v1.json` has the six expected rows.
2. The GenImage means/stds match the tables in `docs/results-2026-10-18.md`.
3. The Markdown table in `docs/ablation-paper-v1.md` matches the JSON.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "results" / "ablation_paper_v1.json"
DOC_PATH = ROOT / "docs" / "ablation-paper-v1.md"
SOURCE_PATH = ROOT / "docs" / "results-2026-10-18.md"

PAIR = re.compile(r"([0-9.]+)\s*\+-\s*([0-9.]+)")
PAPER_ROW = re.compile(
    r"^\|\s*(S[0-7])\s*\|\s*([^|]+?)\s*\|\s*([0-9.]+)\s*±\s*([0-9.]+)\s*\|"
    r"\s*([0-9.]+)\s*±\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*±\s*([0-9.]+)\s*\|"
)


def section(text: str, start: str, end: str) -> list[str]:
    lines = text.splitlines()
    out: list[str] = []
    active = False
    for line in lines:
        if line.startswith(start):
            active = True
        elif active and line.startswith(end):
            break
        if active:
            out.append(line)
    return out


def parse_source() -> dict[str, dict[str, tuple[float, float]]]:
    text = SOURCE_PATH.read_text(encoding="utf-8")
    sec4 = section(text, "## 4.", "## 5.")
    sec12 = section(text, "## 12.", "## 13.")
    wanted = {
        "S0": ("| CLIP global (ViT-B/32) |", sec12),
        "S1": ("| DINOv2-small CLS |", sec12),
        "S2": ("| DINOv2-small patch std |", sec12),
        "S3": ("| DINOv2-small patch mean |", sec12),
        "S4": ("| concatenation |", sec12),
        "S7": ("| spectral |", sec4),
    }
    out: dict[str, dict[str, tuple[float, float]]] = {}
    for sid, (prefix, lines) in wanted.items():
        matches = [line for line in lines if line.startswith(prefix)]
        if len(matches) != 1:
            raise ValueError(f"{sid}: expected one source row for {prefix!r}, got {len(matches)}")
        pairs = PAIR.findall(matches[0])
        if len(pairs) != 3:
            raise ValueError(f"{sid}: expected three mean/std pairs, got {pairs}")
        out[sid] = {
            "seen": (float(pairs[0][0]), float(pairs[0][1])),
            "adm": (float(pairs[1][0]), float(pairs[1][1])),
            "glide": (float(pairs[2][0]), float(pairs[2][1])),
        }
    return out


def main() -> int:
    payload = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    rows = {row["id"]: row for row in payload["rows"]}
    expected_ids = ["S0", "S1", "S2", "S3", "S4", "S7"]
    if list(rows) != expected_ids:
        print(f"FAIL: row ids are {list(rows)}, expected {expected_ids}")
        return 1

    source = parse_source()
    failures: list[str] = []
    for sid in expected_ids:
        for metric in ("seen", "adm", "glide"):
            got = (rows[sid][metric]["mean"], rows[sid][metric]["std"])
            want = source[sid][metric]
            if got != want:
                failures.append(f"{sid}.{metric}: JSON {got} != source {want}")

    paper = DOC_PATH.read_text(encoding="utf-8")
    seen_in_doc: set[str] = set()
    for line in paper.splitlines():
        match = PAPER_ROW.match(line)
        if not match:
            continue
        sid = match.group(1)
        seen_in_doc.add(sid)
        got = (
            float(match.group(3)),
            float(match.group(4)),
            float(match.group(5)),
            float(match.group(6)),
            float(match.group(7)),
            float(match.group(8)),
        )
        want = (
            rows[sid]["seen"]["mean"],
            rows[sid]["seen"]["std"],
            rows[sid]["adm"]["mean"],
            rows[sid]["adm"]["std"],
            rows[sid]["glide"]["mean"],
            rows[sid]["glide"]["std"],
        )
        if got != want:
            failures.append(f"{sid} markdown {got} != JSON {want}")

    if seen_in_doc != set(expected_ids):
        failures.append(f"markdown rows {sorted(seen_in_doc)} != {expected_ids}")

    if failures:
        print("FAIL")
        for failure in failures:
            print(" -", failure)
        return 1

    print("PASS: 6 rows match source document and Markdown table")
    return 0


if __name__ == "__main__":
    sys.exit(main())
