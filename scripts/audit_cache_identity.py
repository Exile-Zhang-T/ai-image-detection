"""Audit declared cache identity sidecars without importing the model pipeline."""

import argparse
import json
from pathlib import Path
import re


IDENTITY = ("dataset_id", "dataset_revision", "shard", "source_row_id", "condition")
SEMANTICS = ("parent_image_id", "raw_sha256", "source", "label", "split", "seed", "fold")


def _text(value):
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def _revision(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", value) is not None


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _schema_issues(manifest, name):
    """Validate declared metadata before using any field as a join key."""
    errors = []

    def require(condition, field):
        if not condition:
            errors.append({"code": "schema", "detail": f"{name}: invalid or missing {field}"})

    if not isinstance(manifest, dict):
        require(False, "object")
        return errors
    require(type(manifest.get("schema_version")) is int and manifest["schema_version"] == 1, "schema_version")
    for field in ("cache_id", "feature_key", "model_id", "preprocessing_id", "protocol_id"):
        require(_text(manifest.get(field)), field)
    require(_digest(manifest.get("cache_sha256")), "cache_sha256")
    require(_revision(manifest.get("model_revision")), "model_revision")
    rows = manifest.get("rows")
    require(isinstance(rows, list) and bool(rows), "rows (nonempty list)")
    count = manifest.get("feature_rows")
    require(type(count) is int and count > 0 and isinstance(rows, list) and count == len(rows), "feature_rows")
    if not isinstance(rows, list):
        return errors
    for index, row in enumerate(rows):
        prefix = f"rows[{index}]"
        if not isinstance(row, dict):
            require(False, prefix + " object")
            continue
        for field in ("dataset_id", "shard", "source_row_id", "condition", "source", "fold"):
            require(_text(row.get(field)), prefix + "." + field)
        require(_revision(row.get("dataset_revision")), prefix + ".dataset_revision")
        require(_digest(row.get("raw_sha256")), prefix + ".raw_sha256")
        parent = row.get("parent_image_id")
        require(isinstance(parent, str) and parent.startswith("sha256:") and _digest(parent[7:]), prefix + ".parent_image_id")
        require(type(row.get("label")) is int and row["label"] in (0, 1), prefix + ".label")
        require(isinstance(row.get("split"), str) and row["split"] in ("train", "validation", "calibration", "test"), prefix + ".split")
        require(type(row.get("seed")) is int and row["seed"] >= 0, prefix + ".seed")
        require(type(row.get("feature_row_index")) is int and row["feature_row_index"] == index, prefix + ".feature_row_index")
    if not errors:
        require(len({row["seed"] for row in rows}) == 1, "one seed per sidecar")
        require(len({row["fold"] for row in rows}) == 1, "one fold per sidecar")
    return errors


def audit(left, right):
    """Reject ambiguous joins; never trim, reorder, or assert feature-byte validity."""
    issues = _schema_issues(left, "left") + _schema_issues(right, "right")
    if not issues:
        if left["protocol_id"] != right["protocol_id"]:
            issues.append({"code": "protocol", "detail": "sidecars declare different protocols"})
        keys = []
        for name, manifest in (("left", left), ("right", right)):
            ordered = [tuple(row[field] for field in IDENTITY) for row in manifest["rows"]]
            keys.append(ordered)
            if len(set(ordered)) != len(ordered):
                issues.append({"code": "duplicate_identity", "detail": f"{name}: repeated input/condition identity"})
            parents = {}
            parent_metadata = {}
            for row in manifest["rows"]:
                group = (row["parent_image_id"], row["seed"], row["fold"])
                previous = parents.setdefault(group, row["split"])
                if previous != row["split"]:
                    issues.append({"code": "parent_split", "detail": f"{name}: same-parent variants span partitions within one seed/fold"})
                    break
                metadata = (row["label"], row["source"])
                if parent_metadata.setdefault(group, metadata) != metadata:
                    issues.append({"code": "parent_metadata", "detail": f"{name}: same-parent variants disagree on label/source"})
                    break
        if set(keys[0]) != set(keys[1]):
            issues.append({"code": "identity_set", "detail": "source identity sets differ; missing, extra, or substituted rows; truncation is prohibited"})
        elif keys[0] != keys[1]:
            issues.append({"code": "row_order", "detail": "same identities occur in different feature-row order; an explicit reviewed reindex is required"})
        elif not any(issue["code"] == "duplicate_identity" for issue in issues):
            for index, (a, b) in enumerate(zip(left["rows"], right["rows"])):
                mismatches = [field for field in SEMANTICS if a[field] != b[field]]
                if mismatches:
                    issues.append({"code": "row_metadata", "detail": f"row {index}: fields differ: {', '.join(mismatches)}"})
    return {
        "status": "REJECTED" if issues else "SIDECARS_ALIGNED",
        "scope": "declared_metadata_only",
        "feature_bytes_verified": False,
        "rows": len(left["rows"]) if not issues else None,
        "issues": issues,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    args = parser.parse_args()
    try:
        left = json.loads(args.left.read_text(encoding="utf-8"))
        right = json.loads(args.right.read_text(encoding="utf-8"))
        report = audit(left, right)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        report = {
            "status": "REJECTED", "scope": "declared_metadata_only",
            "feature_bytes_verified": False, "rows": None,
            "issues": [{"code": "input", "detail": str(error)}],
        }
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "SIDECARS_ALIGNED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
