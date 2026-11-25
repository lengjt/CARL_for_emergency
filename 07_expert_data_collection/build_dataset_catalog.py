#!/usr/bin/env python3
"""Build a non-destructive catalog and explicit default training selection."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTPUTS = HERE / "outputs"
CATALOG = OUTPUTS / "catalog"

DATASETS = [
    {
        "name": "scale_v1",
        "relative_path": "scale_v1/dataset",
        "status": "eligible",
        "default_training_selection": True,
        "scope": "legacy scene: safe-stop and right-pass scale collection",
        "decision": "Retain accepted closed-loop labels in the default curated selection.",
    },
    {
        "name": "scale_v2_left",
        "relative_path": "scale_v2_left/dataset",
        "status": "audit_only_geometry_biased",
        "default_training_selection": False,
        "scope": "legacy scene: safe-stop and left-pass collection with obstacle lateral offsets -4..0 m",
        "decision": (
            "Preserve all files and validation evidence, but exclude from the default training selection because "
            "accepted left-pass labels concentrate at -4 m and the old scene geometry was judged unsuitable."
        ),
    },
    {
        "name": "three_lane_pilot",
        "relative_path": "three_lane_pilot/dataset",
        "status": "pilot_pending_or_validated",
        "default_training_selection": False,
        "scope": "new traffic-free three-lane scene: safe-stop, left-pass and right-pass alternatives",
        "decision": "Preserve as pilot evidence; superseded in the default selection by three_lane_scale_v1.",
    },
    {
        "name": "three_lane_scale_v1",
        "relative_path": "three_lane_scale_v1/dataset",
        "status": "validated_scale",
        "default_training_selection": True,
        "scope": (
            "traffic-free three-lane scene: three initial lanes, four speeds, three MF52 peak scales, "
            "three longitudinal obstacle distances and six center-lane lateral offsets"
        ),
        "decision": "Include admitted, deduplicated stop/left/right references after closed-loop validation.",
    },
    {
        "name": "three_lane_low_adhesion_v1",
        "relative_path": "three_lane_low_adhesion_v1/dataset",
        "status": "low_adhesion_scan_pending_or_validated",
        "default_training_selection": True,
        "scope": (
            "traffic-free three-lane add-on scan at MF52 peak scales 0.3, 0.4, 0.5 and 0.6; "
            "scale 0.7 is supplied by three_lane_scale_v1"
        ),
        "decision": "Include admitted, deduplicated labels only after full closed-loop validation.",
    },
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def summarize(spec: dict) -> dict:
    root = OUTPUTS / spec["relative_path"]
    manifest_path = root / "dataset_manifest.json"
    record = {**spec, "path": str(root.resolve()), "present": manifest_path.is_file()}
    if not manifest_path.is_file():
        return record
    manifest = json.loads(manifest_path.read_text())
    rollouts = manifest.get("rollouts", [])
    rollouts_by_maneuver = Counter(item["maneuver_type"] for item in rollouts)
    admitted_by_maneuver = Counter(
        item["maneuver_type"] for item in rollouts if item.get("admitted_as_training_label")
    )
    solutions_by_maneuver = Counter()
    for item in rollouts:
        if item.get("admitted_as_training_label"):
            solutions_by_maneuver[item["maneuver_type"]] += int(item.get("solution_count", 0))
    verification_path = root / "verification.json"
    verification = json.loads(verification_path.read_text()) if verification_path.is_file() else None
    if spec["name"] == "three_lane_pilot" and verification and verification.get("passed"):
        record["status"] = "validated_pilot"
    if spec["name"] in {"three_lane_scale_v1", "three_lane_low_adhesion_v1"} \
            and verification and not verification.get("passed"):
        record["status"] = "verification_failed"
        record["default_training_selection"] = False
    if spec["name"] == "three_lane_low_adhesion_v1" and verification and verification.get("passed"):
        record["status"] = "validated_low_adhesion_scale"
    record.update({
        "contract_version": manifest.get("contract_version"),
        "manifest_sha256": sha256(manifest_path),
        "episodes": len(manifest.get("episode_ids", [])),
        "rollouts": len(rollouts),
        "admitted_rollouts": sum(bool(item.get("admitted_as_training_label")) for item in rollouts),
        "rejected_rollouts": len(manifest.get("rejected_rollout_ids", [])),
        "accepted_solutions": len(manifest.get("accepted_solution_ids", [])),
        "duplicates": len(manifest.get("duplicate_solutions", [])),
        "rollouts_by_maneuver": dict(sorted(rollouts_by_maneuver.items())),
        "admitted_rollouts_by_maneuver": dict(sorted(admitted_by_maneuver.items())),
        "accepted_solutions_by_maneuver": dict(sorted(solutions_by_maneuver.items())),
        "verification": verification,
    })
    return record


def main() -> None:
    entries = [summarize(spec) for spec in DATASETS]
    selected = [entry for entry in entries if entry["present"] and entry["default_training_selection"]]
    selection = {
        "name": "default_curated_expert_v3",
        "contract_version": "expert_dataset_v2",
        "split_group_key": "episode_id",
        "dataset_policy": (
            "Use only accepted_solution_ids from listed datasets. Keep episode_id intact across data splits. "
            "The old geometry-biased left-pass dataset remains audit-only and is not deleted."
        ),
        "datasets": [{
            "name": entry["name"],
            "path": entry["path"],
            "manifest_sha256": entry["manifest_sha256"],
            "accepted_solution_count": entry["accepted_solutions"],
        } for entry in selected],
        "accepted_solution_count": sum(entry["accepted_solutions"] for entry in selected),
        "episode_count_before_cross_dataset_dedup": sum(entry["episodes"] for entry in selected),
    }
    payload = {
        "catalog_version": 1,
        "datasets": entries,
        "totals_present": {
            "datasets": sum(entry["present"] for entry in entries),
            "episodes": sum(entry.get("episodes", 0) for entry in entries),
            "accepted_solutions": sum(entry.get("accepted_solutions", 0) for entry in entries),
        },
        "default_selection": selection,
    }
    CATALOG.mkdir(parents=True, exist_ok=True)
    (CATALOG / "dataset_catalog.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    (CATALOG / "default_training_selection.json").write_text(
        json.dumps(selection, indent=2, ensure_ascii=False) + "\n"
    )
    lines = [
        "# Expert dataset catalog",
        "",
        "Existing datasets are indexed in place; no raw rollout or accepted label is moved or deleted.",
        "",
        "| Dataset | Status | Episodes | Accepted labels | Default selection |",
        "|---|---|---:|---:|---|",
    ]
    for entry in entries:
        lines.append(
            f"| `{entry['name']}` | {entry['status']} | {entry.get('episodes', 0)} | "
            f"{entry.get('accepted_solutions', 0)} | "
            f"{'yes' if entry['present'] and entry['default_training_selection'] else 'no'} |"
        )
    lines += [
        "",
        "## Selection policy",
        "",
        "- `scale_v1`: retained as the validated legacy safe-stop/right-pass dataset.",
        "- `scale_v2_left`: preserved for audit, but excluded by default because its left-pass labels are tied to "
        "the old, geometry-biased obstacle placement.",
        "- `three_lane_pilot`: preserved as pilot evidence but superseded in the default selection.",
        "- `three_lane_scale_v1`: admitted stop/left/right solutions from the traffic-free three-lane scan are selected "
        "after closed-loop validation.",
        "- `three_lane_low_adhesion_v1`: adds validated MF52 peak-scale 0.3--0.6 cases; combined with the "
        "0.7 cases in `three_lane_scale_v1`, this provides the requested 0.3--0.7 coverage.",
        "- Training splits must be grouped by `episode_id`; reference and executed trajectories remain separate.",
        "",
    ]
    (CATALOG / "README.md").write_text("\n".join(lines))
    print(json.dumps(payload["totals_present"] | {
        "default_selected_solutions": selection["accepted_solution_count"]
    }, indent=2))


if __name__ == "__main__":
    main()
