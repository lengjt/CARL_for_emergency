"""Generate and verify Stage 11 spin-out filter report, physical-group split, and closed-loop cohort."""
from __future__ import annotations

import json
import sys
from pathlib import Path

STAGE_ROOT = Path(__file__).resolve().parents[1]
if str(STAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(STAGE_ROOT))

from dyn_sft.data import (  # noqa: E402
    audit_and_filter_spinout_slices,
    build_validation_cohort_manifest,
    create_physical_group_split,
    load_accepted_records,
    validate_physical_group_split,
)
from flow_sft.index import build_episode_catalog  # noqa: E402


def main() -> None:
    records = load_accepted_records()
    catalog = build_episode_catalog()

    excluded_ids, filter_report = audit_and_filter_spinout_slices(records)
    manifests_dir = STAGE_ROOT / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    (manifests_dir / "spinout_filter_report.json").write_text(
        json.dumps(filter_report, indent=2, sort_keys=True) + "\n"
    )

    split = create_physical_group_split(records, seed=3402, episode_catalog=catalog)
    leakage = validate_physical_group_split(records, split, episode_catalog=catalog)
    assert leakage["physical_group_cross_adhesion_overlap"] == 0
    (manifests_dir / "group_split_seed3402.json").write_text(
        json.dumps(split, indent=2, sort_keys=True) + "\n"
    )

    cohort = build_validation_cohort_manifest(
        records, split, cases_dir=STAGE_ROOT / "config" / "cases", seed=3402
    )
    (STAGE_ROOT / "config").mkdir(parents=True, exist_ok=True)
    (STAGE_ROOT / "config" / "cohort_manifest.json").write_text(
        json.dumps(cohort, indent=2, sort_keys=True) + "\n"
    )

    print("Spinout filter summary:", {
        k: filter_report[k]
        for k in ("flagged_spinout_rollout_count", "excluded_training_sample_count", "retained_sample_count")
    })
    print("Group split counts:", json.dumps(split["counts"], indent=2))
    print("Validation cohort cases:")
    for c in cohort["cases"]:
        m = c["metadata"]
        print(
            f"  {c['case_id']}: lane={m['initial_lane']}, v={m['initial_speed_mps']}, "
            f"scale={m['peak_scale']}, obs={m['obstacle_position']}, "
            f"expert={c['admitted_expert_maneuvers']}, seeds={c['seeds']}"
        )


if __name__ == "__main__":
    main()
