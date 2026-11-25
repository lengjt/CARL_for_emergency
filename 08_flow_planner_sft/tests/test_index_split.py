from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from flow_sft.index import build_episode_catalog, build_index, validate_frozen_selection
from flow_sft.split import create_grouped_split, validate_no_leakage


def test_frozen_hashes_and_accepted_only():
    validation = validate_frozen_selection()
    assert validation["passed"]
    records = build_index()
    assert len(records) == 16247
    assert len({record.solution_id for record in records}) == 16247
    by_dataset = Counter(record.dataset for record in records)
    assert by_dataset == {
        "scale_v1": 1905,
        "three_lane_scale_v1": 6722,
        "three_lane_low_adhesion_v1": 7620,
    }
    manifests = {
        name: json.loads((Path(details["path"]) / "dataset_manifest.json").read_text())
        for name, details in validation["datasets"].items()
    }
    for record in records:
        assert record.solution_id in set(manifests[record.dataset]["accepted_solution_ids"])
        assert record.solution_id not in set(manifests[record.dataset]["excluded_solution_ids"])


def test_grouped_split_is_deterministic_and_leak_free():
    records = build_index()
    catalog = build_episode_catalog()
    first = create_grouped_split(records, 3402, catalog)
    second = create_grouped_split(records, 3402, catalog)
    assert first == second
    assert sum(item["episodes"] for item in first["counts"].values()) == 528
    assert [first["counts"][name]["episodes"] for name in ("train", "validation", "test")] == [370, 79, 79]
    assert validate_no_leakage(records, first)["planning_sample_overlap"] == 0
