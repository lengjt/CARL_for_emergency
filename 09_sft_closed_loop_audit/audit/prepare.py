"""Freeze validation-only case/seed selection before observing new rollout outcomes."""
import json
from pathlib import Path
import yaml

from . import ROOT, HERE
from flow_sft.index import build_episode_catalog, validate_frozen_selection, sha256

CASES = [
    ("episode_85f507165a310ad0", "Existing center/8/0.3 failure; strict scale pairing with case 3", True),
    ("episode_2551ea6acf3e1004", "Existing left/15/0.7 stopping comparison", True),
    ("episode_0f681a593a62e883", "Existing right/10/1.0 passing comparison; scale pair with case 4", True),
    ("episode_342e2dcdd7086960", "Same center/8/60m geometry as case 0 at scale 0.5", False),
    ("episode_966f37923b70a3cc", "Same right/10/60m geometry as case 2 at scale 0.4", False),
    ("episode_f941b23688663894", "Left/8/40m at scale 0.3; strict pair with case 6", False),
    ("episode_5d4943ae7d10d61e", "Left/8/40m at scale 0.4; strict pair with case 5", False),
    ("episode_e1681b076a729d50", "Right/15/50m at scale 0.3, high-speed low-scale challenge; pair with case 8", True),
    ("episode_7e6246710f8d757c", "Right/15/50m at scale 0.4; strict pair with case 7", False),
    ("episode_02a54b3939e0cab0", "Center/15/40m at scale 0.6, short-obstacle-distance coverage", False),
    ("episode_b86bc0413cbed744", "Center/12.5/50m, lateral obstacle offset +0.5m at scale 0.6", False),
    ("episode_0ec07fd9dc4fc2e7", "Center/15/60m at scale 0.85, conventional-scale coverage", False),
]


def main():
    validation = validate_frozen_selection()
    catalog = build_episode_catalog()
    split_path = ROOT / "08_flow_planner_sft/manifests/split_seed3402.json"
    split = json.loads(split_path.read_text())
    manifests = {name: json.loads((Path(data["path"]) / "dataset_manifest.json").read_text())
                 for name, data in validation["datasets"].items()}
    cases = []
    for index, (episode_id, reason, diagnostic) in enumerate(CASES):
        assert episode_id in split["episodes"]["validation"]
        metadata = catalog[episode_id]
        episode = json.loads(Path(metadata["episode_path"]).read_text())
        source = Path(episode["scene_variant"]["scenario_config_path"])
        config = yaml.safe_load(source.read_text())
        config["ego_override"]["speed_mps"] = metadata["initial_speed_mps"]
        config["project"]["results_dir"] = str(HERE / "runs/UNUSED")
        path = HERE / "config/cases" / f"case_{index:02d}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        rollouts = [r for r in manifests[metadata["dataset"]]["rollouts"] if r["episode_id"] == episode_id]
        accepted_ids = set(manifests[metadata["dataset"]]["accepted_solution_ids"])
        expert = [{"rollout_id": r["rollout_id"], "maneuver": r["maneuver_type"],
                   "admitted": r["admitted_as_training_label"],
                   "accepted_solutions": len(set(r["solution_ids"]) & accepted_ids),
                   "raw_run_directory": r["raw_run_directory"], "old_metrics": r["closed_loop_metrics"]}
                  for r in rollouts]
        cases.append({"case_id": f"case_{index:02d}", "episode_id": episode_id, "reason": reason,
                      "diagnostic_extra_seeds": diagnostic, "seeds": [0, 1, 2] if diagnostic else [0],
                      "config": str(path.relative_to(ROOT)), "config_sha256": sha256(path),
                      "episode_path": metadata["episode_path"], "metadata": metadata, "expert_rollouts": expert,
                      "expert_qualified_solution_exists": any(r["accepted_solutions"] for r in expert)})
    result = {"selection_basis": "Predeclared metadata and existing three cases; no new model outcomes used",
              "split_sha256": sha256(split_path), "protocol_sha256": sha256(HERE / "config/protocol.json"),
              "planned_model_rollouts": sum(2 * len(c["seeds"]) for c in cases), "cases": cases,
              "checkpoints": {"official": {"path": "01_flow_planner/checkpoints/model.pth",
                  "sha256": sha256(ROOT / "01_flow_planner/checkpoints/model.pth")},
                  "sft_nodyn": {"path": "08_flow_planner_sft/runs/sft_nodyn_v1/checkpoints/ema.pth",
                  "sha256": sha256(ROOT / "08_flow_planner_sft/runs/sft_nodyn_v1/checkpoints/ema.pth")}}}
    (HERE / "config/case_manifest.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"cases": len(cases), "model_rollouts": result["planned_model_rollouts"]}))


if __name__ == "__main__":
    main()
