"""Select three deterministic validation episodes with differing speed/lane/peak scale."""
import json
from pathlib import Path

import yaml

from flow_sft.bootstrap import PACKAGE_ROOT
from flow_sft.index import build_episode_catalog
from flow_sft.split import load_split


def main():
    catalog = build_episode_catalog()
    split = load_split(PACKAGE_ROOT / "manifests/split_seed3402.json")
    output = PACKAGE_ROOT / "runs/representative_configs"
    output.mkdir(parents=True, exist_ok=True)
    cases = []
    for lane, scale, speed in [("center", 0.3, 8.0), ("left", 0.7, 15.0), ("right", 1.0, 10.0)]:
        matches = [key for key in split["episodes"]["validation"] if catalog[key]["initial_lane"] == lane
                   and catalog[key]["peak_scale"] == scale and catalog[key]["initial_speed_mps"] == speed]
        if not matches:
            raise RuntimeError(f"No validation episode for {lane}/{scale}/{speed}")
        episode_id = sorted(matches)[0]
        episode = json.loads(Path(catalog[episode_id]["episode_path"]).read_text())
        source = Path(episode["scene_variant"]["scenario_config_path"])
        config = yaml.safe_load(source.read_text())
        config["ego_override"]["speed_mps"] = speed
        path = output / f"{episode_id}.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        cases.append({"episode_id": episode_id, "split": "validation", "lane": lane,
                      "peak_scale": scale, "speed_mps": speed, "config": str(path)})
    (output / "selection.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(json.dumps(cases, indent=2))


if __name__ == "__main__":
    main()
