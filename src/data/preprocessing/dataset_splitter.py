import json
import logging
import random
from pathlib import Path


logging.basicConfig(level=logging.INFO, format="%(message)s")


class DatasetSplitter:
    """Assign canonical train, validation, and test pools to rollouts."""

    def __init__(self, config: dict):
        self.config = config
        self.fractions = config["holdout_fractions"]
        self.dataset_dir = Path(config["dataset_dir"])
        self.rng = random.Random(config["seed"])

    def _load_rollouts(self):
        with (self.dataset_dir / "rollouts.json").open() as file:
            return json.load(file)

    def _group_ids(self, rollouts):
        return [int(rollout_id) for rollout_id in rollouts]

    def _holdout(self, ids, fraction, name):
        count = int(len(ids) * fraction)
        if fraction > 0 and count == 0:
            logging.warning(
                "Requested a %.1f%% holdout for %s, but there are too few "
                "items to hold any out.",
                fraction * 100,
                name,
            )
        selected = self.rng.sample(ids, count) if count else []
        return set(selected)

    def run(self):
        rollouts = self._load_rollouts()
        ids = self._group_ids(rollouts)

        held_vehicle_dists = self._holdout(
            sorted({rollouts[str(i)]["vehicle_dist_id"] for i in ids}),
            self.fractions.get("vehicle_dists", 0.0),
            "vehicle distributions",
        )
        held_terrain_dists = self._holdout(
            sorted({rollouts[str(i)]["terrain_dist_id"] for i in ids}),
            self.fractions.get("terrain_dists", self.fractions.get("world_dists", 0.0)),
            "terrain distributions",
        )
        held_vehicles = self._holdout(
            sorted({rollouts[str(i)]["vehicle_id"] for i in ids}),
            self.fractions.get("in_dist_vehicles", 0.0),
            "vehicles",
        )
        held_terrains = self._holdout(
            sorted({rollouts[str(i)]["terrain_id"] for i in ids}),
            self.fractions.get("in_dist_terrains", self.fractions.get("in_dist_worlds", 0.0)),
            "terrains",
        )

        eligible = [
            i for i in ids
            if rollouts[str(i)]["vehicle_dist_id"] not in held_vehicle_dists
            and rollouts[str(i)]["terrain_dist_id"] not in held_terrain_dists
            and rollouts[str(i)]["vehicle_id"] not in held_vehicles
            and rollouts[str(i)]["terrain_id"] not in held_terrains
        ]

        combinations = sorted({
            (rollouts[str(i)]["vehicle_id"], rollouts[str(i)]["terrain_id"])
            for i in eligible
        })
        held_combinations = set(self._holdout(
            list(range(len(combinations))),
            self.fractions.get("in_domain_vt_combos", self.fractions.get("in_domain_vw_combos", 0.0)),
            "vehicle-terrain combinations",
        ))
        held_combinations = {combinations[i] for i in held_combinations}
        eligible = [
            i for i in eligible
            if (rollouts[str(i)]["vehicle_id"], rollouts[str(i)]["terrain_id"])
            not in held_combinations
        ]

        self.rng.shuffle(eligible)
        val_count = int(len(eligible) * self.fractions.get("in_domain_rollouts_val", 0.0))
        test_count = int(len(eligible) * self.fractions.get("in_domain_rollouts_test", 0.0))
        val_ids = set(eligible[:val_count])
        test_ids = set(eligible[val_count:val_count + test_count])

        for rollout_id in ids:
            if rollout_id in val_ids:
                pool = "val_pool"
            elif rollout_id in test_ids:
                pool = "test_pool"
            elif rollout_id in eligible:
                pool = "train_pool"
            else:
                pool = "test_pool"
            rollouts[str(rollout_id)]["pool"] = pool

        with (self.dataset_dir / "rollouts.json").open("w") as file:
            json.dump(rollouts, file, indent=4)

        card_path = self.dataset_dir / "dataset_card.json"
        with card_path.open() as file:
            card = json.load(file)
        card["splits"] = {
            "seed": self.config["seed"],
            "holdout_fractions": self.fractions,
            "train_rollouts": sum(r["pool"] == "train_pool" for r in rollouts.values()),
            "val_rollouts": sum(r["pool"] == "val_pool" for r in rollouts.values()),
            "test_rollouts": sum(r["pool"] == "test_pool" for r in rollouts.values()),
        }
        with card_path.open("w") as file:
            json.dump(card, file, indent=4)
