"""Plot vehicle trajectories replayed over a sampled simulation world."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

from sim.backend_dynamics.kbm import KBM
from sim.simulator.simulator import Simulator
from sim.terrain.world import ParameterizedSineWorld
from sim.vehicles.vehicle import KBMVehicle


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Dataset artifact containing dataset.npz and dataset_card.json.",
    )
    parser.add_argument(
        "--world-id",
        type=int,
        default=0,
        help="World identifier to visualize.",
    )
    parser.add_argument(
        "--rollout-id",
        type=int,
        help="Rollout whose recorded actions should be replayed.",
    )
    parser.add_argument(
        "--vehicle-dist-id",
        type=int,
        default=0,
        help="Vehicle distribution whose configured bounds define the corners.",
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        default=250,
        help="Number of height-map samples along each spatial axis.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output image path. Defaults to visualizations/world_<id>_trajectories.png.",
    )
    return parser.parse_args()


def _load_artifact(dataset_dir):
    """Load the arrays and metadata needed for one world replay."""
    with np.load(dataset_dir / "dataset.npz") as archive:
        data = {
            key: np.asarray(archive[key])
            for key in ("rollout_id", "timestep", "accel", "steering")
        }

    with (dataset_dir / "rollouts.json").open() as file:
        rollouts = json.load(file)
    with (dataset_dir / "dataset_card.json").open() as file:
        dataset_card = json.load(file)

    return data, rollouts, dataset_card


def _select_rollout(rollouts, world_id, rollout_id):
    """Select a rollout whose recorded actions belong to the requested world."""
    if rollout_id is not None:
        metadata = rollouts.get(str(rollout_id))
        if metadata is None:
            raise ValueError(f"Rollout {rollout_id} does not exist in rollouts.json")
        if metadata["terrain_id"] != world_id:
            raise ValueError(
                f"Rollout {rollout_id} belongs to world {metadata['terrain_id']}, "
                f"not requested world {world_id}"
            )
        return rollout_id

    matching_rollouts = sorted(
        int(current_rollout_id)
        for current_rollout_id, metadata in rollouts.items()
        if metadata["terrain_id"] == world_id
    )
    if not matching_rollouts:
        raise ValueError(f"No rollouts found for world {world_id}")
    return matching_rollouts[0]


def _get_world(dataset_card, world_id):
    """Reconstruct a sampled sine world from its exact dataset parameters."""
    worlds = dataset_card["mappings"]["sampled_worlds_exact"]
    try:
        world_parameters = worlds[str(world_id)]
    except KeyError as error:
        raise ValueError(f"World {world_id} is not present in dataset_card.json") from error

    if world_parameters["type"] != "ParameterizedSineWorld":
        raise ValueError(
            "This visualization currently supports only ParameterizedSineWorld"
        )

    return ParameterizedSineWorld(
        amplitude=world_parameters["amplitude"],
        freq_x=world_parameters["freq_x"],
        freq_y=world_parameters["freq_y"],
    ), world_parameters


def _get_vehicle_corners(dataset_card, vehicle_dist_id):
    """Build minimum and maximum synthetic vehicles from configured bounds."""
    distributions = dataset_card["mappings"]["vehicle_distributions"]
    try:
        vehicle_parameters = distributions[str(vehicle_dist_id)]
    except KeyError as error:
        raise ValueError(
            f"Vehicle distribution {vehicle_dist_id} is not present in dataset_card.json"
        ) from error

    wheelbase_min, wheelbase_max = vehicle_parameters["wheelbase_range"]
    drag_min, drag_max = vehicle_parameters["drag_range"]
    return [
        {
            "name": "minimum corner",
            "vehicle": KBMVehicle(wheelbase=wheelbase_min, drag_coeff=drag_min),
            "cmap": "Blues",
        },
        {
            "name": "maximum corner",
            "vehicle": KBMVehicle(wheelbase=wheelbase_max, drag_coeff=drag_max),
            "cmap": "Reds",
        },
    ]


def _get_actions(data, rollout_id):
    """Return the recorded acceleration and steering sequence for a rollout."""
    mask = data["rollout_id"] == rollout_id
    if not np.any(mask):
        raise ValueError(f"No dataset rows found for rollout {rollout_id}")

    order = np.argsort(data["timestep"][mask])
    return np.column_stack(
        [data["accel"][mask][order], data["steering"][mask][order]]
    )


def _replay_actions(actions, vehicle, world, dt):
    """Replay actions from the simulator's zero initial state."""
    simulator = Simulator(backend=KBM(vehicle=vehicle), world=world, dt=dt)
    states = np.empty((len(actions) + 1, 7), dtype=np.float64)
    states[0] = simulator.reset()
    for index, action in enumerate(actions):
        states[index + 1] = simulator.step(action)
    return states


def _plot_trajectories(
    world,
    profiles,
    trajectories,
    world_parameters,
    output_path,
    grid_size,
):
    """Plot the world height map and speed-colored vehicle trajectories."""
    all_positions = np.concatenate(
        [states[:, :2] for states in trajectories.values()], axis=0
    )
    x_min, y_min = all_positions.min(axis=0)
    x_max, y_max = all_positions.max(axis=0)
    x_padding = max((x_max - x_min) * 0.05, 1.0)
    y_padding = max((y_max - y_min) * 0.05, 1.0)
    x_values = np.linspace(x_min - x_padding, x_max + x_padding, grid_size)
    y_values = np.linspace(y_min - y_padding, y_max + y_padding, grid_size)
    x_grid, y_grid = np.meshgrid(x_values, y_values)
    height_grid = world.get_height(x_grid, y_grid)

    speeds = {
        name: np.abs(states[:, 3]) for name, states in trajectories.items()
    }
    speed_min = min(speed.min() for speed in speeds.values())
    speed_max = max(speed.max() for speed in speeds.values())
    if np.isclose(speed_min, speed_max):
        speed_max = speed_min + 1.0
    speed_norm = Normalize(vmin=speed_min, vmax=speed_max)

    figure, axis = plt.subplots(figsize=(12, 8))
    world_image = axis.pcolormesh(
        x_grid,
        y_grid,
        height_grid,
        cmap="terrain",
        shading="auto",
        alpha=0.8,
    )
    figure.colorbar(world_image, ax=axis, label="World height (m)")

    for name, states in trajectories.items():
        profile = next(profile for profile in profiles if profile["name"] == name)
        positions = states[:, :2]
        segments = np.stack([positions[:-1], positions[1:]], axis=1)
        segment_speeds = (speeds[name][:-1] + speeds[name][1:]) / 2
        trajectory = LineCollection(
            segments,
            cmap=profile["cmap"],
            norm=speed_norm,
            linewidth=2.5,
        )
        trajectory.set_array(segment_speeds)
        axis.add_collection(trajectory)
        figure.colorbar(
            trajectory,
            ax=axis,
            label=f"{name} speed |v| (m/s)",
            fraction=0.046,
            pad=0.04,
        )

        color = plt.get_cmap(profile["cmap"])(0.85)
        axis.scatter(*positions[0], color=color, marker="o", edgecolor="black", zorder=3)
        axis.scatter(*positions[-1], color=color, marker="X", edgecolor="black", zorder=3)

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=plt.get_cmap(profile["cmap"])(0.85),
            linewidth=3,
            label=(
                f"{profile['name']}: "
                f"wheelbase={profile['vehicle'].wheelbase:g}, "
                f"drag={profile['vehicle'].drag_coeff:g}"
            ),
        )
        for profile in profiles
    ]
    axis.legend(handles=legend_handles, loc="upper right")
    axis.set_title(
        "Same SmoothNoise action sequence on two synthetic vehicle corners\n"
        f"World {world_parameters['world_id']}"
    )
    axis.set_xlabel("x (m)")
    axis.set_ylabel("y (m)")
    axis.set_aspect("equal", adjustable="box")
    axis.grid(alpha=0.2)

    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main():
    args = _parse_args()
    dataset_dir = args.dataset_dir.expanduser().resolve()
    data, rollouts, dataset_card = _load_artifact(dataset_dir)
    rollout_id = _select_rollout(rollouts, args.world_id, args.rollout_id)
    world, world_parameters = _get_world(dataset_card, args.world_id)
    world_parameters["world_id"] = args.world_id
    actions = _get_actions(data, rollout_id)
    dt = dataset_card["simulation_params"]["dt_seconds"]
    profiles = _get_vehicle_corners(dataset_card, args.vehicle_dist_id)

    trajectories = {
        profile["name"]: _replay_actions(actions, profile["vehicle"], world, dt)
        for profile in profiles
    }

    output_path = args.output or Path("visualizations") / (
        f"world_{args.world_id}_trajectories.png"
    )
    _plot_trajectories(
        world,
        profiles,
        trajectories,
        world_parameters,
        output_path,
        args.grid_size,
    )
    print(f"World {args.world_id}, rollout {rollout_id}")
    print(f"Saved visualization to {output_path}")


if __name__ == "__main__":
    main()
