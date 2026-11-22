# Dataset Artifact Contract

This document defines the initial artifact produced by the simulation and dataset-generation pipeline.

## Directory layout

```text
dataset_name_v0_id/
    dataset.npz
    rollouts.json
    dataset_card.json
```

## `dataset.npz`

The archive contains flat, timestep-aligned arrays. Every array has the same first dimension, except for arrays explicitly documented as per-rollout or per-entity data.

Required metadata arrays:

```text
rollout_id
timestep
```

Data fields are stored as flat named arrays, for example:

```text
x
y
yaw
v
accel
steering
ground_truth_pitch
delta_v
delta_yaw
```

Nested objects and object-dtype arrays should be avoided. Semantic grouping is defined in `dataset_card.json`, not by nesting arrays inside the archive.

## `rollouts.json`

This file maps each rollout to stable metadata and its canonical dataset pool.

Example:

```json
{
  "123": {
    "vehicle_id": 4,
    "vehicle_dist_id": 1,
    "terrain_id": 7,
    "terrain_dist_id": 2,
    "pool": "train_pool"
  }
}
```

Rollout metadata may also include the timestep size and rollout length.

Pool assignment is made at rollout or grouped-configuration level. Timesteps from one rollout must not be assigned to different canonical pools.

## `dataset_card.json`

The dataset card records provenance, schema, and generation/splitting information. It should include:

- dataset name, version, and schema version
- creation timestamp
- simulator/backend name and version
- generation seed
- timestep size and rollout length
- feature names, units, and descriptions
- target definitions
- vehicle and terrain definitions/parameters
- counts of entities, rollouts, and timesteps
- generation and preprocessing configuration
- source repository commit when available

The schema declares semantic categories while the arrays remain flat:

```json
{
  "schema": {
    "state": ["x", "y", "yaw", "v"],
    "action": ["accel", "steering"],
    "observation": [],
    "privileged_info": ["ground_truth_pitch"],
    "target": ["delta_v", "delta_yaw"],
    "metadata": ["rollout_id", "timestep"]
  }
}
```

`state` contains the model state, `action` contains controls, `observation` contains deployable/unprivileged inputs, `privileged_info` contains simulator-only teacher inputs, and `target` contains supervised prediction targets.

## Canonical pools and experiment subsets

The dataset artifact defines stable canonical pools such as:

```text
train_pool
val_pool
test_pool
```

The integrated training repository may select subsets of these pools for a particular experiment. Experiment-specific labels such as `seen_vehicle`, `seen_terrain`, and `seen_combo` are derived relative to that experiment's selected training set; they are not permanent dataset properties.

## Compatibility expectations

The artifact is intended to be converted by a dataset adapter into the integrated repository's structured model batch:

```python
{
    "state": ...,
    "traj": ...,
    "actions": ...,
    "observation": ...,
    "privileged_info": ...,
}
```

The flat archive is therefore the storage format, while the structured dictionary is the model-facing format. Large future map/image modalities may use separate files or chunked storage, but their logical category must still be declared in the dataset card.
