"""Pin robots to a chosen terrain type and row (for videos and the row sweep). Curriculum terms must be off."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .curriculums import _terrain_type_index

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def terrain_type_columns(env: ManagerBasedRLEnv, terrain_type: str) -> torch.Tensor:
    """Terrain columns (indices into the terrain grid) holding sub-terrains of ``terrain_type``."""
    names, col_idx = _terrain_type_index(env.scene.terrain)
    if terrain_type not in names:
        raise ValueError(f"unknown terrain type '{terrain_type}'; available: {names}")
    return (col_idx == names.index(terrain_type)).nonzero().flatten()


def pin_terrain(env: ManagerBasedRLEnv, terrain_type: str, row: int, env_ids: torch.Tensor | None = None) -> None:
    """Assign envs to terrain ``row`` and spread them round-robin over the columns of ``terrain_type``.

    Only sets the terrain bookkeeping and env origins; call ``env.reset()`` afterwards so robots spawn there.
    (A flat type ignores the row: every row of a flat column is the same plane.)
    """
    terrain = env.scene.terrain
    num_rows = terrain.terrain_origins.shape[0]
    if not 0 <= row < num_rows:
        raise ValueError(f"row {row} out of range 0..{num_rows - 1}")
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    cols = terrain_type_columns(env, terrain_type).to(env.device)
    terrain.terrain_levels[env_ids] = row
    terrain.terrain_types[env_ids] = cols[torch.arange(len(env_ids), device=env.device) % len(cols)]
    terrain.env_origins[env_ids] = terrain.terrain_origins[terrain.terrain_levels[env_ids], terrain.terrain_types[env_ids]]
