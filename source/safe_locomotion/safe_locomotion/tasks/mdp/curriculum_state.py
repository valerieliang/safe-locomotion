"""Save / restore the curriculum state that is NOT in the policy checkpoint.

A resumed run would otherwise restart every robot on row 0 with the initial command ranges. The state saved next to
each ``model_<iter>.pt`` as ``curriculum_<iter>.pt`` is:
  - each env's terrain level and terrain column (plus the column's type name),
  - the command ranges (lin_vel_x / lin_vel_y / ang_vel_z / ... as grown by lin_vel_cmd_levels),
  - ``env.common_step_counter`` (lin_vel_cmd_levels only fires when it is a multiple of the episode length).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .curriculums import _terrain_type_index

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def curriculum_path_for(model_path: str) -> str:
    """``.../model_300.pt`` -> ``.../curriculum_300.pt``."""
    import os

    d, f = os.path.split(model_path)
    if not f.startswith("model_"):
        raise ValueError(f"not a model checkpoint name: {model_path}")
    return os.path.join(d, "curriculum_" + f[len("model_") :])


def get_curriculum_state(env: ManagerBasedRLEnv) -> dict:
    terrain = env.scene.terrain
    ranges = env.command_manager.get_term("base_velocity").cfg.ranges
    state = {
        "num_envs": env.num_envs,
        "command_ranges": {k: (None if v is None else list(v)) for k, v in ranges.to_dict().items()},
        "common_step_counter": int(env.common_step_counter),
    }
    if terrain.terrain_origins is not None:
        names, col_idx = _terrain_type_index(terrain)
        state["terrain_levels"] = terrain.terrain_levels.detach().cpu().clone()
        state["terrain_types"] = terrain.terrain_types.detach().cpu().clone()
        state["terrain_type_names"] = [names[i] for i in col_idx[terrain.terrain_types].tolist()]
    return state


def describe_curriculum_state(state: dict) -> str:
    """One-line-per-item summary (used for the save/restore log lines and for before/after comparison)."""
    lines = [f"  command_ranges: {state['command_ranges']}", f"  common_step_counter: {state['common_step_counter']}"]
    if "terrain_levels" in state:
        lv, ty = state["terrain_levels"], state["terrain_type_names"]
        for name in dict.fromkeys(ty):
            sel = torch.tensor([t == name for t in ty])
            hist = torch.bincount(lv[sel], minlength=int(lv.max()) + 1).tolist()
            lines.append(f"  {name}: n={int(sel.sum())} level mean={lv[sel].float().mean():.3f} max={int(lv[sel].max())} hist={hist}")
    return "\n".join(lines)


def save_curriculum_state(env: ManagerBasedRLEnv, path: str) -> None:
    state = get_curriculum_state(env)
    torch.save(state, path)
    print(f"[INFO] Saved curriculum state to {path}\n{describe_curriculum_state(state)}")


def restore_curriculum_state(env: ManagerBasedRLEnv, state: dict) -> None:
    """Restore a saved state into a freshly created env, then reset all envs so robots spawn at the restored rows.

    The reset skips the curriculum manager's update (otherwise the all-env reset would promote/demote the restored
    levels based on the old robot positions).
    """
    if state["num_envs"] != env.num_envs:
        raise ValueError(f"curriculum state is for {state['num_envs']} envs but this env has {env.num_envs}")
    terrain = env.scene.terrain
    if "terrain_levels" in state and terrain.terrain_origins is not None:
        terrain.terrain_levels[:] = state["terrain_levels"].to(terrain.terrain_levels.device)
        terrain.terrain_types[:] = state["terrain_types"].to(terrain.terrain_types.device)
        terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    ranges = env.command_manager.get_term("base_velocity").cfg.ranges
    for key, value in state["command_ranges"].items():
        setattr(ranges, key, None if value is None else (tuple(value) if isinstance(getattr(ranges, key), tuple) else list(value)))
    env.common_step_counter = state["common_step_counter"]
    cm = env.curriculum_manager
    cm.compute, orig_compute = (lambda env_ids=None: None), cm.compute
    try:
        env.reset()
    finally:
        cm.compute = orig_compute
    env.extras.pop("log", None)  # drop the log of the pre-restore reset; Isaac Lab re-sends env.extras every step
    now = get_curriculum_state(env)
    same = now["command_ranges"] == state["command_ranges"] and now["common_step_counter"] == state["common_step_counter"]
    if "terrain_levels" in state:
        same = same and torch.equal(now["terrain_levels"], state["terrain_levels"].cpu())
        same = same and torch.equal(now["terrain_types"], state["terrain_types"].cpu())
    print(
        f"[INFO] Restored curriculum state (per-env levels/types, ranges, step counter identical to file: {same})\n"
        f"{describe_curriculum_state(now)}"
    )
    if not same:
        raise RuntimeError("curriculum state changed during restore")
