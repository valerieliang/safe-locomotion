# lin_vel_cmd_levels / ang_vel_cmd_levels: copied unchanged from unitree_rl_lab (commit 4960b84), tasks/locomotion/mdp. Apache-2.0 (see licenses/unitree_rl_lab_LICENSE).
# terrain_levels_vel_logged: promotion/demotion logic copied from Isaac Lab (BSD-3-Clause), plus read-only logging.

from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains import TerrainImporter

from .safety_counters import get_safety_counters

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def lin_vel_cmd_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    reward_term_name: str = "track_lin_vel_xy",
) -> torch.Tensor:
    command_term = env.command_manager.get_term("base_velocity")
    ranges = command_term.cfg.ranges
    limit_ranges = command_term.cfg.limit_ranges

    reward_term = env.reward_manager.get_term_cfg(reward_term_name)
    reward = torch.mean(env.reward_manager._episode_sums[reward_term_name][env_ids]) / env.max_episode_length_s

    if env.common_step_counter % env.max_episode_length == 0:
        if reward > reward_term.weight * 0.8:
            delta_command = torch.tensor([-0.1, 0.1], device=env.device)
            ranges.lin_vel_x = torch.clamp(
                torch.tensor(ranges.lin_vel_x, device=env.device) + delta_command,
                limit_ranges.lin_vel_x[0],
                limit_ranges.lin_vel_x[1],
            ).tolist()
            ranges.lin_vel_y = torch.clamp(
                torch.tensor(ranges.lin_vel_y, device=env.device) + delta_command,
                limit_ranges.lin_vel_y[0],
                limit_ranges.lin_vel_y[1],
            ).tolist()

    return torch.tensor(ranges.lin_vel_x[1], device=env.device)


def ang_vel_cmd_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    reward_term_name: str = "track_ang_vel_z",
) -> torch.Tensor:
    command_term = env.command_manager.get_term("base_velocity")
    ranges = command_term.cfg.ranges
    limit_ranges = command_term.cfg.limit_ranges

    reward_term = env.reward_manager.get_term_cfg(reward_term_name)
    reward = torch.mean(env.reward_manager._episode_sums[reward_term_name][env_ids]) / env.max_episode_length_s

    if env.common_step_counter % env.max_episode_length == 0:
        if reward > reward_term.weight * 0.8:
            delta_command = torch.tensor([-0.1, 0.1], device=env.device)
            ranges.ang_vel_z = torch.clamp(
                torch.tensor(ranges.ang_vel_z, device=env.device) + delta_command,
                limit_ranges.ang_vel_z[0],
                limit_ranges.ang_vel_z[1],
            ).tolist()

    return torch.tensor(ranges.ang_vel_z[1], device=env.device)


# ----------------------------------------------------------------------------------------------------------------
# Terrain curriculum with logging (v1)
# ----------------------------------------------------------------------------------------------------------------
def terrain_type_names(terrain: TerrainImporter) -> list[str]:
    """Sub-terrain type name for each terrain column, derived exactly as the terrain generator assigns them.

    Mirrors TerrainGenerator._generate_curriculum_terrains: column ``c`` gets the first sub-terrain whose cumulative
    (normalized) proportion exceeds ``c / num_cols + 0.001``. The name is the sub-terrain key up to the first
    underscore ("flat", "stairs_up" -> "stairs", "ramp_up" -> "ramp").
    """
    import numpy as np

    gen_cfg = terrain.cfg.terrain_generator
    proportions = np.array([sub_cfg.proportion for sub_cfg in gen_cfg.sub_terrains.values()])
    proportions /= np.sum(proportions)
    names = [key.split("_")[0] for key in gen_cfg.sub_terrains.keys()]
    cum = np.cumsum(proportions)
    return [names[int(np.min(np.where(c / gen_cfg.num_cols + 0.001 < cum)[0]))] for c in range(gen_cfg.num_cols)]


def _terrain_type_index(terrain: TerrainImporter) -> tuple[list[str], torch.Tensor]:
    """(type names, per-column type index tensor); computed once and cached on the terrain importer."""
    cached = getattr(terrain, "_safeloco_col_types", None)
    if cached is None:
        col_names = terrain_type_names(terrain)
        names = list(dict.fromkeys(col_names))  # unique, in order of first appearance
        col_idx = torch.tensor([names.index(n) for n in col_names], device=terrain.device)
        cached = (names, col_idx)
        terrain._safeloco_col_types = cached
    return cached


def terrain_levels_vel_logged(
    env: ManagerBasedRLEnv, env_ids: Sequence[int], asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> dict[str, torch.Tensor]:
    """Isaac Lab's ``terrain_levels_vel`` (same promotion/demotion logic, but envs that have not run an episode yet are skipped), returning a dict for logging.

    Isaac Lab logs each key as ``Curriculum/terrain_levels/<key>``:
      - ``mean``: mean terrain level over all envs (what the original term returned).
      - ``<type>/level_mean``, ``<type>/level_max``: over all envs of that terrain type (flat, stairs, ramp).
      - ``<type>/frac_promoted``, ``<type>/frac_demoted``: among the envs of that type being reset now.
    Everything beyond the ``update_env_origins`` call is read-only, so learning is unaffected.
    """
    # --- same as isaaclab_tasks...mdp.curriculums.terrain_levels_vel, except for the `ran` mask below ---
    asset: Articulation = env.scene[asset_cfg.name]
    terrain: TerrainImporter = env.scene.terrain
    command = env.command_manager.get_command("base_velocity")
    # compute the distance the robot walked
    distance = torch.norm(asset.data.root_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1)
    # robots that walked far enough progress to harder terrains
    move_up = distance > terrain.cfg.terrain_generator.size[0] / 2
    # robots that walked less than half of their required distance go to simpler terrains
    move_down = distance < torch.norm(command[env_ids, :2], dim=1) * env.max_episode_length_s * 0.5
    move_down *= ~move_up
    # v1 change: envs whose episode has not run yet (episode_length_buf == 0, i.e. the initial reset at env creation,
    # when robots still sit at their grid spawn positions far from the terrain origins) are neither promoted nor demoted
    ran = env.episode_length_buf[env_ids] > 0
    move_up &= ran
    move_down &= ran
    # update terrain levels
    terrain.update_env_origins(env_ids, move_up, move_down)
    # --- end of identical section; logging below only reads ---
    return _terrain_log(env, env_ids, move_up, move_down)


def _terrain_log(
    env: ManagerBasedRLEnv, env_ids: Sequence[int], move_up: torch.Tensor, move_down: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Read-only logging shared by every terrain curriculum term (call after ``update_env_origins``)."""
    terrain: TerrainImporter = env.scene.terrain
    levels = terrain.terrain_levels
    out = {"mean": torch.mean(levels.float())}
    names, col_idx = _terrain_type_index(terrain)
    env_type = col_idx[terrain.terrain_types]
    reset_type = env_type[env_ids]
    counters = get_safety_counters(env) if "safety_counters" in env.reward_manager.active_terms else None
    reset_ids = torch.arange(env.num_envs, device=env.device)[env_ids]  # env_ids may be a tensor, list or slice
    for i, name in enumerate(names):
        of_type = env_type == i
        if of_type.any():
            out[f"{name}/level_mean"] = levels[of_type].float().mean()
            out[f"{name}/level_max"] = levels[of_type].max().float()
        resetting = reset_type == i
        if resetting.any():  # keys are omitted when no env of this type resets, so averages are not diluted by NaN
            out[f"{name}/frac_promoted"] = move_up[resetting].float().mean()
            out[f"{name}/frac_demoted"] = move_down[resetting].float().mean()
            if counters is not None:  # full-episode counters (curriculum runs before the managers reset)
                ids = reset_ids[resetting]
                for key in ("joint_pos_limit_steps", "joint_vel_limit_steps", "contact_steps", "fell", "distance"):
                    out[f"{name}/ep_{key}"] = getattr(counters, key)[ids].float().mean()
    return out


# ----------------------------------------------------------------------------------------------------------------
# Safety-gated terrain curricula (HardGate, SoftScore, Adaptive)
# ----------------------------------------------------------------------------------------------------------------
def terrain_levels_safety_gated(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    mode: str = "HardGate",
    max_joint_limit_frac: float = 0.05,
    max_contact_frac: float = 0.05,
    tighten: float = 0.0,
    alpha: float = 0.5,
    promote_score: float = 0.85,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> dict[str, torch.Tensor]:
    """Terrain curriculum that promotes only robots that walked far AND safely. Demotion is unchanged from Baseline.

    Safety quantities come from the per-episode counters (``SafetyCounters``; the curriculum runs before the managers
    reset, so they hold full-episode values). Step counts are turned into fractions of the episode's steps, so a
    robot that fell early is not judged on a shorter window than one that ran all 20 s:

        jl  = joint_limit_steps / episode_steps    (joint position or velocity limit exceeded; docs/reference/terrain_spec.md s7)
        con = contact_steps     / episode_steps    (non-ankle contact above 1 N; docs/reference/terrain_spec.md s7)
        far = distance > terrain_size / 2          (Baseline's promotion test)

    Modes:
        HardGate  hard gate:   promote iff far and not fell and jl <= max_joint_limit_frac and con <= max_contact_frac
        SoftScore  soft score:  safety = 0 if fell else 1 - clip(0.5 * jl / max_joint_limit_frac + 0.5 * con / max_contact_frac, 0, 1)
                         dist   = clip(distance / (terrain_size / 2), 0, 1)
                         promote iff alpha * dist + (1 - alpha) * safety >= promote_score
                         (with alpha 0.5, a perfectly safe robot is promoted at (2 * promote_score - 1) of the Baseline
                         distance: 70 % for 0.85, 50 % for 0.75 (the SoftScore config). An unsafe one never: with safety 0
                         the maximum score is alpha = 0.5 < promote_score)
        Adaptive  adaptive:    HardGate with both thresholds shrunk linearly with the robot's current level:
                         thr(level) = thr * (1 - tighten * level / (num_rows - 1)); ``tighten`` in [0, 1)
                         tighten = 0 is exactly HardGate.

    ``mode`` is one of "HardGate", "SoftScore", "Adaptive". Extra log keys (``Curriculum/terrain_levels/...``):
        ``frac_blocked``  among resetting envs: far enough for Baseline but refused promotion by the safety rule.
        ``frac_far``      among resetting envs: Baseline would have promoted.
    """
    if mode not in ("HardGate", "SoftScore", "Adaptive"):
        raise ValueError(f"unknown safety-gate mode {mode!r}")
    asset: Articulation = env.scene[asset_cfg.name]
    terrain: TerrainImporter = env.scene.terrain
    command = env.command_manager.get_command("base_velocity")
    counters = get_safety_counters(env)

    half = terrain.cfg.terrain_generator.size[0] / 2
    distance = torch.norm(asset.data.root_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1)
    far = distance > half
    ran = env.episode_length_buf[env_ids] > 0  # skip the initial reset (see terrain_levels_vel_logged)

    steps = counters.episode_steps[env_ids].clamp(min=1).float()
    jl = counters.joint_limit_steps[env_ids].float() / steps
    con = counters.contact_steps[env_ids].float() / steps
    fell = counters.fell[env_ids]

    if mode == "SoftScore":
        unsafe = 0.5 * jl / max_joint_limit_frac + 0.5 * con / max_contact_frac
        safety = (1.0 - unsafe.clamp(0.0, 1.0)) * (~fell).float()
        score = alpha * (distance / half).clamp(0.0, 1.0) + (1.0 - alpha) * safety
        promote = score >= promote_score
    else:
        scale = 1.0
        if mode == "Adaptive":
            num_rows = terrain.cfg.terrain_generator.num_rows
            level = terrain.terrain_levels[env_ids].float()
            scale = 1.0 - tighten * level / max(num_rows - 1, 1)
        safe = (~fell) & (jl <= max_joint_limit_frac * scale) & (con <= max_contact_frac * scale)
        promote = far & safe

    move_up = promote & ran
    # demotion: identical to Baseline (walked less than half of the commanded distance)
    move_down = distance < torch.norm(command[env_ids, :2], dim=1) * env.max_episode_length_s * 0.5
    move_down = move_down & ~(far | move_up) & ran
    terrain.update_env_origins(env_ids, move_up, move_down)

    out = _terrain_log(env, env_ids, move_up, move_down)
    out["frac_far"] = (far & ran).float().mean()
    out["frac_blocked"] = (far & ran & ~move_up).float().mean()
    return out
