"""Terrain-relative height terms (Baseline fix: world-z height checks break on inverted pyramid terrains,
where robots spawn below z = 0). On flat ground these reduce exactly to the world-z versions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def ground_height(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Mean terrain z under the robot from the height scanner (ignores rays that hit nothing)."""
    hits_z = env.scene.sensors[sensor_cfg.name].data.ray_hits_w[..., 2]
    valid = torch.isfinite(hits_z)
    total = torch.where(valid, hits_z, torch.zeros_like(hits_z)).sum(dim=1)
    return total / valid.sum(dim=1).clamp(min=1)


def root_height_below_minimum_terrain(
    env: ManagerBasedRLEnv,
    minimum_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
) -> torch.Tensor:
    """Terminate when the root is less than `minimum_height` above the terrain under the robot."""
    asset = env.scene[asset_cfg.name]
    return asset.data.root_pos_w[:, 2] - ground_height(env, sensor_cfg) < minimum_height


def foot_clearance_reward_terrain(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_height: float,
    std: float,
    tanh_mult: float,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
) -> torch.Tensor:
    """unitree foot_clearance_reward, with foot height measured above the mean terrain under the robot."""
    asset = env.scene[asset_cfg.name]
    foot_z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - ground_height(env, sensor_cfg).unsqueeze(1)
    foot_z_target_error = torch.square(foot_z - target_height)
    foot_velocity_tanh = torch.tanh(tanh_mult * torch.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=2))
    return torch.exp(-torch.sum(foot_z_target_error * foot_velocity_tanh, dim=1) / std)
