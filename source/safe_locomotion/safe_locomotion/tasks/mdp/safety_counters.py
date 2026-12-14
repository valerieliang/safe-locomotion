"""Per-episode safety counters (definitions follow docs/reference/terrain_spec.md section 7).

``SafetyCounters`` is a class-based *reward* term used purely as a per-step hook: it updates its counters every
environment step and returns zeros, so it never changes the reward. (Isaac Lab skips reward terms whose weight is
exactly 0, so the term is registered with a non-zero weight; 0 * weight * dt is exactly 0.) It only reads simulator
state, never writes it, and uses no random numbers.

Counters (one value per environment, for the episode in progress):
    joint_pos_limit_steps   steps with any joint position outside the soft position limits
                            (the same limits the training ``dof_pos_limits`` reward uses)
    joint_vel_limit_steps   steps with any joint speed above the soft velocity limits
    joint_limit_steps       steps with either of the above (spec field ``joint_limit_violations``)
    contact_steps           steps with contact force > ``threshold`` N on any non-ankle body
                            (same rule as the training ``undesired_contacts`` reward; spec field ``undesired_contacts``)
    fell                    True once the base-height or bad-orientation termination triggered (not time_out)
    distance                horizontal distance of the base from its spawn point right now
    path_length             summed per-step horizontal base displacement (spec field ``path_length_m``)
    episode_steps           steps taken in the episode

Reading the counters (e.g. from a curriculum term, which runs before the managers reset)::

    counters = get_safety_counters(env)   # SafetyCounters instance
    counters.joint_pos_limit_steps        # (num_envs,) int tensor, full-episode values at curriculum time

Terminal-step ordering: terminations are computed before rewards, so the step that ends an episode is counted
before the reset. On reset the finished episode is copied into the ``last_*`` tensors (valid after the reset, until
that environment finishes its next episode) and the live counters restart from zero.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

COUNTER_NAMES = (
    "joint_pos_limit_steps",
    "joint_vel_limit_steps",
    "joint_limit_steps",
    "contact_steps",
    "fell",
    "distance",
    "path_length",
    "episode_steps",
)


class SafetyCounters(ManagerTermBase):
    """Reward-term hook that maintains per-episode safety counters and always returns zero reward."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        params = cfg.params
        self._asset = env.scene[params.get("asset_cfg", SceneEntityCfg("robot")).name]
        sensor_cfg: SceneEntityCfg = params["sensor_cfg"]  # resolved by the manager (body_ids filled in)
        self._contact_sensor = env.scene.sensors[sensor_cfg.name]
        self._contact_body_ids = sensor_cfg.body_ids
        self._contact_threshold = params.get("threshold", 1.0)
        self._fall_terms = tuple(params.get("fall_terms", ("base_height", "bad_orientation")))

        n, dev = env.num_envs, env.device
        self.joint_pos_limit_steps = torch.zeros(n, dtype=torch.int32, device=dev)
        self.joint_vel_limit_steps = torch.zeros(n, dtype=torch.int32, device=dev)
        self.joint_limit_steps = torch.zeros(n, dtype=torch.int32, device=dev)
        self.contact_steps = torch.zeros(n, dtype=torch.int32, device=dev)
        self.fell = torch.zeros(n, dtype=torch.bool, device=dev)
        self.distance = torch.zeros(n, device=dev)
        self.path_length = torch.zeros(n, device=dev)
        self.episode_steps = torch.zeros(n, dtype=torch.int32, device=dev)
        self.spawn_xy = torch.zeros(n, 2, device=dev)
        self._prev_xy = torch.zeros(n, 2, device=dev)
        # copy of the last finished episode of each env (filled in reset)
        for name in COUNTER_NAMES:
            setattr(self, f"last_{name}", getattr(self, name).clone())

    def reset(self, env_ids: Sequence[int] | None = None):
        if env_ids is None:
            env_ids = slice(None)
        for name in COUNTER_NAMES:
            getattr(self, f"last_{name}")[env_ids] = getattr(self, name)[env_ids]
            getattr(self, name)[env_ids] = 0
        # the reset event has already placed the robot, so this is the spawn point of the new episode
        xy = self._asset.data.root_pos_w[env_ids, :2]
        self.spawn_xy[env_ids] = xy
        self._prev_xy[env_ids] = xy

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        threshold: float = 1.0,
        fall_terms: Sequence[str] = ("base_height", "bad_orientation"),
    ) -> torch.Tensor:
        data = self._asset.data
        # joint limits
        pos, vel = data.joint_pos, data.joint_vel
        lim = data.soft_joint_pos_limits
        pos_bad = ((pos < lim[..., 0]) | (pos > lim[..., 1])).any(dim=1)
        vel_bad = (vel.abs() > data.soft_joint_vel_limits).any(dim=1)
        self.joint_pos_limit_steps += pos_bad
        self.joint_vel_limit_steps += vel_bad
        self.joint_limit_steps += pos_bad | vel_bad
        # undesired contacts (same rule as mdp.undesired_contacts)
        forces = self._contact_sensor.data.net_forces_w_history
        contact = torch.max(torch.norm(forces[:, :, self._contact_body_ids], dim=-1), dim=1)[0] > self._contact_threshold
        self.contact_steps += contact.any(dim=1)
        # falls (terminations are computed before rewards, so this step's flags are current)
        for term in self._fall_terms:
            self.fell |= env.termination_manager.get_term(term)
        # distance
        xy = data.root_pos_w[:, :2]
        self.path_length += torch.norm(xy - self._prev_xy, dim=1)
        self._prev_xy.copy_(xy)
        self.distance = torch.norm(xy - self.spawn_xy, dim=1)
        self.episode_steps += 1
        return torch.zeros(env.num_envs, device=env.device)


def get_safety_counters(env: ManagerBasedRLEnv, term_name: str = "safety_counters") -> SafetyCounters:
    """The SafetyCounters instance registered as reward term ``term_name``."""
    return env.reward_manager.get_term_cfg(term_name).func
