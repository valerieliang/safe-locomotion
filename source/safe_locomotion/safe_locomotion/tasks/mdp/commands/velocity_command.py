# Copied unchanged from unitree_rl_lab (commit 4960b84), tasks/locomotion/mdp. Apache-2.0 (see licenses/unitree_rl_lab_LICENSE).

from __future__ import annotations

from dataclasses import MISSING

from isaaclab.envs.mdp import UniformVelocityCommandCfg
from isaaclab.utils import configclass


@configclass
class UniformLevelVelocityCommandCfg(UniformVelocityCommandCfg):
    limit_ranges: UniformVelocityCommandCfg.Ranges = MISSING
