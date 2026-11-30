# Adapted from unitree_rl_lab (https://github.com/unitreerobotics/unitree_rl_lab, commit 4960b84),
# tasks/locomotion/robots/g1/29dof/velocity_env_cfg.py. Apache-2.0 (see licenses/unitree_rl_lab_LICENSE).
#
# Baseline changes vs. upstream (see git history; this file is the source of truth):
#   - training terrain: G1_STAIRS_RAMP_CFG (flat 20%, ascending stairs 3-21 cm 40%, ascending ramps 2.9-30 deg 40%)
#   - max_init_terrain_level = 0 (all robots start on the easiest row)
#   - speed curriculum ON: command ranges start at lin_vel x/y +-0.1 m/s and ang_vel_z +-0.2 rad/s from the start,
#     growing toward limit_ranges via the lin_vel_cmd_levels curriculum (enabled)
#   - termination_penalty reward added (weight -200)
#   - base_height reward, base_height termination and feet_clearance are terrain-relative (height_scanner);
#     world z broke on pit terrains
#   - imports changed when porting

import math

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from safe_locomotion.assets.unitree import UNITREE_G1_29DOF_CFG as ROBOT_CFG
from safe_locomotion.tasks import mdp

COBBLESTONE_ROAD_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=9,
    num_cols=21,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.5),
    },
)


# Baseline training terrain: flat + ascending stairs + ascending ramps (matches eval spec ranges)
G1_STAIRS_RAMP_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,          # difficulty levels
    num_cols=20,          # tiles per level
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.2),
        "stairs_up": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.4,
            step_height_range=(0.03, 0.21),
            step_width=0.30,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "ramp_up": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.4,
            slope_range=(math.tan(math.radians(2.9)), math.tan(math.radians(30.0))),
            platform_width=2.0,
            inverted=True,
        ),
    },
)


@configclass
class RobotSceneCfg(InteractiveSceneCfg):
    """Configuration for the terrain scene with a legged robot."""

    # ground terrain
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",  # "plane", "generator"
        terrain_generator=G1_STAIRS_RAMP_CFG,
        max_init_terrain_level=0,   # Baseline: every robot starts on the easiest row
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )
    # robots
    robot: ArticulationCfg = ROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # sensors
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    # lights
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class EventCfg:
    """Configuration for events."""

    # startup
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.0),
            "dynamic_friction_range": (0.3, 1.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )

    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "mass_distribution_params": (-1.0, 3.0),
            "operation": "add",
        },
    )

    # reset
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "force_range": (0.0, 0.0),
            "torque_range": (-0.0, 0.0),
        },
    )

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (1.0, 1.0),
            "velocity_range": (-1.0, 1.0),
        },
    )

    # interval
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(5.0, 5.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )


@configclass
class CommandsCfg:
    """Command specifications for the MDP."""

    base_velocity = mdp.UniformLevelVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.02,
        rel_heading_envs=1.0,
        heading_command=False,
        debug_vis=True,
        ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.1, 0.1), lin_vel_y=(-0.1, 0.1), ang_vel_z=(-0.2, 0.2)
        ),
        limit_ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.5, 1.0), lin_vel_y=(-0.3, 0.3), ang_vel_z=(-0.2, 0.2)
        ),
    )


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    JointPositionAction = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[".*"], scale=0.25, use_default_offset=True
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        # observation terms (order preserved)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, noise=Unoise(n_min=-1.5, n_max=1.5))
        last_action = ObsTerm(func=mdp.last_action)
        # gait_phase = ObsTerm(func=mdp.gait_phase, params={"period": 0.8})

        def __post_init__(self):
            self.history_length = 5
            self.enable_corruption = True
            self.concatenate_terms = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()

    @configclass
    class CriticCfg(ObsGroup):
        """Observations for critic group."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05)
        last_action = ObsTerm(func=mdp.last_action)
        # gait_phase = ObsTerm(func=mdp.gait_phase, params={"period": 0.8})
        # height_scanner = ObsTerm(func=mdp.height_scan,
        #     params={"sensor_cfg": SceneEntityCfg("height_scanner")},
        #     clip=(-1.0, 5.0),
        # )

        def __post_init__(self):
            self.history_length = 5

    # privileged observations
    critic: CriticCfg = CriticCfg()


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # -- task
    track_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=0.5, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )

    alive = RewTerm(func=mdp.is_alive, weight=0.15)
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)  # Baseline: falling costs (as in Isaac Lab's G1 rough config)

    # -- base
    base_linear_velocity = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    base_angular_velocity = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-0.001)
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-5.0)
    energy = RewTerm(func=mdp.energy, weight=-2e-5)

    joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    ".*_shoulder_.*_joint",
                    ".*_elbow_joint",
                    ".*_wrist_.*",
                ],
            )
        },
    )
    joint_deviation_waists = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-1,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    "waist.*",
                ],
            )
        },
    )
    joint_deviation_legs = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_roll_joint", ".*_hip_yaw_joint"])},
    )

    # -- robot
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-5.0)
    # NOTE: Isaac Lab's base_height_l2 takes a plain mean of the height-scanner ray hits (no handling of rays that
    # miss), unlike our ground_height helper in mdp/terrain_relative.py, which ignores non-finite hits. This is
    # fine here: the 20 m terrain border means the rays always hit.
    base_height = RewTerm(
        func=mdp.base_height_l2,
        weight=-10,
        params={"target_height": 0.78, "sensor_cfg": SceneEntityCfg("height_scanner")},
    )

    # -- feet
    gait = RewTerm(
        func=mdp.feet_gait,
        weight=0.5,
        params={
            "period": 0.8,
            "offset": [0.0, 0.5],
            "threshold": 0.55,
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*"),
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.2,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll.*"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*"),
        },
    )
    feet_clearance = RewTerm(
        func=mdp.foot_clearance_reward_terrain,
        weight=1.0,
        params={
            "std": 0.05,
            "tanh_mult": 2.0,
            "target_height": 0.1,
            "asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll.*"),
        },
    )

    # -- other
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1,
        params={
            "threshold": 1,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["(?!.*ankle.*).*"]),
        },
    )


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_height = DoneTerm(func=mdp.root_height_below_minimum_terrain, params={"minimum_height": 0.2})
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.8})


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""

    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)
    lin_vel_cmd_levels = CurrTerm(mdp.lin_vel_cmd_levels)


@configclass
class RobotEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the locomotion velocity-tracking environment."""

    # Scene settings
    scene: RobotSceneCfg = RobotSceneCfg(num_envs=4096, env_spacing=2.5)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        """Post initialization."""
        # general settings
        self.decimation = 4
        self.episode_length_s = 20.0
        # simulation settings
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15

        # update sensor update periods
        # we tick all the sensors based on the smallest update period (physics update period)
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt

        # check if terrain levels curriculum is enabled - if so, enable curriculum for terrain generator
        # this generates terrains with increasing difficulty and is useful for training
        if getattr(self.curriculum, "terrain_levels", None) is not None:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = True
        else:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = False


@configclass
class RobotPlayEnvCfg(RobotEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 10
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges


# ----------------------------------------------------------------------------------------------------------------
# SafeLoco-G1-Baseline-v1: Baseline with the final-experiment environment changes. Everything below is v1 only; v0 above is
# frozen so old v0 checkpoints still load in play.py.
# ----------------------------------------------------------------------------------------------------------------
@configclass
class ObservationsV1Cfg(ObservationsCfg):
    """v1 observations: v0 proprioception (5-step history) + a 187-ray height scan (no history), as in Rudin et al.

    History is set per term (the group-level history_length is None) so the height scan is not stacked.
    Height scan settings match Isaac Lab's rough-terrain velocity config (Unoise(-0.1, 0.1) on the policy copy,
    clip (-1, 1)); the critic copy has no noise.
    """

    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            noise=Unoise(n_min=-0.1, n_max=0.1),
            clip=(-1.0, 1.0),
        )

        def __post_init__(self):
            super().__post_init__()
            self.history_length = None  # per-term history below (a group-level value would override it)
            for name in (
                "base_ang_vel",
                "projected_gravity",
                "velocity_commands",
                "joint_pos_rel",
                "joint_vel_rel",
                "last_action",
            ):
                getattr(self, name).history_length = 5
            self.height_scan.history_length = 1

    @configclass
    class CriticCfg(ObservationsCfg.CriticCfg):
        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 1.0),
        )

        def __post_init__(self):
            super().__post_init__()
            self.history_length = None
            for name in (
                "base_lin_vel",
                "base_ang_vel",
                "projected_gravity",
                "velocity_commands",
                "joint_pos_rel",
                "joint_vel_rel",
                "last_action",
            ):
                getattr(self, name).history_length = 5
            self.height_scan.history_length = 1

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class CurriculumV1Cfg:
    """v1 curriculum: same terms as v0, with the terrain term replaced by its logging copy (same logic)."""

    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel_logged)
    lin_vel_cmd_levels = CurrTerm(mdp.lin_vel_cmd_levels)


@configclass
class RewardsV1Cfg(RewardsCfg):
    """v0 rewards + the safety-counter hook (returns exactly 0, so the reward is unchanged; see mdp/safety_counters.py).

    Its weight must be non-zero: Isaac Lab skips reward terms with weight == 0, and the term would never run.
    """

    safety_counters = RewTerm(
        func=mdp.SafetyCounters,
        weight=1.0,
        params={
            "threshold": 1.0,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["(?!.*ankle.*).*"]),  # same as undesired_contacts
        },
    )


@configclass
class RobotEnvV1Cfg(RobotEnvCfg):
    """Baseline-v1 training environment (see the changes listed in the commits on infra/final-env)."""

    observations: ObservationsV1Cfg = ObservationsV1Cfg()
    curriculum: CurriculumV1Cfg = CurriculumV1Cfg()
    rewards: RewardsV1Cfg = RewardsV1Cfg()


# ---------------------------------------------------------------------------------------------------------------
# Variants. Each changes ONLY its own piece relative to Baseline-v1; check with scripts/compare_env_yaml.py.
# The thresholds below are first guesses (to be justified/tuned by the team, see README "Variants").
# ---------------------------------------------------------------------------------------------------------------
# Safety-gate thresholds shared by HardGate/SoftScore/Adaptive, as fractions of the episode's steps. Written out explicitly (not left as
# function defaults) so every run's params/env.yaml records them.
#   joint limits 5 %  (50 / 1000 steps): Baseline-v1 averaged ~40-58 steps/episode on stairs during training, so the gate
#                                        blocks a real share of Baseline's promotions.
#   contacts   0.5 %  (5 / 1000 steps):  Baseline-v1 averaged ~1-2 steps/episode; at 5 % the contact gate would never bite.
SAFETY_GATE_THRESHOLDS = {"max_joint_limit_frac": 0.05, "max_contact_frac": 0.005}


@configclass
class RewardsRewardPenaltyCfg(RewardsV1Cfg):
    """RewardPenalty: Baseline-v1 with larger safety penalties in the reward (distance-only promotion unchanged)."""

    def __post_init__(self):
        self.dof_pos_limits.weight = -50.0  # Baseline: -5   (joint position limits), x10
        self.undesired_contacts.weight = -10.0  # Baseline: -1   (non-ankle contacts), x10


@configclass
class HardGateCfg(CurriculumV1Cfg):
    """HardGate: hard gate (far AND no fall AND joint-limit / contact step fractions below threshold)."""

    terrain_levels = CurrTerm(func=mdp.terrain_levels_safety_gated, params={"mode": "HardGate", **SAFETY_GATE_THRESHOLDS})


@configclass
class SoftScoreCfg(CurriculumV1Cfg):
    """SoftScore: soft score = alpha * distance + (1 - alpha) * safety, promote above a score threshold."""

    terrain_levels = CurrTerm(
        func=mdp.terrain_levels_safety_gated,
        # promote_score 0.75: at full distance safety must be >= 0.5, i.e. jl <= 5 % with no contacts -- the same
        # strictness as HardGate's joint-limit gate, so HardGate vs SoftScore isolates hard gate vs soft score. (0.85 needed jl <= ~3 %.)
        params={"mode": "SoftScore", **SAFETY_GATE_THRESHOLDS, "alpha": 0.5, "promote_score": 0.75},
    )


@configclass
class AdaptiveCfg(CurriculumV1Cfg):
    """Adaptive: HardGate whose thresholds tighten linearly with terrain level (down to 40 % at the top row)."""

    terrain_levels = CurrTerm(
        func=mdp.terrain_levels_safety_gated, params={"mode": "Adaptive", **SAFETY_GATE_THRESHOLDS, "tighten": 0.6}
    )


@configclass
class RobotEnvRewardPenaltyCfg(RobotEnvV1Cfg):
    rewards: RewardsRewardPenaltyCfg = RewardsRewardPenaltyCfg()


@configclass
class RobotEnvHardGateCfg(RobotEnvV1Cfg):
    curriculum: HardGateCfg = HardGateCfg()


@configclass
class RobotEnvSoftScoreCfg(RobotEnvV1Cfg):
    curriculum: SoftScoreCfg = SoftScoreCfg()


@configclass
class RobotEnvAdaptiveCfg(RobotEnvV1Cfg):
    curriculum: AdaptiveCfg = AdaptiveCfg()


@configclass
class RobotPlayEnvV1Cfg(RobotEnvV1Cfg):
    """Play environment for Baseline-v1 (same settings as RobotPlayEnvCfg, on the v1 observations/curriculum/rewards)."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 10
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges


@configclass
class NoCurriculumCfg:
    """No curriculum terms (terrain levels and command ranges stay where they are put)."""


@configclass
class RobotPlayPinnedEnvV1Cfg(RobotEnvV1Cfg):
    """Baseline-v1 for videos and capability sweeps: robots are pinned to a terrain type/row (``mdp.pin_terrain``),
    commanded with a constant forward velocity, curriculum off, no pushes, camera follows robot 0.

    The full 10 x 20 terrain grid is kept (row r = the same difficulty as training row r). Pinning is applied after the
    env is created: play.py ``--terrain_type/--terrain_row`` and scripts/row_sweep.py call ``mdp.pin_terrain``.
    """

    forward_speed: float = 0.5  # commanded vx (m/s); vy and yaw rate are 0

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.curriculum = NoCurriculumCfg()
        # post_init of the base class turned the generator's curriculum mode off (no terrain_levels term); rows are needed
        self.scene.terrain.terrain_generator.curriculum = True
        self.events.push_robot = None
        cmd = self.commands.base_velocity
        cmd.ranges = mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(self.forward_speed, self.forward_speed), lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0)
        )
        cmd.rel_standing_envs = 0.0
        cmd.debug_vis = False  # no command arrows in videos
        self.viewer.origin_type = "asset_root"
        self.viewer.asset_name = "robot"
        self.viewer.env_index = 0
        self.viewer.eye = (2.5, 2.5, 1.5)
