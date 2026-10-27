"""Local ``~/rsl_rl`` AMP configuration."""

import os

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from parallel_training.tasks.amp.mdp.parallel_interface import AMP_JOINT_NAMES, RSI_JOINT_NAMES
from parallel_asset.mjcf_markers import load_body_sites
from parallel_asset.resources import MJCF_PATH


@configclass
class RslRlAmpAlgorithmCfg(RslRlPpoAlgorithmCfg):
    class_name = "rsl_rl.algorithms:AMP"
    motion_dir: str = os.environ.get("PARALLEL_AMP_MOTION_DIR", "")
    rsi_motion_dir: str = os.environ.get("PARALLEL_AMP_RSI_MOTION_DIR", "")
    motion_file_pattern: str | None = os.environ.get("PARALLEL_AMP_MOTION_FILE_PATTERN") or None
    motion_dataset_format: str = "variable_dof"
    amp_coordinate_frame: str = os.environ.get("PARALLEL_AMP_COORDINATE_FRAME", "world")
    joint_names: list[str] = list(AMP_JOINT_NAMES)
    rsi_joint_names: list[str] = list(RSI_JOINT_NAMES)
    # MJCF foot collision boxes, expressed in each foot body's axes (full sizes).
    rsi_support_body_boxes: dict = {
        "left_ankle_roll_link": ([0.00991336265, -0.000015916422, -0.0349999189], [0.18, 0.088, 0.02]),
        "right_ankle_roll_link": ([0.00991336265, 0.0, -0.0349999189], [0.18, 0.088, 0.02]),
    }
    rsi_support_clearance: float = 0.005
    key_body_names: list[str] = ["left_ankle_roll_link", "right_ankle_roll_link"]
    marker_body_points: dict = {
        name: {"body_name": site.body_name, "position": list(site.pos)}
        for name, site in load_body_sites(MJCF_PATH, ("left_toe", "right_toe")).items()
    }
    amp_include_root_height: bool = False
    reference_state_initialization: bool = True
    discriminator_hidden_dims: list[int] = [512, 256]
    discriminator_activation: str = "lrelu"
    discriminator_learning_rate: float = 5.0e-4
    discriminator_batch_size: int = 4096
    discriminator_updates: int = 20
    discriminator_loss_scale: float = 1.0
    discriminator_gradient_penalty_scale: float = 10.0
    discriminator_logit_regularization_scale: float = 0.0
    amp_replay_buffer_size: int = 1_000_000
    # Task/style coefficients are independent legacy scales; AMP converts them internally.
    task_reward_scale: float = 0.65
    style_reward_scale: float = float(os.environ.get("PARALLEL_AMP_STYLE_REWARD_SCALE", "0.06"))


@configclass
class AmpFlatPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 30_000
    save_interval = 500
    clip_actions = 100.0
    experiment_name = "parallel_amp_flat"
    obs_groups = {"actor": ["policy"], "critic": ["critic"], "discriminator": ["amp"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0, std_type="log"),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=False)
    algorithm = RslRlAmpAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.02,
        max_grad_norm=1.0,
    )


@configclass
class AmpMotorFlatPPORunnerCfg(AmpFlatPPORunnerCfg):
    experiment_name = "parallel_amp_motor_flat"
    clip_actions = 100.0


@configclass
class AmpRoughPPORunnerCfg(AmpFlatPPORunnerCfg):
    experiment_name = "parallel_amp_rough"


@configclass
class AmpMotorRoughPPORunnerCfg(AmpRoughPPORunnerCfg):
    experiment_name = "parallel_amp_motor_rough"
    clip_actions = 100.0
