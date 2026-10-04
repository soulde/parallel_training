"""Local ``~/rsl_rl`` AMP configuration."""

import os

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from parallel_training.tasks.amp.mdp.parallel_interface import RSI_JOINT_NAMES, VIRTUAL_JOINT_NAMES


@configclass
class RslRlAmpAlgorithmCfg(RslRlPpoAlgorithmCfg):
    class_name = "rsl_rl.algorithms:AMP"
    motion_dir: str = os.environ.get("PARALLEL_AMP_MOTION_DIR", "")
    rsi_motion_dir: str = os.environ.get("PARALLEL_AMP_RSI_MOTION_DIR", "")
    motion_dataset_format: str = "variable_dof"
    joint_names: list[str] = list(VIRTUAL_JOINT_NAMES)
    rsi_joint_names: list[str] | None = list(RSI_JOINT_NAMES)
    key_body_names: list[str] = ["left_ankle_roll_link", "right_ankle_roll_link"]
    motion_quaternion_format: str = "wxyz"
    observation_profile: str = "chocolate"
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
    # Matches Chocolate AMP's task lerp 0.8 and AMP coefficient 0.2:
    # style scale = 0.2 * (1 - 0.8) = 0.04 for the bounded AMP reward.
    task_reward_scale: float = 0.8
    style_reward_scale: float = 0.04


@configclass
class AmpFlatPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 100_000
    save_interval = 500
    clip_actions = 100.0
    experiment_name = "parallel_amp_flat"
    obs_groups = {"actor": ["policy"], "critic": ["critic"], "discriminator": ["amp"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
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
class AmpRoughPPORunnerCfg(AmpFlatPPORunnerCfg):
    experiment_name = "parallel_amp_rough"
