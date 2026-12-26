import gymnasium as gym
from aero_boarding import AirplaneEnv
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env.subproc_vec_env import SubprocVecEnv
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from stable_baselines3.common.callbacks import StopTrainingOnNoModelImprovement
import torch
import os

# Environment dimensions. Training and testing MUST use the same values,
# otherwise the saved policy's input/output sizes won't match on load.
NUM_OF_ROWS = 10
SEATS_PER_ROWS = 5


def get_device():
    """Pick the best available Torch device.

    On an Apple-silicon Mac this returns 'mps' (the M1/M2 GPU) when PyTorch
    was built with Metal support. Note: for a small MlpPolicy with many CPU
    vec-envs, 'cpu' is often *faster* than 'mps' because the bottleneck is
    env stepping, not the network. Set DEVICE = "cpu" below to compare.
    """
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


DEVICE = get_device()


def train():
    model_dir = "models"
    log_dir = "logs"
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    print(f"Training on device: {DEVICE}")

    env_kwargs = {"num_of_rows": NUM_OF_ROWS, "seats_per_rows": SEATS_PER_ROWS}
    env = make_vec_env(
        AirplaneEnv,
        n_envs=12,
        env_kwargs=env_kwargs,
        vec_env_cls=SubprocVecEnv,
    )

    model = MaskablePPO(
        policy="MlpPolicy",
        env=env,
        verbose=1,
        tensorboard_log=log_dir,
        device=DEVICE,
    )

    # Stop automatically once evaluation performance stops improving, so a run
    # ends on its own instead of training (almost) forever.
    stop_callback = StopTrainingOnNoModelImprovement(
        max_no_improvement_evals=10,
        min_evals=20,
        verbose=1,
    )

    eval_callback = MaskableEvalCallback(
        env,
        eval_freq=10_000,
        callback_after_eval=stop_callback,
        verbose=1,
        best_model_save_path=os.path.join(model_dir, "MaskablePPO"),
    )

    # Upper bound on training; the callback will usually stop earlier.
    model.learn(total_timesteps=5_000_000, callback=eval_callback)


def test_sb3(model_name, render=True):
    # Build the test env with the SAME dimensions used during training so the
    # saved policy's observation/action sizes match.
    env = gym.make(
        "aeroplane-boarding-v0",
        render_mode="human" if render else None,
        num_of_rows=NUM_OF_ROWS,
        seats_per_rows=SEATS_PER_ROWS,
    )

    # Load model
    model = MaskablePPO.load(f"models/{model_name}", env=env, device=DEVICE)

    rewards = 0
    # Run a test
    obs, _ = env.reset()
    terminated = False

    while True:
        action_masks = get_action_masks(env)
        action, _ = model.predict(observation=obs, deterministic=True, action_masks=action_masks)  # Turn on deterministic, so predict always returns the same behavior
        obs, reward, terminated, _, _ = env.step(action)
        rewards += reward

        if terminated:
            break

    print(f"Total rewards: {rewards}")


if __name__ == "__main__":
    # train()
    test_sb3(model_name='MaskablePPO/best_model.zip')   # render=True by default
