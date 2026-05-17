from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) < window:
        return values
    kernel = np.ones(window, dtype=np.float32) / window
    return np.convolve(values, kernel, mode="valid")


def plot_training_curve(reward_path: Path, output_path: Path, smooth_window: int) -> None:
    rewards = np.load(reward_path)
    if rewards.size == 0:
        raise ValueError(f"No episode rewards found in {reward_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    episodes = np.arange(1, len(rewards) + 1)
    plt.figure(figsize=(10, 5))
    plt.plot(episodes, rewards, alpha=0.3, label="Episode return")

    smoothed = moving_average(rewards, smooth_window)
    if len(smoothed) != len(rewards):
        smooth_episodes = np.arange(smooth_window, len(rewards) + 1)
    else:
        smooth_episodes = episodes
    plt.plot(smooth_episodes, smoothed, linewidth=2, label=f"Moving average ({smooth_window})")

    plt.xlabel("Episode")
    plt.ylabel("Episode return")
    plt.title("Jump-Tactics Duel PPO Training Curve")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()

    print(f"Loaded rewards: {reward_path}")
    print(f"Episodes: {len(rewards)}")
    print(f"Mean return: {np.mean(rewards):.2f}")
    print(f"Last 20 mean return: {np.mean(rewards[-20:]):.2f}")
    print(f"Saved figure: {output_path}")


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Plot PPO training rewards for Jump-Tactics Duel.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Run directory containing logs/ppo_episode_rewards.npy. Overrides default paths.",
    )
    parser.add_argument(
        "--reward-path",
        type=Path,
        default=project_dir / "logs" / "ppo_episode_rewards.npy",
        help="Path to saved episode rewards .npy file.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=project_dir / "figures" / "training_curve.png",
        help="Output figure path.",
    )
    parser.add_argument("--smooth-window", type=int, default=20, help="Moving average window.")
    args = parser.parse_args()

    reward_path = args.reward_path
    output_path = args.output_path
    if args.run_dir is not None:
        reward_path = args.run_dir / "logs" / "ppo_episode_rewards.npy"
        output_path = args.run_dir / "figures" / "training_curve.png"

    plot_training_curve(reward_path, output_path, args.smooth_window)


if __name__ == "__main__":
    main()
