from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np

from env import JumpTacticsDuelEnv


@dataclass
class RandomAgentStats:
    episodes: int
    win_rate: float
    draw_rate: float
    avg_return: float
    avg_turns: float
    avg_blue_hp: float
    avg_red_hp: float


def run_random_agent(episodes: int, seed: int | None = 0) -> RandomAgentStats:
    env = JumpTacticsDuelEnv(opponent_policy="random")
    rng = np.random.default_rng(seed)

    returns = []
    turns = []
    blue_hp = []
    red_hp = []
    wins = 0
    draws = 0

    for episode_idx in range(episodes):
        obs, _ = env.reset(seed=None if seed is None else seed + episode_idx)
        done = False
        episode_return = 0.0
        info = {}

        while not done:
            action = int(rng.integers(env.action_space.n))
            obs, reward, terminated, truncated, info = env.step(action)
            episode_return += reward
            done = terminated or truncated

        winner = info.get("winner")
        if winner == "blue":
            wins += 1
        elif winner == "draw":
            draws += 1

        returns.append(episode_return)
        turns.append(info.get("turn", 0))
        blue_hp.append(info.get("blue_hp", 0))
        red_hp.append(info.get("red_hp", 0))

    return RandomAgentStats(
        episodes=episodes,
        win_rate=wins / episodes,
        draw_rate=draws / episodes,
        avg_return=float(np.mean(returns)),
        avg_turns=float(np.mean(turns)),
        avg_blue_hp=float(np.mean(blue_hp)),
        avg_red_hp=float(np.mean(red_hp)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a random baseline for Jump-Tactics Duel.")
    parser.add_argument("--episodes", type=int, default=100, help="Number of episodes to evaluate.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    args = parser.parse_args()

    stats = run_random_agent(args.episodes, args.seed)
    print("Random agent baseline")
    print(f"Episodes: {stats.episodes}")
    print(f"Win rate: {stats.win_rate:.3f}")
    print(f"Draw rate: {stats.draw_rate:.3f}")
    print(f"Average return: {stats.avg_return:.2f}")
    print(f"Average turns: {stats.avg_turns:.2f}")
    print(f"Average Blue HP: {stats.avg_blue_hp:.2f}")
    print(f"Average Red HP: {stats.avg_red_hp:.2f}")


if __name__ == "__main__":
    main()
