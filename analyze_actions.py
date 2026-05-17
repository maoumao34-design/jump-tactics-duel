from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from env import (
    ATTACK_CHARGES,
    ATTACK_PHASE,
    FULL_STAGE,
    LONG_RANGE_DIRECTION_BLUE_LEFT,
    LONG_RANGE_DIRECTION_BLUE_RIGHT,
    LONG_RANGE_DIRECTION_RANDOM,
    MOVE_CHARGES,
    MOVE_PHASE,
    SHOOTING_SCENARIO_LONG_RANGE,
    SHOOTING_SCENARIO_MIXED,
    SHOOTING_STAGE,
    JumpTacticsDuelEnv,
)


def counter_to_dict(counter: Counter) -> dict[str, int]:
    return {str(key): int(value) for key, value in sorted(counter.items())}


def analyze_actions(
    model_path: Path,
    episodes: int,
    seed: int,
    deterministic: bool,
    opponent_policy: str,
    opponent_randomness: float,
    training_stage: str,
    shooting_scenario: str,
    long_range_ratio: float,
    long_range_direction: str,
) -> dict:
    env = JumpTacticsDuelEnv(
        opponent_policy=opponent_policy,
        opponent_randomness=opponent_randomness,
        training_stage=training_stage,
        shooting_scenario=shooting_scenario,
        long_range_ratio=long_range_ratio,
        long_range_direction=long_range_direction,
    )
    model = PPO.load(model_path, device="cpu")

    move_angle_counts: Counter = Counter()
    move_charge_counts: Counter = Counter()
    attack_angle_counts: Counter = Counter()
    attack_charge_counts: Counter = Counter()
    miss_type_counts: Counter = Counter()
    completed_phase_counts: Counter = Counter()
    damages = []
    self_damages = []
    returns = []

    for episode_idx in range(episodes):
        obs, _ = env.reset(seed=seed + episode_idx)
        done = False
        episode_return = 0.0

        while not done:
            phase = env.phase
            action, _ = model.predict(obs, deterministic=deterministic)
            action = int(action)

            if phase == MOVE_PHASE:
                move_angle, move_charge = env._decode_move_action(action)
                move_angle_counts[round(float(np.degrees(move_angle)), 2)] += 1
                move_charge_counts[round(float(move_charge), 2)] += 1
            elif phase == ATTACK_PHASE:
                attack_angle, attack_charge = env._decode_attack_action(action)
                attack_angle_counts[round(float(np.degrees(attack_angle)), 2)] += 1
                attack_charge_counts[round(float(attack_charge), 2)] += 1

            obs, reward, terminated, truncated, info = env.step(action)
            episode_return += reward
            completed_phase_counts[info.get("completed_phase", "unknown")] += 1

            blue_result = info.get("blue_result") or {}
            if blue_result:
                damages.append(blue_result.get("damage", 0))
                self_damages.append(blue_result.get("self_damage", 0))
                miss_type_counts[blue_result.get("miss_type", "unknown")] += 1

            done = terminated or truncated

        returns.append(episode_return)

    env.close()
    return {
        "model_path": str(model_path),
        "episodes": episodes,
        "deterministic": deterministic,
        "opponent_policy": opponent_policy,
        "opponent_randomness": opponent_randomness,
        "training_stage": training_stage,
        "shooting_scenario": shooting_scenario,
        "long_range_ratio": long_range_ratio,
        "long_range_direction": long_range_direction,
        "move_angle_counts": counter_to_dict(move_angle_counts),
        "move_charge_counts": counter_to_dict(move_charge_counts),
        "attack_angle_counts": counter_to_dict(attack_angle_counts),
        "attack_charge_counts": counter_to_dict(attack_charge_counts),
        "miss_type_counts": counter_to_dict(miss_type_counts),
        "completed_phase_counts": counter_to_dict(completed_phase_counts),
        "avg_damage": float(np.mean(damages)) if damages else 0.0,
        "avg_self_damage": float(np.mean(self_damages)) if self_damages else 0.0,
        "avg_return": float(np.mean(returns)) if returns else 0.0,
    }


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Analyze PPO action choices in Jump-Tactics Duel.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Run directory containing models/ppo_jump_tactics_duel.zip. Overrides --model-path.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=project_dir / "models" / "ppo_jump_tactics_duel.zip",
        help="Path to trained PPO model.",
    )
    parser.add_argument("--episodes", type=int, default=100, help="Number of episodes to analyze.")
    parser.add_argument("--seed", type=int, default=2000, help="Analysis seed.")
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Use stochastic policy actions instead of deterministic actions.",
    )
    parser.add_argument(
        "--opponent-policy",
        choices=["random", "scripted"],
        default="random",
        help="Opponent policy used during analysis.",
    )
    parser.add_argument(
        "--opponent-randomness",
        type=float,
        default=0.0,
        help="Probability that scripted opponent uses a random action.",
    )
    parser.add_argument(
        "--training-stage",
        choices=[FULL_STAGE, SHOOTING_STAGE],
        default=FULL_STAGE,
        help="Analysis stage.",
    )
    parser.add_argument(
        "--shooting-scenario",
        choices=[SHOOTING_SCENARIO_MIXED, SHOOTING_SCENARIO_LONG_RANGE],
        default=SHOOTING_SCENARIO_MIXED,
        help="Position sampling scenario for shooting stage.",
    )
    parser.add_argument(
        "--long-range-ratio",
        type=float,
        default=0.0,
        help="When shooting scenario is mixed, probability of using long-range spawn for an episode.",
    )
    parser.add_argument(
        "--long-range-direction",
        choices=[LONG_RANGE_DIRECTION_RANDOM, LONG_RANGE_DIRECTION_BLUE_LEFT, LONG_RANGE_DIRECTION_BLUE_RIGHT],
        default=LONG_RANGE_DIRECTION_RANDOM,
        help="Direction control for long-range shooting spawns.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to save action analysis as JSON.",
    )
    args = parser.parse_args()

    model_path = args.model_path
    output_json = args.output_json
    if args.run_dir is not None:
        model_path = args.run_dir / "models" / "ppo_jump_tactics_duel.zip"
        output_json = output_json or (args.run_dir / "action_analysis.json")

    result = analyze_actions(
        model_path=model_path,
        episodes=args.episodes,
        seed=args.seed,
        deterministic=not args.stochastic,
        opponent_policy=args.opponent_policy,
        opponent_randomness=args.opponent_randomness,
        training_stage=args.training_stage,
        shooting_scenario=args.shooting_scenario,
        long_range_ratio=args.long_range_ratio,
        long_range_direction=args.long_range_direction,
    )

    print("Action analysis")
    print(f"Model: {result['model_path']}")
    print(f"Episodes: {result['episodes']}")
    print(f"Opponent policy: {result['opponent_policy']}")
    print(f"Opponent randomness: {result['opponent_randomness']:.2f}")
    print(f"Training stage: {result['training_stage']}")
    print(f"Shooting scenario: {result['shooting_scenario']}")
    print(f"Long-range ratio: {result['long_range_ratio']:.2f}")
    print(f"Long-range direction: {result['long_range_direction']}")
    print(f"Average return: {result['avg_return']:.2f}")
    print(f"Average damage: {result['avg_damage']:.2f}")
    print(f"Average self damage: {result['avg_self_damage']:.2f}")
    print(f"Move angles: {result['move_angle_counts']}")
    print(f"Move charges: {result['move_charge_counts']}")
    print(f"Attack angles: {result['attack_angle_counts']}")
    print(f"Attack charges: {result['attack_charge_counts']}")
    print(f"Miss types: {result['miss_type_counts']}")

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with output_json.open("w", encoding="utf-8") as file:
            json.dump(result, file, indent=2, ensure_ascii=False)
        print(f"Saved action analysis to: {output_json}")


if __name__ == "__main__":
    main()
