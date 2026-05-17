from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from env import (
    FULL_STAGE,
    LONG_RANGE_DIRECTION_BLUE_LEFT,
    LONG_RANGE_DIRECTION_BLUE_RIGHT,
    LONG_RANGE_DIRECTION_RANDOM,
    SHOOTING_SCENARIO_LONG_RANGE,
    SHOOTING_SCENARIO_MIXED,
    SHOOTING_STAGE,
    JumpTacticsDuelEnv,
)


@dataclass
class EvaluationStats:
    episodes: int
    win_rate: float
    draw_rate: float
    avg_return: float
    avg_turns: float
    avg_blue_hp: float
    avg_red_hp: float


def evaluate_model(
    model_path: Path,
    episodes: int,
    seed: int | None,
    deterministic: bool,
    opponent_policy: str,
    opponent_randomness: float,
    training_stage: str,
    shooting_scenario: str,
    long_range_ratio: float,
    long_range_direction: str,
    scripted_move_search_size: int | None = None,
    scripted_attack_search_size: int | None = None,
    freeze_attack_model: Path | None = None,
) -> EvaluationStats:
    env = JumpTacticsDuelEnv(
        opponent_policy=opponent_policy,
        opponent_randomness=opponent_randomness,
        training_stage=training_stage,
        shooting_scenario=shooting_scenario,
        long_range_ratio=long_range_ratio,
        long_range_direction=long_range_direction,
        scripted_move_search_size=scripted_move_search_size,
        scripted_attack_search_size=scripted_attack_search_size,
    )
    if freeze_attack_model is not None:
        frozen = PPO.load(str(freeze_attack_model), device="cpu")
        env.set_frozen_attack_model(frozen)
    model = PPO.load(model_path, device="cpu")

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
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(int(action))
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

    env.close()
    return EvaluationStats(
        episodes=episodes,
        win_rate=wins / episodes,
        draw_rate=draws / episodes,
        avg_return=float(np.mean(returns)),
        avg_turns=float(np.mean(turns)),
        avg_blue_hp=float(np.mean(blue_hp)),
        avg_red_hp=float(np.mean(red_hp)),
    )


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Evaluate a trained PPO model for Jump-Tactics Duel.")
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
    parser.add_argument("--episodes", type=int, default=100, help="Number of evaluation episodes.")
    parser.add_argument("--seed", type=int, default=1000, help="Evaluation seed.")
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Use stochastic policy actions instead of deterministic actions.",
    )
    parser.add_argument(
        "--opponent-policy",
        choices=["random", "scripted"],
        default="random",
        help="Opponent policy used during evaluation.",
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
        help="Evaluation stage.",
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
        "--scripted-move-search-size",
        type=int,
        default=None,
        metavar="N",
        help="Scripted 对手：移动段随机候选数（默认与 env 一致 30）。",
    )
    parser.add_argument(
        "--scripted-attack-search-size",
        type=int,
        default=None,
        metavar="N",
        help="Scripted 对手：射击段随机候选数（默认 30）。",
    )
    parser.add_argument(
        "--freeze-attack-model",
        type=Path,
        default=None,
        help="与训练一致：加载后红方射击由该 PPO 执行，蓝方射击不受影响。",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to save evaluation metrics as JSON.",
    )
    args = parser.parse_args()

    model_path = args.model_path
    output_json = args.output_json
    if args.run_dir is not None:
        model_path = args.run_dir / "models" / "ppo_jump_tactics_duel.zip"
        output_json = output_json or (args.run_dir / "evaluation.json")

    stats = evaluate_model(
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
        scripted_move_search_size=args.scripted_move_search_size,
        scripted_attack_search_size=args.scripted_attack_search_size,
        freeze_attack_model=args.freeze_attack_model,
    )

    print("Trained agent evaluation")
    print(f"Model: {model_path}")
    print(f"Opponent policy: {args.opponent_policy}")
    print(f"Opponent randomness: {args.opponent_randomness:.2f}")
    print(f"Training stage: {args.training_stage}")
    print(f"Shooting scenario: {args.shooting_scenario}")
    print(f"Long-range ratio: {args.long_range_ratio:.2f}")
    print(f"Long-range direction: {args.long_range_direction}")
    if args.freeze_attack_model is not None:
        print(f"Freeze attack model: {args.freeze_attack_model}")
    print(f"Episodes: {stats.episodes}")
    print(f"Win rate: {stats.win_rate:.3f}")
    print(f"Draw rate: {stats.draw_rate:.3f}")
    print(f"Average return: {stats.avg_return:.2f}")
    print(f"Average turns: {stats.avg_turns:.2f}")
    print(f"Average Blue HP: {stats.avg_blue_hp:.2f}")
    print(f"Average Red HP: {stats.avg_red_hp:.2f}")

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            **asdict(stats),
            "model_path": str(model_path),
            "seed": args.seed,
            "deterministic": not args.stochastic,
            "opponent_policy": args.opponent_policy,
            "opponent_randomness": args.opponent_randomness,
            "training_stage": args.training_stage,
            "shooting_scenario": args.shooting_scenario,
            "long_range_ratio": args.long_range_ratio,
            "long_range_direction": args.long_range_direction,
            "scripted_move_search_size": args.scripted_move_search_size,
            "scripted_attack_search_size": args.scripted_attack_search_size,
            "freeze_attack_model": str(args.freeze_attack_model) if args.freeze_attack_model else None,
        }
        with output_json.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, ensure_ascii=False)
        print(f"Saved evaluation JSON: {output_json}")


if __name__ == "__main__":
    main()
