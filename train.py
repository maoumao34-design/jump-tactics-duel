from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from env import (
    AOE_RADIUS,
    ATTACK_STEP_PENALTY,
    ATTACK_ANGLES,
    ATTACK_CHARGES,
    BLUE_SELF_DAMAGE_ATTACK_WEIGHT,
    BLUE_SELF_DAMAGE_MOVE_CREDIT_WEIGHT,
    BLUE_NO_DAMAGE_PENALTY,
    BLUE_OUT_OF_BOUNDS_OR_EXPIRED_PENALTY,
    BLUE_TERRAIN_MISS_PENALTY,
    DAMAGE_REWARD_SCALE,
    LONG_RANGE_DIRECTION_BLUE_LEFT,
    LONG_RANGE_DIRECTION_BLUE_RIGHT,
    LONG_RANGE_DIRECTION_RANDOM,
    LOSS_BASE_PENALTY,
    LOSS_OPPONENT_HP_PENALTY_SCALE,
    MOVE_ANGLES,
    MOVE_CHARGES,
    MISS_MAX_DISTANCE,
    NEAR_MISS_RADIUS,
    NEAR_MISS_REWARD_SCALE,
    NUM_ATTACK_ACTIONS,
    NUM_FULL_ACTIONS,
    NUM_MOVE_ACTIONS,
    SELF_DAMAGE_SCALE,
    FULL_STAGE,
    SHOOTING_STAGE,
    SHOOTING_SCENARIO_LONG_RANGE,
    SHOOTING_SCENARIO_MIXED,
    WIN_BASE_REWARD,
    WIN_HP_REWARD_SCALE,
    JumpTacticsDuelEnv,
)


class RewardHistoryCallback(BaseCallback):
    def __init__(self, log_path: Path, verbose: int = 0):
        super().__init__(verbose)
        self.log_path = log_path
        self.episode_rewards: list[float] = []
        self.current_rewards: list[float] = []

    def _on_training_start(self) -> None:
        self.current_rewards = [0.0 for _ in range(self.training_env.num_envs)]
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def _on_step(self) -> bool:
        rewards = self.locals["rewards"]
        dones = self.locals["dones"]

        for idx, reward in enumerate(rewards):
            self.current_rewards[idx] += float(reward)
            if dones[idx]:
                self.episode_rewards.append(self.current_rewards[idx])
                self.current_rewards[idx] = 0.0

        if self.n_calls % 1000 == 0 and self.episode_rewards:
            np.save(self.log_path, np.array(self.episode_rewards, dtype=np.float32))
        return True

    def _on_training_end(self) -> None:
        np.save(self.log_path, np.array(self.episode_rewards, dtype=np.float32))


class CheckpointEvalCallback(BaseCallback):
    """定期保存 checkpoint 并对 scripted 对手评估胜率。"""

    def __init__(
        self,
        checkpoint_dir: Path,
        interval: int,
        eval_episodes: int,
        frozen_attack_model=None,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.checkpoint_dir = checkpoint_dir
        self.interval = interval
        self.eval_episodes = eval_episodes
        self.frozen_attack_model = frozen_attack_model
        self.results: list[dict] = []

    def _on_training_start(self) -> None:
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def _on_step(self) -> bool:
        if self.num_timesteps % self.interval == 0:
            self._save_and_eval()
        return True

    def _on_training_end(self) -> None:
        if self.results:
            results_path = self.checkpoint_dir / "eval_results.json"
            import json
            with results_path.open("w", encoding="utf-8") as f:
                json.dump(self.results, f, indent=2)

    def _save_and_eval(self) -> None:
        step_label = f"step_{self.num_timesteps}"
        ckpt_path = self.checkpoint_dir / f"{step_label}.zip"
        self.model.save(ckpt_path)

        eval_env = JumpTacticsDuelEnv(
            opponent_policy="scripted",
            opponent_randomness=0.0,
            training_stage=FULL_STAGE,
        )
        if self.frozen_attack_model is not None:
            eval_env.set_frozen_attack_model(self.frozen_attack_model)

        wins, draws, total_return = 0, 0, 0.0
        for ep in range(self.eval_episodes):
            obs, _ = eval_env.reset(seed=10000 + ep)
            done = False
            ep_return = 0.0
            info = {}
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = eval_env.step(int(action))
                ep_return += reward
                done = terminated or truncated
            winner = info.get("winner")
            if winner == "blue":
                wins += 1
            elif winner == "draw":
                draws += 1
            total_return += ep_return
        eval_env.close()

        win_rate = wins / self.eval_episodes
        avg_return = total_return / self.eval_episodes
        result = {
            "timestep": self.num_timesteps,
            "checkpoint": str(ckpt_path),
            "win_rate": win_rate,
            "draw_rate": draws / self.eval_episodes,
            "avg_return": avg_return,
        }
        self.results.append(result)
        print(f"  [Checkpoint {step_label}] vs scripted: win={win_rate:.0%}, avg_return={avg_return:.1f}")


class EntropyAnnealingCallback(BaseCallback):
    """在训练过程中线性衰减 ent_coef：从 start 到 end，经过 anneal_steps 步后保持 end。"""

    def __init__(self, ent_coef_start: float, ent_coef_end: float, anneal_steps: int, verbose: int = 0):
        super().__init__(verbose)
        self.ent_coef_start = ent_coef_start
        self.ent_coef_end = ent_coef_end
        self.anneal_steps = anneal_steps

    def _on_step(self) -> bool:
        if self.num_timesteps < self.anneal_steps:
            fraction = self.num_timesteps / self.anneal_steps
            new_ent_coef = self.ent_coef_start + (self.ent_coef_end - self.ent_coef_start) * fraction
        else:
            new_ent_coef = self.ent_coef_end
        self.model.ent_coef = new_ent_coef
        return True


def make_env(
    opponent_policy: str,
    opponent_randomness: float,
    training_stage: str,
    shooting_scenario: str,
    long_range_ratio: float,
    long_range_direction: str,
) -> Monitor:
    return Monitor(
        JumpTacticsDuelEnv(
            opponent_policy=opponent_policy,
            opponent_randomness=opponent_randomness,
            training_stage=training_stage,
            shooting_scenario=shooting_scenario,
            long_range_ratio=long_range_ratio,
            long_range_direction=long_range_direction,
        )
    )


def build_run_id(total_timesteps: int, seed: int) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    steps_label = f"{total_timesteps // 1000}k" if total_timesteps >= 1000 else str(total_timesteps)
    return f"ppo_{timestamp}_{steps_label}_seed{seed}"


def save_config(
    run_dir: Path,
    total_timesteps: int,
    seed: int,
    use_tensorboard: bool,
    opponent_policy: str,
    opponent_randomness: float,
    training_stage: str,
    shooting_scenario: str,
    long_range_ratio: float,
    long_range_direction: str,
    load_model: Path | None,
    model_kwargs: dict,
) -> None:
    config = {
        "run_dir": str(run_dir),
        "algorithm": "PPO",
        "policy": "MlpPolicy",
        "total_timesteps_requested": total_timesteps,
        "seed": seed,
        "device": "cpu",
        "opponent_policy": opponent_policy,
        "opponent_randomness": opponent_randomness,
        "training_stage": training_stage,
        "shooting_scenario": shooting_scenario,
        "long_range_ratio": long_range_ratio,
        "long_range_direction": long_range_direction,
        "load_model": str(load_model) if load_model is not None else None,
        "observation_space": {
            "type": "Box",
            "shape": [13],
            "features": [
                "blue_x / WIDTH",
                "blue_y / HEIGHT",
                "red_x / WIDTH",
                "red_y / HEIGHT",
                "blue_hp / MAX_HP",
                "red_hp / MAX_HP",
                "(red_x - blue_x) / WIDTH",
                "(red_y - blue_y) / HEIGHT",
                "distance(blue, red) / WIDTH",
                "sin(relative_angle)",
                "cos(relative_angle)",
                "turn_count / MAX_TURNS",
                "phase_flag (-1 move, +1 attack)",
            ],
        },
        "action_space": {
            "type": "Discrete",
            "n": NUM_ATTACK_ACTIONS,
            "design": "phase-based; move phase maps action modulo move action count, attack phase maps action to attack angle and charge",
            "move_action_count": NUM_MOVE_ACTIONS,
            "attack_action_count": NUM_ATTACK_ACTIONS,
            "red_full_action_count": NUM_FULL_ACTIONS,
            "red_opponent_design": "internal phase-based v2; Red chooses from all move actions, then all attack actions from the post-move position",
            "move_angles": np.degrees(MOVE_ANGLES).round(2).tolist(),
            "move_charges": MOVE_CHARGES.tolist(),
            "attack_angles": np.degrees(ATTACK_ANGLES).round(2).tolist(),
            "attack_charges": ATTACK_CHARGES.tolist(),
        },
        "reward_design": {
            "step_penalty": ATTACK_STEP_PENALTY,
            "move_phase_reward": 0.0,
            "blue_damage_reward": f"+{DAMAGE_REWARD_SCALE} per damage dealt",
            "blue_self_damage_attack_penalty": f"-{BLUE_SELF_DAMAGE_ATTACK_WEIGHT} per self damage",
            "blue_self_damage_move_credit_penalty": f"-{BLUE_SELF_DAMAGE_MOVE_CREDIT_WEIGHT} per self damage",
            "red_damage_penalty": "-1.0 per damage received",
            "red_self_damage_bonus": "+1.0 per red self damage",
            "reward_credit_assignment": "blue hit/miss quality is attack_reward; blue self-damage and red counterattack damage/miss are move_credit_reward",
            "self_damage_scale": SELF_DAMAGE_SCALE,
            "blue_no_damage_penalty": f"distance-shaped from 0 to {BLUE_NO_DAMAGE_PENALTY} by miss distance",
            "blue_no_damage_max_penalty": BLUE_NO_DAMAGE_PENALTY,
            "blue_no_damage_max_penalty_distance": MISS_MAX_DISTANCE,
            "blue_miss_distance": "explosion/final projectile point distance to red; near-miss still uses min trajectory distance",
            "blue_out_of_bounds_or_expired_penalty": BLUE_OUT_OF_BOUNDS_OR_EXPIRED_PENALTY,
            "blue_terrain_miss_penalty": BLUE_TERRAIN_MISS_PENALTY,
            "near_miss_radius": NEAR_MISS_RADIUS,
            "near_miss_radius_formula": f"{AOE_RADIUS} * 3.0",
            "blue_near_miss_reward": f"up to +{NEAR_MISS_REWARD_SCALE} when missed projectile passes near red",
            "red_out_of_bounds_or_expired_bonus": 1.0,
            "red_terrain_miss_bonus": 0.5,
            "blue_win_reward": f"{WIN_BASE_REWARD} + blue_hp * {WIN_HP_REWARD_SCALE}",
            "blue_loss_penalty": f"{LOSS_BASE_PENALTY} - red_hp * {LOSS_OPPONENT_HP_PENALTY_SCALE}",
            "timeout_hp_diff_bonus": "clip((blue_hp - red_hp) / 10, -10, 10)",
        },
        "ppo_parameters": model_kwargs,
        "tensorboard_enabled": use_tensorboard,
    }
    with (run_dir / "config.json").open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=2, ensure_ascii=False)


def train(
    total_timesteps: int,
    seed: int,
    runs_dir: Path,
    run_id: str | None,
    use_tensorboard: bool,
    opponent_policy: str,
    opponent_randomness: float,
    training_stage: str,
    shooting_scenario: str,
    long_range_ratio: float,
    long_range_direction: str,
    load_model: Path | None,
    freeze_attack_model: Path | None,
    checkpoint_interval: int,
    eval_episodes: int,
    learning_rate: float,
    ent_coef: float,
    ent_coef_start: float | None,
    ent_coef_end: float,
    ent_coef_anneal_steps: int | None,
) -> Path:
    run_dir = runs_dir / (run_id or build_run_id(total_timesteps, seed))
    run_dir.mkdir(parents=True, exist_ok=False)
    models_dir = run_dir / "models"
    logs_dir = run_dir / "logs"
    models_dir.mkdir(exist_ok=True)
    logs_dir.mkdir(exist_ok=True)

    use_annealing = ent_coef_start is not None
    if use_annealing:
        initial_ent_coef = ent_coef_start
        if ent_coef_anneal_steps is None:
            ent_coef_anneal_steps = total_timesteps // 2
        print(f"Entropy annealing: {ent_coef_start} -> {ent_coef_end} over {ent_coef_anneal_steps} steps")
    else:
        initial_ent_coef = ent_coef

    env = make_env(
        opponent_policy,
        opponent_randomness,
        training_stage,
        shooting_scenario,
        long_range_ratio,
        long_range_direction,
    )
    model_kwargs = {
        "learning_rate": learning_rate,
        "n_steps": 2048,
        "batch_size": 256,
        "gamma": 0.99,
        "ent_coef": initial_ent_coef,
    }
    if use_annealing:
        model_kwargs["ent_coef_schedule"] = f"{ent_coef_start} -> {ent_coef_end} over {ent_coef_anneal_steps} steps"
    save_config(
        run_dir,
        total_timesteps,
        seed,
        use_tensorboard,
        opponent_policy,
        opponent_randomness,
        training_stage,
        shooting_scenario,
        long_range_ratio,
        long_range_direction,
        load_model,
        model_kwargs,
    )

    if load_model is not None:
        model = PPO.load(load_model, env=env, device="cpu")
        model.verbose = 1
        model.tensorboard_log = str(logs_dir / "tensorboard") if use_tensorboard else None
        print(f"Loaded base model from: {load_model}")
    else:
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            seed=seed,
            learning_rate=model_kwargs["learning_rate"],
            n_steps=model_kwargs["n_steps"],
            batch_size=model_kwargs["batch_size"],
            gamma=model_kwargs["gamma"],
            ent_coef=model_kwargs["ent_coef"],
            device="cpu",
            tensorboard_log=str(logs_dir / "tensorboard") if use_tensorboard else None,
        )

    if opponent_policy == "selfplay":
        env.unwrapped.set_opponent_model(model)
        print("Self-play enabled: Red uses the current training model.")

    if freeze_attack_model is not None:
        frozen_model = PPO.load(freeze_attack_model, device="cpu")
        env.unwrapped.set_frozen_attack_model(frozen_model)
        print(f"Frozen attack model loaded: {freeze_attack_model}")
        print("PPO only controls movement; attacks handled by frozen model for both Blue and Red.")

    callbacks = [RewardHistoryCallback(logs_dir / "ppo_episode_rewards.npy")]
    if use_annealing:
        callbacks.append(EntropyAnnealingCallback(ent_coef_start, ent_coef_end, ent_coef_anneal_steps))
    if checkpoint_interval > 0:
        frozen_for_eval = frozen_model if freeze_attack_model is not None else None
        callbacks.append(CheckpointEvalCallback(
            checkpoint_dir=run_dir / "checkpoints",
            interval=checkpoint_interval,
            eval_episodes=eval_episodes,
            frozen_attack_model=frozen_for_eval,
        ))
    model.learn(total_timesteps=total_timesteps, callback=callbacks)
    model.save(models_dir / "ppo_jump_tactics_duel")
    env.close()

    print(f"Run directory: {run_dir}")
    print(f"Saved model to: {models_dir / 'ppo_jump_tactics_duel.zip'}")
    print(f"Saved reward history to: {logs_dir / 'ppo_episode_rewards.npy'}")
    print(f"Saved config to: {run_dir / 'config.json'}")
    return run_dir


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Train PPO on Jump-Tactics Duel.")
    parser.add_argument("--timesteps", type=int, default=100_000, help="Total PPO training timesteps.")
    parser.add_argument("--seed", type=int, default=0, help="Training random seed.")
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=project_dir / "runs",
        help="Root directory for experiment runs.",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Optional run id. If omitted, a timestamped id is generated.",
    )
    parser.add_argument(
        "--tensorboard",
        action="store_true",
        help="Enable TensorBoard logging. Requires the tensorboard package.",
    )
    parser.add_argument(
        "--opponent-policy",
        choices=["random", "scripted", "selfplay"],
        default="random",
        help="Opponent policy used during training. 'selfplay' uses the current model as Red.",
    )
    parser.add_argument(
        "--opponent-randomness",
        type=float,
        default=0.0,
        help="Probability that scripted opponent uses a random action. 0.3 means 70%% scripted + 30%% random.",
    )
    parser.add_argument(
        "--training-stage",
        choices=[FULL_STAGE, SHOOTING_STAGE],
        default=FULL_STAGE,
        help="Training stage. 'shooting' starts each episode at attack phase with randomized positions.",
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
        "--load-model",
        type=Path,
        default=None,
        help="Optional PPO model path to continue training from.",
    )
    parser.add_argument(
        "--freeze-attack-model",
        type=Path,
        default=None,
        help="Frozen shooting model path. When set, PPO only controls movement; attacks are handled by this model.",
    )
    parser.add_argument("--checkpoint-interval", type=int, default=100_000, help="Save checkpoint and evaluate every N steps. 0 to disable.")
    parser.add_argument("--eval-episodes", type=int, default=50, help="Episodes per checkpoint evaluation vs scripted.")
    parser.add_argument("--learning-rate", type=float, default=3e-4, help="PPO learning rate.")
    parser.add_argument("--ent-coef", type=float, default=0.02, help="PPO entropy coefficient (fixed). Ignored when --ent-coef-start is set.")
    parser.add_argument("--ent-coef-start", type=float, default=None, help="Entropy annealing start value. Enables linear decay from start to end.")
    parser.add_argument("--ent-coef-end", type=float, default=0.05, help="Entropy annealing end value (default 0.05).")
    parser.add_argument("--ent-coef-anneal-steps", type=int, default=None, help="Steps over which to anneal ent_coef. Defaults to half of --timesteps.")
    args = parser.parse_args()

    os.environ.setdefault("PYTHONHASHSEED", str(args.seed))
    train(
        args.timesteps,
        args.seed,
        args.runs_dir,
        args.run_id,
        args.tensorboard,
        args.opponent_policy,
        args.opponent_randomness,
        args.training_stage,
        args.shooting_scenario,
        args.long_range_ratio,
        args.long_range_direction,
        args.load_model,
        args.freeze_attack_model,
        args.checkpoint_interval,
        args.eval_episodes,
        args.learning_rate,
        args.ent_coef,
        args.ent_coef_start,
        args.ent_coef_end,
        args.ent_coef_anneal_steps,
    )


if __name__ == "__main__":
    main()
