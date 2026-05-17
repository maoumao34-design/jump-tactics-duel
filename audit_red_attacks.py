"""
完整对局审计：统计红方每一炮的 attack_action、damage、direct_hit。

用于核对 watch_agent 设定（scripted 移动 + attack 搜索规模）下，
红方射击是否真为「Uniform(60) 随机 id」，以及命中率是否与孤立蒙特卡洛一致。

用法（与 PPO vs scripted、attack=1 对齐）：

    python audit_red_attacks.py --run-dir runs/ppo_from1m_vs_scripted_frozen_v2 \\
        --episodes 100 --scripted-move-search-size 30 --scripted-attack-search-size 1
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from env import (
    FULL_STAGE,
    LONG_RANGE_DIRECTION_RANDOM,
    SHOOTING_SCENARIO_MIXED,
    JumpTacticsDuelEnv,
)


@dataclass
class RedShotRecord:
    episode: int
    turn: int
    attack_action: int
    damage: int
    direct_hit: bool
    self_damage: int
    terrain_hit: bool
    miss_type: str | None


@dataclass
class AuditSummary:
    episodes: int
    total_red_shots: int
    p_damage_positive: float
    p_direct_hit: float
    p_damage_ge_20: float
    p_damage_eq_30: float
    mean_damage: float
    distinct_attack_ids_with_damage: int
    scripted_move_search_size: int
    scripted_attack_search_size: int
    scripted_red_attack_pick: str
    red_attack_scripted_search: bool
    freeze_attack_model: str | None


def _collect_red_shot(records: list[RedShotRecord], episode: int, turn: int, red: dict) -> None:
    if not red:
        return
    # 无弹道（跳过攻击等）不计入射击统计
    if not red.get("projectile_path"):
        return
    aid = red.get("attack_action")
    if aid is None:
        return
    records.append(
        RedShotRecord(
            episode=episode,
            turn=int(turn),
            attack_action=int(aid),
            damage=int(red.get("damage", 0)),
            direct_hit=bool(red.get("direct_hit", False)),
            self_damage=int(red.get("self_damage", 0)),
            terrain_hit=bool(red.get("terrain_hit", False)),
            miss_type=red.get("miss_type"),
        )
    )


def audit_full_games(
    model_path: Path,
    episodes: int,
    seed: int,
    deterministic: bool,
    scripted_move_search_size: int | None,
    scripted_attack_search_size: int | None,
    scripted_red_attack_pick: str,
    freeze_attack_model: Path | None,
    opponent_moves_first: bool,
) -> tuple[list[RedShotRecord], AuditSummary]:
    env = JumpTacticsDuelEnv(
        opponent_policy="scripted",
        opponent_randomness=0.0,
        training_stage=FULL_STAGE,
        shooting_scenario=SHOOTING_SCENARIO_MIXED,
        long_range_ratio=0.0,
        long_range_direction=LONG_RANGE_DIRECTION_RANDOM,
        opponent_moves_first=opponent_moves_first,
        scripted_move_search_size=scripted_move_search_size,
        scripted_attack_search_size=scripted_attack_search_size,
        scripted_red_attack_pick=scripted_red_attack_pick,
    )
    if freeze_attack_model is not None:
        frozen = PPO.load(str(freeze_attack_model), device="cpu")
        env.set_frozen_attack_model(frozen)

    model = PPO.load(str(model_path), device="cpu")
    records: list[RedShotRecord] = []

    for ep in range(episodes):
        obs, reset_info = env.reset(seed=seed + ep)
        if reset_info.get("opening_red_result"):
            _collect_red_shot(records, ep, 0, reset_info["opening_red_result"])

        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, _reward, terminated, truncated, info = env.step(int(action))
            if info.get("red_result"):
                _collect_red_shot(records, ep, int(info.get("turn", 0)), info["red_result"])
            done = terminated or truncated

    env.close()

    if not records:
        raise RuntimeError("未记录到任何红方射击（检查 opponent_policy / opening 设置）")

    damages = np.array([r.damage for r in records], dtype=np.int32)
    directs = np.array([r.direct_hit for r in records], dtype=bool)
    hit_ids = {r.attack_action for r in records if r.damage > 0}

    summary = AuditSummary(
        episodes=episodes,
        total_red_shots=len(records),
        p_damage_positive=float(np.mean(damages > 0)),
        p_direct_hit=float(np.mean(directs)),
        p_damage_ge_20=float(np.mean(damages >= 20)),
        p_damage_eq_30=float(np.mean(damages >= 30)),
        mean_damage=float(damages.mean()),
        distinct_attack_ids_with_damage=len(hit_ids),
        scripted_move_search_size=env._scripted_move_search_size,
        scripted_attack_search_size=env._scripted_attack_search_size,
        scripted_red_attack_pick=env._scripted_red_attack_pick,
        red_attack_scripted_search=env._frozen_attack_model is None,
        freeze_attack_model=str(freeze_attack_model) if freeze_attack_model else None,
    )
    return records, summary


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Audit red attack actions over full PPO vs scripted games.")
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--scripted-move-search-size", type=int, default=30)
    parser.add_argument("--scripted-attack-search-size", type=int, default=1)
    parser.add_argument(
        "--scripted-red-attack-pick",
        choices=["search", "uniform"],
        default="search",
        help="search=现有 _scripted_attack_action；uniform=直接 Uniform(60)，不经候选模拟选优。",
    )
    parser.add_argument(
        "--compare-pick-modes",
        action="store_true",
        help="同一 seed 下分别跑 search 与 uniform，对比命中率。",
    )
    parser.add_argument("--freeze-attack-model", type=Path, default=None)
    parser.add_argument("--opponent-moves-first", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--print-shots", action="store_true", help="打印每一炮明细（局数多时会很长）")
    args = parser.parse_args()

    if args.run_dir is not None:
        model_path = args.run_dir / "models" / "ppo_jump_tactics_duel.zip"
        output_json = args.output_json or (args.run_dir / "audit_red_attacks.json")
    elif args.model_path is not None:
        model_path = args.model_path
        output_json = args.output_json or (project_dir / "audit_red_attacks.json")
    else:
        parser.error("需要 --run-dir 或 --model-path")

    def run_one(pick: str) -> tuple[list[RedShotRecord], AuditSummary]:
        return audit_full_games(
            model_path=model_path,
            episodes=args.episodes,
            seed=args.seed,
            deterministic=not args.stochastic,
            scripted_move_search_size=args.scripted_move_search_size,
            scripted_attack_search_size=args.scripted_attack_search_size,
            scripted_red_attack_pick=pick,
            freeze_attack_model=args.freeze_attack_model,
            opponent_moves_first=args.opponent_moves_first,
        )

    if args.compare_pick_modes:
        print("=== Compare scripted red attack pick (same seeds, Blue=PPO full games) ===")
        print(f"Model: {model_path}")
        print(f"Episodes: {args.episodes} | move_search={args.scripted_move_search_size} | attack_search={args.scripted_attack_search_size}")
        print()
        for pick in ("search", "uniform"):
            _, s = run_one(pick)
            print(f"[{pick}] P(damage>0)={s.p_damage_positive:.3f}  P(direct)={s.p_direct_hit:.3f}  E[dmg]={s.mean_damage:.2f}  shots={s.total_red_shots}")
        print()
        print("若两者接近：射击段没有「隐形从 60 里择优」；若远高于孤立 MC，主因是完整对局里蓝方已先完成移动+攻击。")
        return

    records, summary = run_one(args.scripted_red_attack_pick)

    print("=== Red attack audit (full games, Blue=PPO) ===")
    print(f"Model: {model_path}")
    print(f"Episodes: {summary.episodes}")
    print(f"scripted move search: {summary.scripted_move_search_size}")
    print(f"scripted attack search: {summary.scripted_attack_search_size}")
    print(f"scripted red attack pick: {summary.scripted_red_attack_pick}")
    print(f"red attack scripted search: {summary.red_attack_scripted_search}")
    if summary.freeze_attack_model:
        print(f"freeze attack model: {summary.freeze_attack_model}")
    print(f"Total red shots logged: {summary.total_red_shots}")
    print(f"Shots per episode (avg): {summary.total_red_shots / summary.episodes:.2f}")
    print()
    print(f"P(damage > 0):     {summary.p_damage_positive:.3f}")
    print(f"P(direct_hit):     {summary.p_direct_hit:.3f}")
    print(f"P(damage >= 20):   {summary.p_damage_ge_20:.3f}")
    print(f"P(damage >= 30):   {summary.p_damage_eq_30:.3f}")
    print(f"E[damage]:         {summary.mean_damage:.2f}")
    print(f"Distinct attack ids that dealt damage: {summary.distinct_attack_ids_with_damage} / 60")

    id_counts = Counter(r.attack_action for r in records)
    top = id_counts.most_common(8)
    print()
    print("Most frequent attack_action ids (all shots):", top)

    if args.print_shots:
        print()
        for r in records:
            print(
                f"ep{r.episode} t{r.turn} aid={r.attack_action} dmg={r.damage} "
                f"direct={r.direct_hit} miss={r.miss_type}"
            )

    payload = {
        "summary": asdict(summary),
        "action_id_histogram": dict(sorted(id_counts.items())),
        "shots": [asdict(r) for r in records] if args.print_shots else None,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(
            {k: v for k, v in payload.items() if v is not None},
            f,
            indent=2,
            ensure_ascii=False,
        )
    print()
    print(f"Saved: {output_json}")


if __name__ == "__main__":
    main()
