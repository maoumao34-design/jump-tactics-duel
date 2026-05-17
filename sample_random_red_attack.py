"""
Monte Carlo: red samples one Uniform(60) attack id; report damage / direct_hit rates.

    python sample_random_red_attack.py --samples 8000 --seed 0 --stage all

- spawn_only: default spawn, no moves (random shot almost never damages).
- after_random_moves: both random move then red random shot (still very low).
- after_scripted_red_move: blue random move, red scripted move (30), red random shot.
  This isolates that "strength with attack_N=1" is mostly from scripted positioning.
"""
from __future__ import annotations

import argparse
import copy
from collections import Counter

import numpy as np

from env import JumpTacticsDuelEnv, FULL_STAGE, SHOOTING_SCENARIO_MIXED, LONG_RANGE_DIRECTION_RANDOM


def _summarize(title: str, damages: list[int], directs: list[bool], action_hits: Counter[int]) -> None:
    arr = np.array(damages, dtype=np.int32)
    n = len(arr)
    p_any = float(np.mean(arr > 0))
    p_ge_20 = float(np.mean(arr >= 20))
    p_direct = float(np.mean(directs))
    print(f"=== {title} ===")
    print(f"samples: {n}")
    print(f"P(damage > 0):        {p_any:.3f}")
    print(f"P(damage >= 20):      {p_ge_20:.3f}")
    print(f"P(direct_hit):        {p_direct:.3f}")
    print(f"E[damage]:            {float(arr.mean()):.2f}")
    print("damage buckets (0, 1-9, 10-19, 20-29, 30): ", end="")
    b0 = int(np.sum(arr == 0))
    b1 = int(np.sum((arr >= 1) & (arr < 10)))
    b2 = int(np.sum((arr >= 10) & (arr < 20)))
    b3 = int(np.sum((arr >= 20) & (arr < 30)))
    b4 = int(np.sum(arr >= 30))
    print(f"{b0}, {b1}, {b2}, {b3}, {b4}")
    uniq_hit_actions = sum(1 for c in action_hits.values() if c > 0)
    print(f"distinct attack ids that ever dealt damage in sample: {uniq_hit_actions} / 60")


def sample_at_fixed_players(env: JumpTacticsDuelEnv, blue, red, n: int) -> tuple[list[int], list[bool], Counter[int]]:
    damages: list[int] = []
    directs: list[bool] = []
    action_hits: Counter[int] = Counter()
    for _ in range(n):
        env.players[0] = copy.deepcopy(blue)
        env.players[1] = copy.deepcopy(red)
        aid = int(env.np_random.integers(60))
        res = env._execute_attack_action(1, aid)
        d = int(res.get("damage", 0))
        damages.append(d)
        directs.append(bool(res.get("direct_hit", False)))
        if d > 0:
            action_hits[aid] += 1
    return damages, directs, action_hits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0, help="环境 reset 与攻击抖动的随机种子起点")
    parser.add_argument(
        "--stage",
        choices=[
            "spawn_only",
            "after_random_moves",
            "after_scripted_red_move",
            "both",
            "all",
        ],
        default="all",
        help="both = spawn + random_moves; all = spawn + random_moves + scripted_red_move.",
    )
    args = parser.parse_args()

    env = JumpTacticsDuelEnv(
        opponent_policy="random",
        training_stage=FULL_STAGE,
        shooting_scenario=SHOOTING_SCENARIO_MIXED,
        long_range_ratio=0.0,
        long_range_direction=LONG_RANGE_DIRECTION_RANDOM,
    )
    env.reset(seed=args.seed)
    spawn_blue = copy.deepcopy(env.players[0])
    spawn_red = copy.deepcopy(env.players[1])

    show_spawn = args.stage in ("spawn_only", "both", "all")
    show_rand = args.stage in ("after_random_moves", "both", "all")
    show_scr = args.stage in ("after_scripted_red_move", "all")

    if show_spawn:
        d, dr, ah = sample_at_fixed_players(env, spawn_blue, spawn_red, args.samples)
        _summarize(
            "Fixed spawn (no move) | red attack id ~ Uniform(60) | one shot per sample",
            d,
            dr,
            ah,
        )
        print()

    if show_rand:
        d2: list[int] = []
        dr2: list[bool] = []
        ah2: Counter[int] = Counter()
        for _ in range(args.samples):
            env.players[0] = copy.deepcopy(spawn_blue)
            env.players[1] = copy.deepcopy(spawn_red)
            mb = int(env.np_random.integers(60))
            mr = int(env.np_random.integers(60))
            env._execute_move_action(0, mb)
            env._execute_move_action(1, mr)
            post_blue = copy.deepcopy(env.players[0])
            post_red = copy.deepcopy(env.players[1])
            env.players[0] = post_blue
            env.players[1] = post_red
            aid = int(env.np_random.integers(60))
            res = env._execute_attack_action(1, aid)
            di = int(res.get("damage", 0))
            d2.append(di)
            dr2.append(bool(res.get("direct_hit", False)))
            if di > 0:
                ah2[aid] += 1
        _summarize(
            "After random move (blue then red, each Uniform(60)) | red attack id ~ Uniform(60)",
            d2,
            dr2,
            ah2,
        )
        print()

    if show_scr:
        env_r = JumpTacticsDuelEnv(
            opponent_policy="scripted",
            opponent_randomness=0.0,
            training_stage=FULL_STAGE,
            shooting_scenario=SHOOTING_SCENARIO_MIXED,
            long_range_ratio=0.0,
            long_range_direction=LONG_RANGE_DIRECTION_RANDOM,
            scripted_move_search_size=30,
            scripted_attack_search_size=1,
        )
        env_r.reset(seed=args.seed)
        d3: list[int] = []
        dr3: list[bool] = []
        ah3: Counter[int] = Counter()
        for _ in range(args.samples):
            env_r.players[0] = copy.deepcopy(spawn_blue)
            env_r.players[1] = copy.deepcopy(spawn_red)
            mb = int(env_r.np_random.integers(60))
            env_r._execute_move_action(0, mb)
            rm = env_r._scripted_move_action(1)
            env_r._execute_move_action(1, rm)
            pb = copy.deepcopy(env_r.players[0])
            pr = copy.deepcopy(env_r.players[1])
            env_r.players[0] = pb
            env_r.players[1] = pr
            aid = int(env_r.np_random.integers(60))
            res = env_r._execute_attack_action(1, aid)
            di = int(res.get("damage", 0))
            d3.append(di)
            dr3.append(bool(res.get("direct_hit", False)))
            if di > 0:
                ah3[aid] += 1
        _summarize(
            "Blue random move + RED SCRIPTED move (30 candidates) + red attack Uniform(60)",
            d3,
            dr3,
            ah3,
        )
        print()

    print(
        "Takeaway: random single attack is weak at spawn and after random moves. "
        "If red still feels strong with attack_N=1 in full games, scripted MOVE is creating easy shots — "
        "not 'always rolling the one magic hit action'."
    )


if __name__ == "__main__":
    main()
