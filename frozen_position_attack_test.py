"""
锁定蓝/红坐标后，仅测试「红方射击」是否为真 Uniform(60)。

与 sample_random_red_attack 的 MC 场景一致（蓝随机跳一步、红 scripted 移动 30），
但分别用 search(cap=1) 与 uniform 选 action，并对比完整对局里抽样到的站位。

    python frozen_position_attack_test.py --samples 5000 --seed 0
"""

from __future__ import annotations

import argparse
import copy

import numpy as np

from env import (
    FULL_STAGE,
    LONG_RANGE_DIRECTION_RANDOM,
    SHOOTING_SCENARIO_MIXED,
    JumpTacticsDuelEnv,
    PlayerState,
)


def lock_players(env: JumpTacticsDuelEnv, blue: PlayerState, red: PlayerState) -> None:
    env.players[0] = copy.deepcopy(blue)
    env.players[1] = copy.deepcopy(red)


def rate_shots(env: JumpTacticsDuelEnv, blue: PlayerState, red: PlayerState, n: int, pick: str) -> dict:
    damages = []
    directs = []
    for _ in range(n):
        lock_players(env, blue, red)
        if pick == "uniform":
            aid = int(env.np_random.integers(60))
        else:
            aid = env._scripted_attack_action(1)
        res = env._execute_attack_action(1, aid)
        damages.append(int(res.get("damage", 0)))
        directs.append(bool(res.get("direct_hit", False)))
    arr = np.array(damages)
    return {
        "pick": pick,
        "p_hit": float(np.mean(arr > 0)),
        "p_direct": float(np.mean(directs)),
        "mean_dmg": float(arr.mean()),
    }


def mc_positions(env: JumpTacticsDuelEnv, seed: int) -> tuple[PlayerState, PlayerState]:
    """与 sample_random_red_attack 第三段相同：蓝随机移动、红 scripted 移动 30。"""
    env.reset(seed=seed)
    spawn_blue = copy.deepcopy(env.players[0])
    spawn_red = copy.deepcopy(env.players[1])
    env.players[0] = spawn_blue
    env.players[1] = spawn_red
    mb = int(env.np_random.integers(60))
    env._execute_move_action(0, mb)
    rm = env._scripted_move_action(1)
    env._execute_move_action(1, rm)
    return copy.deepcopy(env.players[0]), copy.deepcopy(env.players[1])


def snapshot_red_before_attack_after_ppo_blue_turn(
    env: JumpTacticsDuelEnv, model, seed: int
) -> tuple[PlayerState, PlayerState]:
    """蓝方走完移动+攻击后，红方 scripted 移动结束、尚未射击时的站位（与对局一致）。"""
    obs, _ = env.reset(seed=seed)
    # 蓝方移动
    move_a, _ = model.predict(obs, deterministic=True)
    obs, _, _, _, _ = env.step(int(move_a))
    # 蓝方攻击（不触发红方回合）
    atk_a, _ = model.predict(obs, deterministic=True)
    env._execute_attack_action(0, int(atk_a))
    # 红方仅移动
    rm = env._scripted_move_action(1)
    env._execute_move_action(1, rm)
    return copy.deepcopy(env.players[0]), copy.deepcopy(env.players[1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-dir", type=str, default="runs/ppo_from1m_vs_scripted_frozen_v2")
    args = parser.parse_args()

    env_mc = JumpTacticsDuelEnv(
        opponent_policy="scripted",
        scripted_move_search_size=30,
        scripted_attack_search_size=1,
        scripted_red_attack_pick="search",
    )
    blue_mc, red_mc = mc_positions(env_mc, args.seed)
    r_search = rate_shots(env_mc, blue_mc, red_mc, args.samples, "search")
    env_uni = JumpTacticsDuelEnv(
        opponent_policy="scripted",
        scripted_move_search_size=30,
        scripted_attack_search_size=1,
        scripted_red_attack_pick="uniform",
    )
    env_uni.reset(seed=args.seed + 1)
    r_uniform = rate_shots(env_uni, blue_mc, red_mc, args.samples, "uniform")

    print("=== Locked positions (MC layout: blue random move, red scripted move 30) ===")
    print(f"blue=({blue_mc.x:.0f},{blue_mc.y:.0f}) red=({red_mc.x:.0f},{red_mc.y:.0f}) dist={np.hypot(red_mc.x-blue_mc.x,red_mc.y-blue_mc.y):.0f}")
    print(f"[search]   P(hit)={r_search['p_hit']:.3f}  P(direct)={r_search['p_direct']:.3f}  E[dmg]={r_search['mean_dmg']:.2f}")
    print(f"[uniform]  P(hit)={r_uniform['p_hit']:.3f}  P(direct)={r_uniform['p_direct']:.3f}  E[dmg]={r_uniform['mean_dmg']:.2f}")
    print()

    from pathlib import Path
    from stable_baselines3 import PPO

    model_path = Path(args.run_dir) / "models" / "ppo_jump_tactics_duel.zip"
    env_game = JumpTacticsDuelEnv(
        opponent_policy="scripted",
        scripted_move_search_size=30,
        scripted_attack_search_size=1,
        scripted_red_attack_pick="search",
    )
    model = PPO.load(model_path, device="cpu")
    blue_g, red_g = snapshot_red_before_attack_after_ppo_blue_turn(env_game, model, args.seed)
    r_game = rate_shots(env_game, blue_g, red_g, args.samples, "search")
    print("=== Locked positions (PPO blue full turn, red scripted move done, BEFORE red shot) ===")
    print(f"blue=({blue_g.x:.0f},{blue_g.y:.0f}) red=({red_g.x:.0f},{red_g.y:.0f}) dist={np.hypot(red_g.x-blue_g.x,red_g.y-blue_g.y):.0f}")
    print(f"[search]   P(hit)={r_game['p_hit']:.3f}  P(direct)={r_game['p_direct']:.3f}  E[dmg]={r_game['mean_dmg']:.2f}")
    print()
    print("若此处命中率仍远低于完整对局 audit 的 ~61%，说明高命中来自对局 step 里红方射击路径与孤立测试不一致。")


if __name__ == "__main__":
    main()
