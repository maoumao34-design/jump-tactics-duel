"""
人类（红方）与训练好的蓝方 PPO + 冻结射击模型对战。

与 game.py 一致：红方每回合分两段——
1）第1段移动：鼠标瞄准，按住空格蓄力，松开 → 立即执行并播放跳跃；
2）第2段射击：在新位置再瞄准，按住空格蓄力，松开 → 发射。

蓄力达到上限视为过载：移动过载则原地进入射击段；射击过载则放弃发射并轮到蓝方。
默认出生：蓝在左、你在右；加 --swap-sides 则你在左。

实验定稿（见 README「人机对战实验定稿」与 EXPERIMENT_RECORD.md）：
- 蓝方主模型：runs/ppo_from1m_vs_scripted_frozen_v2（或 checkpoints/step_1000000.zip）
- 冻结射击：runs/ppo_4m_shooting_60actions_anneal_mixed50_long50_v1/models/ppo_jump_tactics_duel.zip
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pygame
from stable_baselines3 import PPO

from env import (
    ATTACK_CHARGES,
    ATTACK_ANGLES,
    FULL_STAGE,
    MAX_HP,
    MOVE_CHARGES,
    MOVE_ANGLES,
    NUM_ATTACK_ACTIONS,
    NUM_MOVE_ACTIONS,
    SHOOTING_SCENARIO_MIXED,
    WIDTH,
    HEIGHT,
    JumpTacticsDuelEnv,
)
from watch_agent import (
    AgentViewer,
    ATTACK_TRAIL,
    BG_COLOR,
    BLUE_COLOR,
    MAX_TURNS,
    MOVE_TRAIL,
    MUTED_TEXT,
    PROJECTILE_RED,
    RED_COLOR,
    TEXT_COLOR,
)

MAX_CHARGE_TIME = 1.6


def nearest_move_action(angle: float, charge_ratio: float) -> int:
    cr = float(np.clip(max(charge_ratio, 0.05), 0.05, 1.0))
    best = 0
    best_d = float("inf")
    for aid in range(NUM_MOVE_ACTIONS):
        a_idx = aid // len(MOVE_CHARGES)
        c_idx = aid % len(MOVE_CHARGES)
        ca = float(MOVE_ANGLES[a_idx])
        cc = float(MOVE_CHARGES[c_idx])
        d = (angle - ca) ** 2 + (cr - cc) ** 2
        if d < best_d:
            best_d = d
            best = aid
    return best


def nearest_attack_action(angle: float, charge_ratio: float) -> int:
    cr = float(np.clip(max(charge_ratio, 0.05), 0.05, 1.0))
    best = 0
    best_d = float("inf")
    for aid in range(NUM_ATTACK_ACTIONS):
        a_idx = aid // len(ATTACK_CHARGES)
        c_idx = aid % len(ATTACK_CHARGES)
        ca = float(ATTACK_ANGLES[a_idx])
        cc = float(ATTACK_CHARGES[c_idx])
        d = (angle - ca) ** 2 + (cr - cc) ** 2
        if d < best_d:
            best_d = d
            best = aid
    return best


def aim_angle_for_player(player_x: float, player_y: float) -> float:
    mx, my = pygame.mouse.get_pos()
    dx = mx - player_x
    dy = player_y - my
    return math.atan2(dy, dx)


def pick_cjk_font(size: int, bold: bool = False) -> pygame.font.Font:
    """Windows 常见中文字体；避免 Arial 渲染中文成乱码/方框。"""
    for name in (
        "Microsoft YaHei",
        "Microsoft YaHei UI",
        "SimHei",
        "DengXian",
        "PingFang SC",
        "Noto Sans CJK SC",
    ):
        font = pygame.font.SysFont(name, size, bold=bold)
        probe = font.render("\u4e2d", True, (255, 255, 255))
        if probe.get_width() >= 6:
            return font
    return pygame.font.SysFont("arial", size, bold=bold)


def red_attack_anim_slice(red: dict) -> dict:
    """红方攻击结果只用于动画：去掉长 move_path，避免第2段再播一遍跳跃。"""
    r = dict(red)
    fp = r.get("final_position")
    if fp is None:
        mp = r.get("move_path") or []
        fp = mp[-1] if mp else (0.0, 0.0)
    r["move_path"] = [fp]
    return r


def winner_label(winner: object) -> str:
    """将 info['winner'] 转成中文，便于状态栏与结束遮罩显示。"""
    w = str(winner).strip().lower()
    mapping = {
        "blue": "蓝方",
        "red": "红方",
        "draw": "平局",
        "draw/timeout": "平局/超时",
        "timeout": "超时",
    }
    return mapping.get(w, str(winner))


class HumanVsAgentViewer(AgentViewer):
    """复用 AgentViewer 的绘制与动画；红方由人类通过鼠标+空格操作。"""

    def __init__(
        self,
        model_path: Path,
        step_delay: float,
        seed: int,
        stochastic: bool,
        freeze_attack_model: Path,
        swap_sides: bool = False,
        opponent_moves_first: bool = False,
    ):
        pygame.init()
        pygame.key.set_repeat(0)
        pygame.display.set_caption("Jump-Tactics Duel - Human (Red) vs Agent (Blue)")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.big_font = pick_cjk_font(30, bold=True)
        self.font = pick_cjk_font(18)
        self.small_font = pick_cjk_font(15)

        self.env = JumpTacticsDuelEnv(
            opponent_policy="human",
            opponent_randomness=0.0,
            training_stage=FULL_STAGE,
            shooting_scenario=SHOOTING_SCENARIO_MIXED,
            long_range_ratio=0.0,
            long_range_direction="random",
            swap_sides=swap_sides,
            opponent_moves_first=False,
        )
        self.model = PPO.load(model_path, device="cpu")
        frozen_model = PPO.load(freeze_attack_model, device="cpu")
        self.env.set_frozen_attack_model(frozen_model)

        self.step_delay = step_delay
        self.seed = seed
        self.stochastic = stochastic
        self.opponent_policy = "human"
        self.opponent_randomness = 0.0
        self.training_stage = FULL_STAGE
        self.shooting_scenario = SHOOTING_SCENARIO_MIXED
        self.long_range_ratio = 0.0
        self.long_range_direction = "random"
        self.show_projectile_blockers = False
        self.swap_sides = swap_sides
        self.opponent_moves_first = opponent_moves_first
        self.auto_episodes = 1
        self.episode_idx = 0
        self.obs = None
        self.info = {}
        self.done = False
        self.episode_return = 0.0
        self.last_step_time = 0.0
        self.status_text = ""
        self.animation_queue = []
        self.current_animation = None
        self.animation_frame = 0
        self.display_positions = []
        self.display_hp = []
        self.explosion = None
        self.explosion_frames = 0

        self._human_phase = "idle"
        self._charge_start_ms: int | None = None
        self._pending_move_action = 0

        self.reset_episode()

    def reset_episode(self) -> None:
        self.obs, reset_info = self.env.reset(seed=self.seed + self.episode_idx)
        self.info = {
            "blue_hp": self.env.players[0].hp,
            "red_hp": self.env.players[1].hp,
        }
        self.done = self.env.players[0].hp <= 0 or self.env.players[1].hp <= 0
        self.episode_return = 0.0
        self.last_step_time = time.time()
        self.status_text = (
            f"人机对战 | 换边={self.swap_sides} 先手红={self.opponent_moves_first} | "
            "鼠标瞄准 + 空格蓄力"
        )
        self.animation_queue = []
        self.current_animation = None
        self.animation_frame = 0
        self.display_positions = [(p.x, p.y) for p in self.env.players]
        self.display_hp = [p.hp for p in self.env.players]
        self.explosion = None
        self.explosion_frames = 0
        opening_red = reset_info.get("opening_red_result") or {}
        if opening_red:
            prev_hp = [MAX_HP, MAX_HP]
            self.animation_queue = self.build_animation_queue({}, opening_red, prev_hp, None)
        if self.done:
            self.status_text = "开局即结束（异常）。按 R 重开。"
        self._human_phase = "move_aim" if self.opponent_moves_first else "idle"
        self._charge_start_ms = None
        self._pending_move_action = 0
        if self.opponent_moves_first and not self.done:
            self.status_text = "你的先手：第1段移动 — 鼠标瞄准，按住空格蓄力，松开起跳"
        elif not self.done:
            side = "左侧" if self.swap_sides else "右侧"
            self.status_text = f"蓝方先手。你在地图{side}。轮到红方时：先移动蓄力，再射击蓄力（两段分开）"

    def draw_players(self) -> None:
        blue_pos, red_pos = self.display_positions
        blue_hp, red_hp = self.display_hp
        self.draw_player(blue_pos[0], blue_pos[1], BLUE_COLOR, "Blue AI", blue_hp)
        self.draw_player(red_pos[0], red_pos[1], RED_COLOR, "You (Red)", red_hp)

    def draw(self) -> None:
        """绘制场景，并在人类瞄准阶段显示方向线与蓄力。"""
        self.screen.fill(BG_COLOR)
        self.draw_arena()
        self.draw_trails_and_projectile()
        self.draw_players()
        self._draw_human_aim_overlay()
        self.draw_explosion()
        self.draw_ui()
        pygame.display.flip()

    def _draw_human_aim_overlay(self) -> None:
        if self._human_phase not in {"move_aim", "attack_aim"}:
            return
        if len(self.display_positions) < 2:
            return
        red_x, red_y = self.display_positions[1]
        angle = aim_angle_for_player(red_x, red_y)
        ratio = self._human_charge_ratio() if self._charge_start_ms is not None else 0.0
        color = MOVE_TRAIL if self._human_phase == "move_aim" else ATTACK_TRAIL
        length = 70.0 + 140.0 * ratio
        end_x = red_x + math.cos(angle) * length
        end_y = red_y - math.sin(angle) * length
        pygame.draw.line(
            self.screen,
            color,
            (int(red_x), int(red_y)),
            (int(end_x), int(end_y)),
            4,
        )
        pygame.draw.circle(self.screen, (255, 255, 255), (int(red_x), int(red_y)), 8, 2)
        bar_x, bar_y = int(red_x - 60), int(red_y - 60)
        pygame.draw.rect(self.screen, (40, 40, 55), (bar_x, bar_y, 120, 10))
        fill = int(120 * ratio)
        pygame.draw.rect(self.screen, color, (bar_x, bar_y, max(0, fill), 10))
        pygame.draw.rect(self.screen, (220, 220, 230), (bar_x, bar_y, 120, 10), 1)
        phase_cn = "第1段·移动" if self._human_phase == "move_aim" else "第2段·射击"
        tag = self.small_font.render(phase_cn, True, (255, 255, 200))
        self.screen.blit(tag, (int(red_x - tag.get_width() / 2), int(red_y - 78)))

    def _clip_text_width(self, text: str, font: pygame.font.Font, max_w: int) -> str:
        """单行截断，避免顶栏中文与右侧回报文字重叠。"""
        if max_w <= 0:
            return ""
        if font.render(text, True, (0, 0, 0)).get_width() <= max_w:
            return text
        ell = "…"
        for i in range(len(text), -1, -1):
            cand = text[:i] + ell if i < len(text) else text
            if font.render(cand, True, (0, 0, 0)).get_width() <= max_w:
                return cand
        return ell

    def draw_ui(self) -> None:
        # 不调用父类 draw_ui：父类用 Arial + 固定 x=720，中文易乱码且与状态行重叠。
        panel = pygame.Surface((WIDTH, 104), pygame.SRCALPHA)
        panel.fill((10, 12, 20, 210))
        self.screen.blit(panel, (0, 0))

        title = f"对局 {self.episode_idx + 1} | 回合 {self.env.turn_count}/{MAX_TURNS}"
        self.screen.blit(self.big_font.render(title, True, BLUE_COLOR), (24, 14))

        margin = 20
        gap = 12
        ret_txt = f"本局回报 {self.episode_return:.1f}"
        ret_surf = self.font.render(ret_txt, True, MUTED_TEXT)
        max_status_w = WIDTH - ret_surf.get_width() - margin * 2 - gap
        max_status_w = max(80, max_status_w)
        status_line = self._clip_text_width(self.status_text, self.font, max_status_w)
        self.screen.blit(self.font.render(status_line, True, TEXT_COLOR), (24, 54))
        self.screen.blit(ret_surf, (WIDTH - ret_surf.get_width() - margin, 54))

        help_text = "R 重开 | 结束后按空格下一局 | ESC 退出"
        self.screen.blit(self.small_font.render(help_text, True, MUTED_TEXT), (24, HEIGHT - 34))

        if self._human_phase in {"move_aim", "attack_aim"}:
            phase_cn = "第1段·移动" if self._human_phase == "move_aim" else "第2段·射击"
            ratio = self._human_charge_ratio() if self._charge_start_ms is not None else 0.0
            hint = self.small_font.render(
                f"{phase_cn}：鼠标瞄准 | 按住空格蓄力，松开执行（蓄满≈过载） 蓄力 {ratio * 100:.0f}%",
                True,
                TEXT_COLOR,
            )
            self.screen.blit(hint, (24, HEIGHT - 58))

        if self.done:
            overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 95))
            self.screen.blit(overlay, (0, 0))
            msg_raw = self._clip_text_width(self.status_text, self.big_font, WIDTH - 80)
            msg = self.big_font.render(msg_raw, True, (255, 245, 180))
            hint = self.font.render("空格下一局 | R 重开 | ESC 退出", True, TEXT_COLOR)
            self.screen.blit(msg, (WIDTH / 2 - msg.get_width() / 2, HEIGHT / 2 - 28))
            self.screen.blit(hint, (WIDTH / 2 - hint.get_width() / 2, HEIGHT / 2 + 16))

    def _abandon_human_cast(self) -> None:
        """蓄力超时：与 game.py 类似放弃当前阶段。"""
        if self._human_phase == "move_aim":
            self.env.human_red_cache_stationary_for_attack()
            self._human_phase = "attack_aim"
            self.status_text = "移动过载跳过（未位移）。攻击 — 鼠标瞄准，空格蓄力，松开射击"
        elif self._human_phase == "attack_aim":
            self._charge_start_ms = None
            self.obs, r_h, terminated, truncated, self.info = self.env.human_red_skip_attack_after_move()
            self.episode_return += float(r_h)
            self.done = terminated or truncated
            self._human_phase = "idle"
            self.last_step_time = time.time()
            if self.done:
                winner = self.info.get("winner") or "draw/timeout"
                self.status_text = (
                    f"对局结束。胜者：{winner_label(winner)} | 本局回报 {self.episode_return:.1f}"
                )
            else:
                self.status_text = "攻击过载跳过。蓝方回合"
        self._charge_start_ms = None

    def _tick_human_overcharge(self) -> None:
        if self._human_phase not in {"move_aim", "attack_aim"} or self._charge_start_ms is None:
            return
        if self._human_charge_ratio() >= 1.0:
            self._abandon_human_cast()

    def _human_charge_ratio(self) -> float:
        if self._charge_start_ms is None:
            return 0.0
        elapsed = (pygame.time.get_ticks() - self._charge_start_ms) / 1000.0
        return min(elapsed / MAX_CHARGE_TIME, 1.0)

    def _run_ai_turn(self) -> None:
        previous_hp = [p.hp for p in self.env.players]
        action, _ = self.model.predict(self.obs, deterministic=not self.stochastic)
        self.obs, reward, terminated, truncated, self.info = self.env.step(int(action))
        self.episode_return += float(reward)
        self.done = terminated or truncated

        blue_result = self.info.get("blue_result", {}) or {}
        blue_move_result = self.info.get("blue_move_result", {}) or {}
        red_result = self.info.get("red_result", {}) or {}
        self.animation_queue = self.build_animation_queue(
            blue_result, red_result, previous_hp, blue_move_result or None,
        )
        rc = self.info.get("reward_components", {})
        nd = rc.get("net_damage_reward", rc.get("attack_reward", 0))
        self.status_text = f"蓝方回合（步回报≈{float(nd):.1f}）| 轮到你：第1段移动"
        if self.done:
            winner = self.info.get("winner") or "draw/timeout"
            self.status_text = (
                f"对局结束。胜者：{winner_label(winner)} | 本局回报 {self.episode_return:.1f}"
            )
        else:
            self._human_phase = "move_aim"
        self.last_step_time = time.time()

    def _poll_events(self) -> None:
        """统一处理事件，避免在动画分支二次 get 导致漏掉按键。"""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.quit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.quit()
                if event.key == pygame.K_r:
                    self.episode_idx += 1
                    self.reset_episode()
                    return
                if event.key == pygame.K_SPACE and self.done:
                    self.episode_idx += 1
                    self.reset_episode()
                    continue
                if event.key == pygame.K_SPACE and self._human_phase in {"move_aim", "attack_aim"}:
                    if getattr(event, "repeat", False):
                        continue
                    self._charge_start_ms = pygame.time.get_ticks()
            if event.type == pygame.KEYUP:
                if event.key != pygame.K_SPACE or self._charge_start_ms is None:
                    continue
                if self._human_phase not in {"move_aim", "attack_aim"}:
                    continue
                ratio = self._human_charge_ratio()
                red = self.env.players[1]
                ang = aim_angle_for_player(red.x, red.y)
                if ratio >= 1.0 - 1e-9:
                    self._abandon_human_cast()
                    continue
                if self._human_phase == "move_aim":
                    self._pending_move_action = nearest_move_action(ang, ratio)
                    prev_hp = [p.hp for p in self.env.players]
                    move_res = self.env.human_red_move_only(self._pending_move_action)
                    fake = {
                        "move_path": move_res.get("move_path") or [],
                        "projectile_path": [],
                    }
                    self.animation_queue.extend(self.result_to_animations(1, fake, PROJECTILE_RED, prev_hp))
                    self._human_phase = "attack_aim"
                    self.status_text = (
                        "第1段（移动）已执行。第2段：瞄准射击 — 鼠标瞄准，按住空格蓄力，松开发射"
                    )
                else:
                    atk = nearest_attack_action(ang, ratio)
                    prev_hp = [p.hp for p in self.env.players]
                    self.obs, r_h, terminated, truncated, self.info = self.env.human_red_attack_only(atk)
                    self.episode_return += float(r_h)
                    red_show = red_attack_anim_slice(self.info.get("red_result") or {})
                    self.animation_queue = self.build_animation_queue({}, red_show, prev_hp, None)
                    self.done = terminated or truncated
                    self._human_phase = "idle"
                    self.last_step_time = time.time()
                    if self.done:
                        winner = self.info.get("winner") or "draw/timeout"
                        self.status_text = (
                            f"对局结束。胜者：{winner_label(winner)} | 本局回报 {self.episode_return:.1f}"
                        )
                self._charge_start_ms = None

    def run(self) -> None:
        while True:
            self._poll_events()

            if self._human_phase in {"move_aim", "attack_aim"}:
                self._tick_human_overcharge()

            now = time.time()
            if self.current_animation is not None or self.animation_queue or self.explosion_frames > 0:
                self.update_animation()
            elif (
                not self.done
                and self._human_phase == "idle"
                and now - self.last_step_time >= self.step_delay
            ):
                self._run_ai_turn()
                self.last_step_time = now

            self.draw()
            self.clock.tick(60)


def main() -> None:
    parser = argparse.ArgumentParser(description="Human (Red) vs trained Blue PPO with frozen shooting.")
    parser.add_argument("--run-dir", type=Path, default=None, help="Run directory with models/ppo_jump_tactics_duel.zip")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Path to movement PPO zip (ignored if --run-dir set).",
    )
    parser.add_argument(
        "--freeze-attack-model",
        type=Path,
        required=True,
        help="Frozen shooting PPO zip (required).",
    )
    parser.add_argument("--step-delay", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=3000)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--swap-sides", action="store_true")
    parser.add_argument(
        "--opponent-moves-first",
        action="store_true",
        help="You (Red) take the first full turn before Blue's first env step.",
    )
    args = parser.parse_args()

    if args.run_dir is not None:
        model_path = args.run_dir / "models" / "ppo_jump_tactics_duel.zip"
    elif args.model_path is not None:
        model_path = args.model_path
    else:
        parser.error("需要 --run-dir 或 --model-path")

    HumanVsAgentViewer(
        model_path=model_path,
        step_delay=args.step_delay,
        seed=args.seed,
        stochastic=args.stochastic,
        freeze_attack_model=args.freeze_attack_model,
        swap_sides=args.swap_sides,
        opponent_moves_first=args.opponent_moves_first,
    ).run()


if __name__ == "__main__":
    main()
