from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pygame
from stable_baselines3 import PPO

from env import (
    AOE_RADIUS,
    FULL_STAGE,
    GROUND_Y,
    HEIGHT,
    LONG_RANGE_DIRECTION_BLUE_LEFT,
    LONG_RANGE_DIRECTION_BLUE_RIGHT,
    LONG_RANGE_DIRECTION_RANDOM,
    MAX_HP,
    MAX_TURNS,
    PLATFORMS,
    PLAYER_RADIUS,
    PROJECTILE_BLOCKERS,
    PROJECTILE_RADIUS,
    SCRIPTED_SEARCH_SIZE,
    SHOOTING_STAGE,
    SHOOTING_SCENARIO_LONG_RANGE,
    SHOOTING_SCENARIO_MIXED,
    WIDTH,
    JumpTacticsDuelEnv,
)


FPS = 60
BG_COLOR = (22, 24, 35)
GROUND_COLOR = (82, 75, 69)
PLATFORM_COLOR = (92, 88, 108)
PLATFORM_EDGE_COLOR = (145, 140, 170)
PROJECTILE_BLOCKER_COLOR = (120, 80, 170)
TEXT_COLOR = (235, 235, 235)
MUTED_TEXT = (170, 175, 190)
BLUE_COLOR = (80, 190, 255)
RED_COLOR = (255, 105, 125)
PROJECTILE_BLUE = (125, 220, 255)
PROJECTILE_RED = (255, 160, 175)
MOVE_TRAIL = (110, 205, 255)
ATTACK_TRAIL = (255, 205, 105)


class AgentViewer:
    def __init__(
        self,
        model_path: Path | None,
        step_delay: float,
        seed: int,
        stochastic: bool,
        opponent_policy: str,
        opponent_randomness: float,
        training_stage: str,
        shooting_scenario: str,
        long_range_ratio: float,
        long_range_direction: str,
        show_projectile_blockers: bool,
        auto_episodes: int,
        freeze_attack_model: Path | None = None,
        swap_sides: bool = False,
        opponent_moves_first: bool = False,
        scripted_move_search_size: int | None = None,
        scripted_attack_search_size: int | None = None,
        blue_policy: str = "ppo",
    ):
        pygame.init()
        pygame.display.set_caption("Jump-Tactics Duel - Trained Agent Viewer")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Arial", 20)
        self.big_font = pygame.font.SysFont("Arial", 32, bold=True)
        self.small_font = pygame.font.SysFont("Arial", 16)

        self.env = JumpTacticsDuelEnv(
            opponent_policy=opponent_policy,
            opponent_randomness=opponent_randomness,
            training_stage=training_stage,
            shooting_scenario=shooting_scenario,
            long_range_ratio=long_range_ratio,
            long_range_direction=long_range_direction,
            swap_sides=swap_sides,
            opponent_moves_first=opponent_moves_first,
            scripted_move_search_size=scripted_move_search_size,
            scripted_attack_search_size=scripted_attack_search_size,
        )
        self.blue_policy = blue_policy
        if blue_policy == "random":
            self.model = None
        else:
            self.model = PPO.load(model_path, device="cpu")
        if opponent_policy == "selfplay":
            self.env.set_opponent_model(self.model)
        if freeze_attack_model is not None:
            frozen_model = PPO.load(freeze_attack_model, device="cpu")
            self.env.set_frozen_attack_model(frozen_model)
        self.step_delay = step_delay
        self.seed = seed
        self.stochastic = stochastic
        self.opponent_policy = opponent_policy
        self.opponent_randomness = opponent_randomness
        self.training_stage = training_stage
        self.shooting_scenario = shooting_scenario
        self.long_range_ratio = long_range_ratio
        self.long_range_direction = long_range_direction
        self.show_projectile_blockers = show_projectile_blockers
        self.swap_sides = swap_sides
        self.opponent_moves_first = opponent_moves_first
        self.auto_episodes = max(1, auto_episodes) if training_stage == SHOOTING_STAGE else 1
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
        extra = []
        if self.swap_sides:
            extra.append("swap_sides")
        if self.opponent_moves_first:
            extra.append("opponent_first")
        extra_s = f" [{', '.join(extra)}]" if extra else ""
        blue_desc = "random" if self.blue_policy == "random" else "trained PPO"
        self.status_text = (
            f"Episode started{extra_s}. Blue is {blue_desc}, Red is {self.opponent_policy} "
            f"(randomness={self.opponent_randomness:.2f}, stage={self.training_stage}, "
            f"scenario={self.shooting_scenario}, long_range_ratio={self.long_range_ratio:.2f}, "
            f"direction={self.long_range_direction})."
        )
        self.animation_queue = []
        self.current_animation = None
        self.animation_frame = 0
        self.display_positions = [(player.x, player.y) for player in self.env.players]
        self.display_hp = [player.hp for player in self.env.players]
        self.explosion = None
        self.explosion_frames = 0
        opening_red = reset_info.get("opening_red_result") or {}
        if opening_red:
            prev_hp = [MAX_HP, MAX_HP]
            self.animation_queue = self.build_animation_queue(
                {}, opening_red, prev_hp, None,
            )
        if self.done:
            winner = "red" if self.env.players[0].hp <= 0 else "blue"
            self.status_text = f"Episode ended after Red opening. Winner: {winner}. Return: 0.0"

    def run(self) -> None:
        while True:
            self.handle_events()
            now = time.time()
            if self.current_animation is not None or self.animation_queue or self.explosion_frames > 0:
                self.update_animation()
            elif not self.done and now - self.last_step_time >= self.step_delay:
                self.step_agent()
                self.last_step_time = now
            elif self.done and self.should_auto_advance(now):
                self.episode_idx += 1
                self.reset_episode()
            self.draw()
            self.clock.tick(FPS)

    def should_auto_advance(self, now: float) -> bool:
        return (
            self.training_stage == SHOOTING_STAGE
            and self.episode_idx + 1 < self.auto_episodes
            and now - self.last_step_time >= self.step_delay
        )

    def handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.quit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.quit()
                if event.key == pygame.K_r:
                    self.episode_idx += 1
                    self.reset_episode()
                if event.key == pygame.K_SPACE and self.done:
                    self.episode_idx += 1
                    self.reset_episode()

    def step_agent(self) -> None:
        previous_hp = [player.hp for player in self.env.players]
        if self.blue_policy == "random":
            action = self.env.action_space.sample()
        else:
            action, _ = self.model.predict(self.obs, deterministic=not self.stochastic)
        self.obs, reward, terminated, truncated, self.info = self.env.step(int(action))
        self.episode_return += reward
        self.done = terminated or truncated

        completed_phase = self.info.get("completed_phase")
        blue_result = self.info.get("blue_result", {}) or {}
        blue_move_result = self.info.get("blue_move_result", {}) or {}
        red_result = self.info.get("red_result", {}) or {}
        self.animation_queue = self.build_animation_queue(
            blue_result, red_result, previous_hp, blue_move_result or None,
        )

        reward_components = self.info.get("reward_components", {})
        if completed_phase == "move":
            self.status_text = f"Blue move phase. Next: attack. Reward: {reward:.1f}"
        else:
            self.status_text = (
                f"Blue damage: {blue_result.get('damage', 0)} | "
                f"Blue self: {blue_result.get('self_damage', 0)} | "
                f"Red damage: {red_result.get('damage', 0)} | "
                f"Red self: {red_result.get('self_damage', 0)} | "
                f"Attack: {reward_components.get('attack_reward', 0):.1f} | "
                f"Move credit: {reward_components.get('move_credit_reward', 0):.1f}"
            )

        if self.done:
            winner = self.info.get("winner") or "draw/timeout"
            if self.training_stage == SHOOTING_STAGE:
                self.status_text = (
                    f"Shot {self.episode_idx + 1}/{self.auto_episodes} done. "
                    f"Winner: {winner}. Return: {self.episode_return:.1f}"
                )
            else:
                self.status_text = f"Episode done. Winner: {winner}. Return: {self.episode_return:.1f}"

    def build_animation_queue(
        self,
        blue_result: dict,
        red_result: dict,
        previous_hp: list[int],
        blue_move_result: dict | None = None,
    ) -> list[dict]:
        queue = []

        if blue_move_result:
            move_path = blue_move_result.get("move_path") or []
            if len(move_path) > 1:
                queue.append({
                    "type": "move",
                    "player_idx": 0,
                    "path": move_path,
                    "trail_color": MOVE_TRAIL,
                    "hp_after": None,
                })

        hp_after_blue = [
            max(0, previous_hp[0] - blue_result.get("self_damage", 0)),
            max(0, previous_hp[1] - blue_result.get("damage", 0)),
        ]
        final_hp = [self.info.get("blue_hp", previous_hp[0]), self.info.get("red_hp", previous_hp[1])]

        if blue_result:
            queue.extend(self.result_to_animations(0, blue_result, PROJECTILE_BLUE, hp_after_blue))
        if red_result:
            queue.extend(self.result_to_animations(1, red_result, PROJECTILE_RED, final_hp))
        return queue

    def result_to_animations(
        self,
        player_idx: int,
        result: dict,
        projectile_color: tuple[int, int, int],
        hp_after_action: list[int],
    ) -> list[dict]:
        animations = []
        move_path = result.get("move_path") or []
        projectile_path = result.get("projectile_path") or []

        if len(move_path) > 1:
            animations.append(
                {
                    "type": "move",
                    "player_idx": player_idx,
                    "path": move_path,
                    "trail_color": MOVE_TRAIL,
                    "hp_after": None,
                }
            )
        if len(projectile_path) > 1:
            animations.append(
                {
                    "type": "projectile",
                    "player_idx": player_idx,
                    "path": projectile_path,
                    "projectile_color": projectile_color,
                    "trail_color": ATTACK_TRAIL,
                    "explosion": result.get("explosion"),
                    "damage": result.get("damage", 0),
                    "self_damage": result.get("self_damage", 0),
                    "direct_hit": result.get("direct_hit", False),
                    "terrain_hit": result.get("terrain_hit", False),
                    "hp_after": hp_after_action,
                }
            )
        return animations

    def update_animation(self) -> None:
        if self.current_animation is None and not self.animation_queue:
            if self.explosion_frames > 0:
                self.explosion_frames -= 1
                if self.explosion_frames <= 0:
                    self.explosion = None
            return

        if self.current_animation is None:
            self.current_animation = self.animation_queue.pop(0)
            self.animation_frame = 0

        animation = self.current_animation
        path = animation["path"]
        frame_step = 3
        self.animation_frame = min(self.animation_frame + frame_step, len(path) - 1)

        if animation["type"] == "move":
            player_idx = animation["player_idx"]
            self.display_positions[player_idx] = path[self.animation_frame]
        elif animation["type"] == "projectile":
            if self.animation_frame >= len(path) - 1 and animation.get("explosion") is not None:
                self.explosion = {
                    "pos": animation["explosion"],
                    "color": animation["projectile_color"],
                    "damage": animation.get("damage", 0),
                    "self_damage": animation.get("self_damage", 0),
                }
                self.explosion_frames = 18

        if self.animation_frame >= len(path) - 1:
            hp_after = animation.get("hp_after")
            if hp_after is not None:
                self.display_hp = hp_after
            self.current_animation = None
            self.animation_frame = 0

        if self.explosion_frames > 0:
            self.explosion_frames -= 1
            if self.explosion_frames <= 0:
                self.explosion = None

    def draw(self) -> None:
        self.screen.fill(BG_COLOR)
        self.draw_arena()
        self.draw_trails_and_projectile()
        self.draw_players()
        self.draw_explosion()
        self.draw_ui()
        pygame.display.flip()

    def draw_arena(self) -> None:
        for x in range(0, WIDTH, 80):
            pygame.draw.line(self.screen, (34, 37, 50), (x, 0), (x, GROUND_Y), 1)
        for y in range(80, GROUND_Y, 80):
            pygame.draw.line(self.screen, (34, 37, 50), (0, y), (WIDTH, y), 1)

        for platform in PLATFORMS[:-1]:
            rect = pygame.Rect(platform.left, platform.top, platform.width, platform.height)
            pygame.draw.rect(self.screen, PLATFORM_COLOR, rect, border_radius=4)
            pygame.draw.line(
                self.screen,
                PLATFORM_EDGE_COLOR,
                (platform.left, platform.top),
                (platform.right, platform.top),
                3,
            )

        if self.show_projectile_blockers:
            for blocker in PROJECTILE_BLOCKERS:
                rect = pygame.Rect(blocker.left, blocker.top, blocker.width, blocker.height)
                debug_surface = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
                debug_surface.fill((*PROJECTILE_BLOCKER_COLOR, 95))
                self.screen.blit(debug_surface, (rect.left, rect.top))
                pygame.draw.rect(self.screen, PROJECTILE_BLOCKER_COLOR, rect, 1)

        ground = PLATFORMS[-1]
        pygame.draw.rect(self.screen, GROUND_COLOR, (ground.left, ground.top, ground.width, ground.height))
        pygame.draw.line(self.screen, (120, 112, 105), (0, GROUND_Y), (WIDTH, GROUND_Y), 3)

    def draw_players(self) -> None:
        blue_pos, red_pos = self.display_positions
        blue_hp, red_hp = self.display_hp
        blue_label = "Blue Random" if self.blue_policy == "random" else "Blue PPO"
        self.draw_player(blue_pos[0], blue_pos[1], BLUE_COLOR, blue_label, blue_hp)
        self.draw_player(red_pos[0], red_pos[1], RED_COLOR, f"Red {self.opponent_policy.title()}", red_hp)

    def draw_trails_and_projectile(self) -> None:
        if self.current_animation is None:
            return
        path = self.current_animation["path"]
        visible_path = path[: self.animation_frame + 1]
        if len(visible_path) > 1:
            pygame.draw.lines(
                self.screen,
                self.current_animation.get("trail_color", ATTACK_TRAIL),
                False,
                visible_path,
                3,
            )
        if self.current_animation["type"] == "projectile" and visible_path:
            x, y = visible_path[-1]
            pygame.draw.circle(
                self.screen,
                self.current_animation.get("projectile_color", PROJECTILE_BLUE),
                (int(x), int(y)),
                PROJECTILE_RADIUS,
            )

    def draw_explosion(self) -> None:
        if self.explosion is None:
            return
        x, y = self.explosion["pos"]
        color = self.explosion["color"]
        progress = max(self.explosion_frames, 1) / 18
        radius = int(AOE_RADIUS * (1.25 - 0.25 * progress))
        alpha = int(180 * progress)
        surface_size = radius * 2 + 8
        surface = pygame.Surface((surface_size, surface_size), pygame.SRCALPHA)
        center = surface_size // 2
        pygame.draw.circle(surface, (*color, alpha), (center, center), radius)
        pygame.draw.circle(surface, (255, 255, 255, alpha), (center, center), AOE_RADIUS, 2)
        self.screen.blit(surface, (x - center, y - center))

        damage = self.explosion.get("damage", 0)
        self_damage = self.explosion.get("self_damage", 0)
        label_text = []
        if damage:
            label_text.append(f"enemy -{damage}")
        if self_damage:
            label_text.append(f"self -{self_damage}")
        if label_text:
            label = self.font.render(" | ".join(label_text), True, (255, 245, 180))
            self.screen.blit(label, (x - label.get_width() / 2, y - AOE_RADIUS - 24))

    def draw_player(self, x: float, y: float, color: tuple[int, int, int], name: str, hp: int) -> None:
        pos = (int(x), int(y))
        pygame.draw.circle(self.screen, color, pos, PLAYER_RADIUS)
        pygame.draw.circle(self.screen, (245, 245, 255), pos, PLAYER_RADIUS, 2)

        label = self.small_font.render(name, True, TEXT_COLOR)
        self.screen.blit(label, (x - label.get_width() / 2, y + 22))
        self.draw_hp_bar(hp, int(x - 50), int(y - 42))

    def draw_hp_bar(self, hp: int, x: int, y: int) -> None:
        width = 100
        height = 10
        pygame.draw.rect(self.screen, (50, 50, 60), (x, y, width, height))
        fill = int(width * hp / MAX_HP)
        pygame.draw.rect(self.screen, (80, 235, 120), (x, y, fill, height))
        pygame.draw.rect(self.screen, (230, 230, 230), (x, y, width, height), 1)

    def draw_ui(self) -> None:
        panel = pygame.Surface((WIDTH, 104), pygame.SRCALPHA)
        panel.fill((10, 12, 20, 210))
        self.screen.blit(panel, (0, 0))

        if self.training_stage == SHOOTING_STAGE:
            title = f"Shooting playback {self.episode_idx + 1}/{self.auto_episodes}"
        else:
            title = f"Episode {self.episode_idx + 1} | Turn {self.env.turn_count}/{MAX_TURNS}"
        self.screen.blit(self.big_font.render(title, True, BLUE_COLOR), (24, 14))
        self.screen.blit(self.font.render(self.status_text, True, TEXT_COLOR), (24, 54))
        self.screen.blit(
            self.font.render(f"Episode return: {self.episode_return:.1f}", True, MUTED_TEXT),
            (720, 54),
        )
        if self.opponent_policy == "scripted":
            red_mode = "red attack=scripted subset"
            dbg = (
                f"scripted search: move={self.env._scripted_move_search_size} "
                f"attack={self.env._scripted_attack_search_size} | {red_mode}"
            )
            self.screen.blit(self.small_font.render(dbg, True, MUTED_TEXT), (24, 78))

        help_text = "R: new episode | SPACE after done: next episode | ESC: quit"
        self.screen.blit(self.small_font.render(help_text, True, MUTED_TEXT), (24, HEIGHT - 34))

        if self.done:
            overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 95))
            self.screen.blit(overlay, (0, 0))
            msg = self.big_font.render(self.status_text, True, (255, 245, 180))
            hint = self.font.render("Press SPACE for next episode, R to restart, or ESC to quit", True, TEXT_COLOR)
            self.screen.blit(msg, (WIDTH / 2 - msg.get_width() / 2, HEIGHT / 2 - 28))
            self.screen.blit(hint, (WIDTH / 2 - hint.get_width() / 2, HEIGHT / 2 + 16))

    def quit(self) -> None:
        self.env.close()
        pygame.quit()
        sys.exit(0)


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Watch a trained PPO agent in a Pygame viewer.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Run directory containing models/ppo_jump_tactics_duel.zip.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=project_dir / "models" / "ppo_jump_tactics_duel.zip",
        help="Path to a trained PPO model. Ignored when --run-dir is provided.",
    )
    parser.add_argument(
        "--blue-policy",
        choices=["ppo", "random"],
        default="ppo",
        help="Blue agent policy: 'ppo' loads the trained model, 'random' samples random actions.",
    )
    parser.add_argument("--step-delay", type=float, default=0.7, help="Seconds between environment steps.")
    parser.add_argument("--seed", type=int, default=2000, help="Viewer seed.")
    parser.add_argument("--stochastic", action="store_true", help="Use stochastic policy actions.")
    parser.add_argument(
        "--opponent-policy",
        choices=["random", "scripted", "selfplay"],
        default="random",
        help="Opponent policy used in the viewer. 'selfplay' uses the same model as Red.",
    )
    parser.add_argument(
        "--opponent-randomness",
        type=float,
        default=0.0,
        help="Probability that scripted opponent uses a random action.",
    )
    parser.add_argument(
        "--scripted-move-search-size",
        type=int,
        default=SCRIPTED_SEARCH_SIZE,
        metavar="N",
        help="Scripted 红方：移动段从 NUM_MOVE_ACTIONS 中随机抽 N 个候选做 one-step 评分（默认 30）。",
    )
    parser.add_argument(
        "--scripted-attack-search-size",
        type=int,
        default=1,
        metavar="N",
        help="Scripted 红方：射击段从 NUM_ATTACK_ACTIONS 中均匀无放回抽 N 个，逐条全物理模拟后取分最高者执行（N=1 即纯随机一枪）。若启用 --freeze-attack-model，红方射击不走本逻辑。",
    )
    parser.add_argument(
        "--training-stage",
        choices=[FULL_STAGE, SHOOTING_STAGE],
        default=FULL_STAGE,
        help="Viewer stage.",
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
        "--auto-episodes",
        type=int,
        default=1,
        help="Automatically play this many shooting-stage episodes. Ignored in full stage.",
    )
    parser.add_argument(
        "--show-projectile-blockers",
        action="store_true",
        help="Show debug rectangles for projectile-only hidden blockers.",
    )
    parser.add_argument(
        "--freeze-attack-model",
        type=Path,
        default=None,
        help="Frozen shooting model path. When set, both Blue and Red use this model for attacks.",
    )
    parser.add_argument(
        "--swap-sides",
        action="store_true",
        help="Full stage: Blue spawns on the right platform, Red on the left (mirror default spawns).",
    )
    parser.add_argument(
        "--opponent-moves-first",
        action="store_true",
        help="Full stage: Red executes a full move+attack before Blue's first env.step (Blue plays second).",
    )
    args = parser.parse_args()

    if args.blue_policy == "random":
        model_path = None
    elif args.run_dir is not None:
        model_path = args.run_dir / "models" / "ppo_jump_tactics_duel.zip"
    else:
        model_path = args.model_path

    AgentViewer(
        model_path=model_path,
        step_delay=args.step_delay,
        seed=args.seed,
        stochastic=args.stochastic,
        opponent_policy=args.opponent_policy,
        opponent_randomness=args.opponent_randomness,
        training_stage=args.training_stage,
        shooting_scenario=args.shooting_scenario,
        long_range_ratio=args.long_range_ratio,
        long_range_direction=args.long_range_direction,
        show_projectile_blockers=args.show_projectile_blockers,
        auto_episodes=args.auto_episodes,
        freeze_attack_model=args.freeze_attack_model,
        swap_sides=args.swap_sides,
        opponent_moves_first=args.opponent_moves_first,
        scripted_move_search_size=args.scripted_move_search_size,
        scripted_attack_search_size=args.scripted_attack_search_size,
        blue_policy=args.blue_policy,
    ).run()


if __name__ == "__main__":
    main()
