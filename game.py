import argparse
import math
import random
import sys
from dataclasses import dataclass

import pygame


WIDTH = 1200
HEIGHT = 720
FPS = 60
GROUND_Y = HEIGHT - 86
GRAVITY = 0.55

BG_COLOR = (22, 24, 35)
GROUND_COLOR = (82, 75, 69)
PLATFORM_COLOR = (92, 88, 108)
PLATFORM_EDGE_COLOR = (145, 140, 170)
PROJECTILE_BLOCKER_COLOR = (120, 80, 170)
TEXT_COLOR = (235, 235, 235)
MUTED_TEXT = (170, 175, 190)
PLAYER_COLORS = [(80, 190, 255), (255, 105, 125)]
PROJECTILE_COLORS = [(125, 220, 255), (255, 160, 175)]

MOVE_MAX_SPEED = 18.0
ATTACK_MAX_SPEED = 22.0
MAX_CHARGE_TIME = 1.6
PLAYER_RADIUS = 11
PROJECTILE_RADIUS = 8
AOE_RADIUS = 56
EXPLOSION_FRAMES = 18
DIRECT_HIT_DAMAGE = 30
MIN_SPLASH_DAMAGE = 5
SELF_DAMAGE_SCALE = 0.4
MAX_HP = 100
MAX_TURNS = 30

PLATFORMS = [
    pygame.Rect(80, 600, 105, 32),
    pygame.Rect(205, 555, 105, 32),
    pygame.Rect(330, 510, 105, 32),
    pygame.Rect(455, 465, 105, 32),
    pygame.Rect(560, 420, 80, 32),
    pygame.Rect(640, 465, 105, 32),
    pygame.Rect(765, 510, 105, 32),
    pygame.Rect(890, 555, 105, 32),
    pygame.Rect(1015, 600, 105, 32),
    pygame.Rect(0, GROUND_Y, WIDTH, HEIGHT - GROUND_Y),
]

PROJECTILE_BLOCKERS = [
    blocker
    for platform in PLATFORMS[:-1]
    for blocker in (pygame.Rect(platform.left, platform.bottom, platform.width, 45),)
]


@dataclass
class Player:
    name: str
    x: float
    y: float
    color: tuple[int, int, int]
    hp: int = MAX_HP
    precision_range: float = 120.0
    effective_range: float = 270.0
    stability: float = 0.18

    @property
    def pos(self) -> tuple[int, int]:
        return int(self.x), int(self.y)


@dataclass
class Projectile:
    x: float
    y: float
    vx: float
    vy: float
    owner: int
    color: tuple[int, int, int]
    age: int = 0


@dataclass
class Explosion:
    x: float
    y: float
    color: tuple[int, int, int]
    frames_left: int = EXPLOSION_FRAMES


class JumpTacticsDuel:
    def __init__(self, show_projectile_blockers: bool = False) -> None:
        pygame.init()
        pygame.display.set_caption("Jump-Tactics Duel - Game Prototype")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Arial", 20)
        self.big_font = pygame.font.SysFont("Arial", 32, bold=True)
        self.small_font = pygame.font.SysFont("Arial", 16)
        self.show_projectile_blockers = show_projectile_blockers
        self.reset()

    def reset(self) -> None:
        left_spawn = PLATFORMS[0]
        right_spawn = PLATFORMS[8]
        self.players = [
            Player("Blue Mage", left_spawn.centerx, left_spawn.top - PLAYER_RADIUS, PLAYER_COLORS[0]),
            Player("Red Mage", right_spawn.centerx, right_spawn.top - PLAYER_RADIUS, PLAYER_COLORS[1]),
        ]
        self.active_idx = 0
        self.turn_count = 1
        self.phase = "move_aim"
        self.phase_message = "Move Cast: aim with mouse, hold SPACE to charge, release to jump"
        self.charge_start = None
        self.locked_aim_angle = None
        self.charge_ratio = 0.0
        self.moving_player = None
        self.move_velocity = [0.0, 0.0]
        self.move_path = []
        self.projectile = None
        self.projectile_path = []
        self.explosion = None
        self.last_event = "Game start. Blue Mage moves first."
        self.winner = None
        self.hit_flash = 0

    @property
    def active_player(self) -> Player:
        return self.players[self.active_idx]

    @property
    def opponent(self) -> Player:
        return self.players[1 - self.active_idx]

    def run(self) -> None:
        while True:
            dt = self.clock.tick(FPS) / 1000.0
            self.handle_events()
            self.update(dt)
            self.draw()

    def handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.quit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.quit()
                if event.key == pygame.K_r:
                    self.reset()
                if event.key == pygame.K_SPACE and self.phase in {"move_aim", "attack_aim"}:
                    self.charge_start = pygame.time.get_ticks()
                    self.locked_aim_angle = self.get_aim_angle(self.active_player)
            if event.type == pygame.KEYUP:
                if event.key == pygame.K_SPACE and self.charge_start is not None:
                    if self.phase == "move_aim":
                        self.start_move_cast()
                    elif self.phase == "attack_aim":
                        self.start_attack_cast()
                    self.charge_start = None
                    self.locked_aim_angle = None
                    self.charge_ratio = 0.0

    def update(self, dt: float) -> None:
        if self.winner is not None:
            return

        if self.charge_start is not None:
            elapsed = (pygame.time.get_ticks() - self.charge_start) / 1000.0
            self.charge_ratio = min(elapsed / MAX_CHARGE_TIME, 1.0)
            if elapsed > MAX_CHARGE_TIME:
                self.abandon_current_cast()
                return

        if self.phase == "move_anim":
            self.update_move()
        elif self.phase == "attack_anim":
            self.update_projectile()

        if self.hit_flash > 0:
            self.hit_flash -= 1
        if self.explosion is not None:
            self.explosion.frames_left -= 1
            if self.explosion.frames_left <= 0:
                self.explosion = None

    def start_move_cast(self) -> None:
        player = self.active_player
        angle = self.get_cast_angle(player)
        charge = max(self.charge_ratio, 0.05)
        speed = charge * MOVE_MAX_SPEED

        predicted_distance = speed * speed / GRAVITY * abs(math.sin(2 * angle))
        noisy_angle, noisy_speed = self.apply_move_noise(angle, speed, predicted_distance, player)

        self.moving_player = self.active_idx
        self.move_velocity = [noisy_speed * math.cos(noisy_angle), -noisy_speed * math.sin(noisy_angle)]
        self.move_path = [(player.x, player.y)]
        self.phase = "move_anim"
        self.phase_message = "Movement spell is resolving..."
        self.last_event = f"{player.name} casts movement magic."

    def abandon_current_cast(self) -> None:
        player = self.active_player
        abandoned_phase = self.phase
        self.charge_start = None
        self.locked_aim_angle = None
        self.charge_ratio = 0.0

        if abandoned_phase == "move_aim":
            self.phase = "attack_aim"
            self.phase_message = "Attack Cast: aim with mouse, hold SPACE to charge, release to fire"
            self.last_event = f"{player.name} overcharges movement magic and skips movement."
        elif abandoned_phase == "attack_aim":
            self.last_event = f"{player.name} overcharges attack magic and loses the shot."
            self.check_end_or_next_turn()

    def apply_move_noise(
        self, angle: float, speed: float, predicted_distance: float, player: Player
    ) -> tuple[float, float]:
        if predicted_distance <= player.precision_range:
            return angle, speed

        excess = min(predicted_distance - player.precision_range, player.effective_range)
        noise_scale = (excess / player.effective_range) * player.stability
        noisy_angle = angle + random.uniform(-noise_scale, noise_scale)
        noisy_speed = speed * random.uniform(1.0 - noise_scale, 1.0 + noise_scale)
        return noisy_angle, max(noisy_speed, 2.0)

    def update_move(self) -> None:
        player = self.players[self.moving_player]
        previous_x = player.x
        previous_y = player.y
        player.x += self.move_velocity[0]
        player.y += self.move_velocity[1]
        self.move_path.append((player.x, player.y))

        if player.x < PLAYER_RADIUS:
            player.x = PLAYER_RADIUS
            self.move_velocity[0] *= -0.25
        if player.x > WIDTH - PLAYER_RADIUS:
            player.x = WIDTH - PLAYER_RADIUS
            self.move_velocity[0] *= -0.25

        landed = self.resolve_player_platform_collision(previous_x, previous_y, player)
        if landed:
            self.moving_player = None
            self.phase = "attack_aim"
            self.phase_message = "Attack Cast: aim with mouse, hold SPACE to charge, release to fire"
            self.last_event = f"{player.name} lands and prepares a ranged spell."
            return

        self.move_velocity[1] += GRAVITY

    def resolve_player_platform_collision(self, previous_x: float, previous_y: float, player: Player) -> bool:
        previous_left = previous_x - PLAYER_RADIUS
        previous_right = previous_x + PLAYER_RADIUS
        previous_top = previous_y - PLAYER_RADIUS
        previous_bottom = previous_y + PLAYER_RADIUS
        current_left = player.x - PLAYER_RADIUS
        current_right = player.x + PLAYER_RADIUS
        current_top = player.y - PLAYER_RADIUS
        current_bottom = player.y + PLAYER_RADIUS

        for platform in PLATFORMS:
            horizontal_overlap = current_right > platform.left and current_left < platform.right
            vertical_overlap = current_bottom > platform.top and current_top < platform.bottom

            if self.move_velocity[1] >= 0 and horizontal_overlap:
                lands_on_top = previous_bottom <= platform.top <= current_bottom
                if lands_on_top:
                    player.y = platform.top - PLAYER_RADIUS
                    self.move_velocity = [0.0, 0.0]
                    return True

            if platform is not PLATFORMS[-1] and self.move_velocity[1] < 0 and horizontal_overlap:
                hits_bottom = previous_top >= platform.bottom >= current_top
                if hits_bottom:
                    player.y = platform.bottom + PLAYER_RADIUS
                    self.move_velocity[1] = 0.0
                    return False

            if platform is not PLATFORMS[-1] and vertical_overlap:
                moving_right_into_wall = self.move_velocity[0] > 0 and previous_right <= platform.left <= current_right
                moving_left_into_wall = self.move_velocity[0] < 0 and previous_left >= platform.right >= current_left

                if moving_right_into_wall:
                    player.x = platform.left - PLAYER_RADIUS
                    self.move_velocity[0] *= -0.2
                elif moving_left_into_wall:
                    player.x = platform.right + PLAYER_RADIUS
                    self.move_velocity[0] *= -0.2

        return False

    def start_attack_cast(self) -> None:
        player = self.active_player
        angle = self.get_cast_angle(player)
        charge = max(self.charge_ratio, 0.05)
        speed = charge * ATTACK_MAX_SPEED
        jitter = (charge**1.4) * player.stability * 0.35
        angle += random.uniform(-jitter, jitter)
        speed *= random.uniform(1.0 - jitter, 1.0 + jitter)

        self.projectile = Projectile(
            x=player.x,
            y=player.y - PLAYER_RADIUS * 0.5,
            vx=speed * math.cos(angle),
            vy=-speed * math.sin(angle),
            owner=self.active_idx,
            color=PROJECTILE_COLORS[self.active_idx],
        )
        self.projectile_path = [(self.projectile.x, self.projectile.y)]
        self.phase = "attack_anim"
        self.phase_message = "Ranged spell is flying..."
        self.last_event = f"{player.name} fires a magic projectile."

    def update_projectile(self) -> None:
        if self.projectile is None:
            return

        projectile = self.projectile
        target = self.players[1 - projectile.owner]
        projectile.x += projectile.vx
        projectile.y += projectile.vy
        projectile.vy += GRAVITY
        projectile.age += 1
        self.projectile_path.append((projectile.x, projectile.y))

        dist = math.hypot(projectile.x - target.x, projectile.y - target.y)
        if dist <= PROJECTILE_RADIUS + PLAYER_RADIUS:
            self.explode_projectile(projectile.x, projectile.y, "direct_hit")
            return

        if self.projectile_hits_platform(projectile.x, projectile.y):
            self.explode_projectile(projectile.x, projectile.y, "terrain")
            return

        out_of_bounds = (
            projectile.x < -80
            or projectile.x > WIDTH + 80
            or projectile.y > HEIGHT + 80
            or projectile.age > 220
        )
        if out_of_bounds:
            self.last_event = f"{self.players[projectile.owner].name}'s spell misses."
            self.projectile = None
            self.check_end_or_next_turn()

    def projectile_hits_platform(self, x: float, y: float) -> bool:
        for platform in [*PLATFORMS, *PROJECTILE_BLOCKERS]:
            closest_x = max(platform.left, min(x, platform.right))
            closest_y = max(platform.top, min(y, platform.bottom))
            if math.hypot(x - closest_x, y - closest_y) <= PROJECTILE_RADIUS:
                return True
        return False

    def explode_projectile(self, x: float, y: float, reason: str) -> None:
        projectile = self.projectile
        if projectile is None:
            return

        caster = self.players[projectile.owner]
        target = self.players[1 - projectile.owner]
        self.explosion = Explosion(x=x, y=y, color=projectile.color)
        dist_to_target = math.hypot(x - target.x, y - target.y)
        dist_to_caster = math.hypot(x - caster.x, y - caster.y)
        direct_hit = reason == "direct_hit"
        damage = self.calculate_explosion_damage(dist_to_target, direct_hit)
        self_damage = self.calculate_self_damage(dist_to_caster)
        hit = damage > 0
        self_hit = self_damage > 0

        if hit:
            target.hp = max(0, target.hp - damage)
            self.hit_flash = 12
            hit_type = "directly hits" if direct_hit else "splashes"
            self.last_event = f"{caster.name}'s spell {hit_type} {target.name} for {damage} damage."
        elif reason == "terrain":
            self.last_event = f"{caster.name}'s spell explodes on terrain."
        else:
            self.last_event = f"{caster.name}'s spell explodes but misses."

        if self_hit:
            caster.hp = max(0, caster.hp - self_damage)
            self.last_event += f" Self-damage: {self_damage}."

        self.projectile = None
        self.check_end_or_next_turn()

    def calculate_explosion_damage(self, dist_to_target: float, direct_hit: bool) -> int:
        if direct_hit:
            return DIRECT_HIT_DAMAGE

        damage_radius = AOE_RADIUS + PLAYER_RADIUS
        if dist_to_target > damage_radius:
            return 0

        ratio = 1.0 - dist_to_target / damage_radius
        return max(MIN_SPLASH_DAMAGE, round(DIRECT_HIT_DAMAGE * ratio))

    def calculate_self_damage(self, dist_to_caster: float) -> int:
        splash_damage = self.calculate_explosion_damage(dist_to_caster, direct_hit=False)
        if splash_damage <= 0:
            return 0
        return max(1, round(splash_damage * SELF_DAMAGE_SCALE))

    def check_end_or_next_turn(self) -> None:
        if self.opponent.hp <= 0:
            self.winner = self.active_idx
            self.phase = "game_over"
            self.phase_message = f"{self.active_player.name} wins!"
            return

        if self.active_idx == 1:
            self.turn_count += 1
        if self.turn_count > MAX_TURNS:
            self.winner = 0 if self.players[0].hp >= self.players[1].hp else 1
            self.phase = "game_over"
            self.phase_message = f"Turn limit reached. {self.players[self.winner].name} wins by HP."
            return

        self.active_idx = 1 - self.active_idx
        self.phase = "move_aim"
        self.phase_message = "Move Cast: aim with mouse, hold SPACE to charge, release to jump"

    def get_aim_angle(self, player: Player) -> float:
        mx, my = pygame.mouse.get_pos()
        dx = mx - player.x
        dy = player.y - my
        angle = math.atan2(dy, dx)
        return max(math.radians(8), min(math.radians(172), angle))

    def get_cast_angle(self, player: Player) -> float:
        if self.locked_aim_angle is not None:
            return self.locked_aim_angle
        return self.get_aim_angle(player)

    def get_predicted_path(self, player: Player, mode: str) -> list[tuple[float, float]]:
        angle = self.get_cast_angle(player)
        charge = max(self.charge_ratio, 0.12)
        max_speed = MOVE_MAX_SPEED if mode == "move" else ATTACK_MAX_SPEED
        speed = charge * max_speed
        vx = speed * math.cos(angle)
        vy = -speed * math.sin(angle)
        x = player.x
        y = player.y - (PLAYER_RADIUS * 0.5 if mode == "attack" else 0)
        path = []

        for _ in range(100):
            previous_x = x
            previous_y = y
            x += vx
            y += vy
            path.append((x, y))
            if mode == "move" and self.path_hits_platform(previous_x, previous_y, x, y, vx, vy):
                break
            if mode == "attack" and self.projectile_hits_platform(x, y):
                break
            vy += GRAVITY
            if mode == "attack" and (x < -60 or x > WIDTH + 60 or y > HEIGHT + 60):
                break
        return path

    def path_hits_platform(
        self,
        previous_x: float,
        previous_y: float,
        current_x: float,
        current_y: float,
        vx: float,
        vy: float,
    ) -> bool:
        previous_left = previous_x - PLAYER_RADIUS
        previous_right = previous_x + PLAYER_RADIUS
        previous_top = previous_y - PLAYER_RADIUS
        previous_bottom = previous_y + PLAYER_RADIUS
        current_left = current_x - PLAYER_RADIUS
        current_right = current_x + PLAYER_RADIUS
        current_top = current_y - PLAYER_RADIUS
        current_bottom = current_y + PLAYER_RADIUS

        for platform in PLATFORMS:
            horizontal_overlap = current_right > platform.left and current_left < platform.right
            vertical_overlap = current_bottom > platform.top and current_top < platform.bottom
            hits_top = vy >= 0 and horizontal_overlap and previous_bottom <= platform.top <= current_bottom

            if hits_top:
                return True

            if platform is PLATFORMS[-1]:
                continue

            hits_bottom = vy < 0 and horizontal_overlap and previous_top >= platform.bottom >= current_top
            hits_side = vertical_overlap and (
                (vx > 0 and previous_right <= platform.left <= current_right)
                or (vx < 0 and previous_left >= platform.right >= current_left)
            )

            if hits_bottom or hits_side:
                return True
        return False

    def draw(self) -> None:
        self.screen.fill(BG_COLOR)
        self.draw_arena()
        self.draw_paths()
        self.draw_players()
        self.draw_projectile()
        self.draw_explosion()
        self.draw_ui()
        pygame.display.flip()

    def draw_arena(self) -> None:
        for x in range(0, WIDTH, 80):
            pygame.draw.line(self.screen, (34, 37, 50), (x, 0), (x, GROUND_Y), 1)
        for y in range(80, GROUND_Y, 80):
            pygame.draw.line(self.screen, (34, 37, 50), (0, y), (WIDTH, y), 1)

        for platform in PLATFORMS[:-1]:
            pygame.draw.rect(self.screen, PLATFORM_COLOR, platform, border_radius=4)
            pygame.draw.line(
                self.screen,
                PLATFORM_EDGE_COLOR,
                (platform.left, platform.top),
                (platform.right, platform.top),
                3,
            )

        if self.show_projectile_blockers:
            for blocker in PROJECTILE_BLOCKERS:
                debug_surface = pygame.Surface((blocker.width, blocker.height), pygame.SRCALPHA)
                debug_surface.fill((*PROJECTILE_BLOCKER_COLOR, 95))
                self.screen.blit(debug_surface, (blocker.left, blocker.top))
                pygame.draw.rect(self.screen, PROJECTILE_BLOCKER_COLOR, blocker, 1)

        ground = PLATFORMS[-1]
        pygame.draw.rect(self.screen, GROUND_COLOR, ground)
        pygame.draw.line(self.screen, (120, 112, 105), (0, GROUND_Y), (WIDTH, GROUND_Y), 3)

    def draw_paths(self) -> None:
        if self.phase in {"move_aim", "attack_aim"}:
            mode = "move" if self.phase == "move_aim" else "attack"
            path = self.get_predicted_path(self.active_player, mode)
            color = (110, 205, 255) if mode == "move" else (255, 205, 105)
            self.draw_dotted_path(path, color)
            self.draw_aim_line(color)

        if len(self.move_path) > 1:
            pygame.draw.lines(self.screen, (110, 205, 255), False, self.move_path[-80:], 3)
        if len(self.projectile_path) > 1:
            pygame.draw.lines(self.screen, (255, 205, 105), False, self.projectile_path[-120:], 3)

    def draw_dotted_path(self, path: list[tuple[float, float]], color: tuple[int, int, int]) -> None:
        for idx, point in enumerate(path[::5]):
            radius = 3 if idx % 2 == 0 else 2
            pygame.draw.circle(self.screen, color, (int(point[0]), int(point[1])), radius)

    def draw_aim_line(self, color: tuple[int, int, int]) -> None:
        player = self.active_player
        angle = self.get_cast_angle(player)
        length = 70 + 70 * self.charge_ratio
        end_x = player.x + math.cos(angle) * length
        end_y = player.y - math.sin(angle) * length
        pygame.draw.line(self.screen, color, player.pos, (int(end_x), int(end_y)), 4)

    def draw_players(self) -> None:
        for idx, player in enumerate(self.players):
            is_active = idx == self.active_idx and self.winner is None
            if self.hit_flash and idx != self.active_idx:
                pygame.draw.circle(self.screen, (255, 245, 120), player.pos, PLAYER_RADIUS + 13)

            pygame.draw.circle(self.screen, player.color, player.pos, PLAYER_RADIUS)
            pygame.draw.circle(self.screen, (245, 245, 255), player.pos, PLAYER_RADIUS, 2)

            if is_active:
                pygame.draw.circle(self.screen, (255, 255, 255), player.pos, PLAYER_RADIUS + 6, 2)

            name_label = self.small_font.render(player.name, True, TEXT_COLOR)
            self.screen.blit(name_label, (player.x - name_label.get_width() / 2, player.y + 30))
            self.draw_hp_bar(player, int(player.x - 50), int(player.y - 55))

    def draw_hp_bar(self, player: Player, x: int, y: int) -> None:
        width = 100
        height = 10
        pygame.draw.rect(self.screen, (50, 50, 60), (x, y, width, height))
        fill = int(width * player.hp / MAX_HP)
        pygame.draw.rect(self.screen, (80, 235, 120), (x, y, fill, height))
        pygame.draw.rect(self.screen, (230, 230, 230), (x, y, width, height), 1)

    def draw_projectile(self) -> None:
        if self.projectile is None:
            return
        p = self.projectile
        pygame.draw.circle(self.screen, p.color, (int(p.x), int(p.y)), PROJECTILE_RADIUS)

    def draw_explosion(self) -> None:
        if self.explosion is None:
            return
        progress = self.explosion.frames_left / EXPLOSION_FRAMES
        radius = int(AOE_RADIUS * (1.25 - 0.25 * progress))
        alpha = int(180 * progress)
        surface_size = radius * 2 + 8
        surface = pygame.Surface((surface_size, surface_size), pygame.SRCALPHA)
        center = surface_size // 2
        pygame.draw.circle(surface, (*self.explosion.color, alpha), (center, center), radius)
        pygame.draw.circle(surface, (255, 255, 255, alpha), (center, center), AOE_RADIUS, 2)
        self.screen.blit(surface, (self.explosion.x - center, self.explosion.y - center))

    def draw_ui(self) -> None:
        self.draw_top_panel()
        self.draw_charge_bar()
        self.draw_help()

        if self.winner is not None:
            overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 120))
            self.screen.blit(overlay, (0, 0))
            msg = self.big_font.render(self.phase_message, True, (255, 245, 180))
            hint = self.font.render("Press R to restart or ESC to quit", True, TEXT_COLOR)
            self.screen.blit(msg, (WIDTH / 2 - msg.get_width() / 2, HEIGHT / 2 - 30))
            self.screen.blit(hint, (WIDTH / 2 - hint.get_width() / 2, HEIGHT / 2 + 15))

    def draw_top_panel(self) -> None:
        panel = pygame.Surface((WIDTH, 92), pygame.SRCALPHA)
        panel.fill((10, 12, 20, 205))
        self.screen.blit(panel, (0, 0))

        active = self.active_player
        title = f"Turn {self.turn_count}/{MAX_TURNS} | Active: {active.name}"
        phase = self.phase_message
        event = self.last_event

        self.screen.blit(self.big_font.render(title, True, active.color), (24, 14))
        self.screen.blit(self.font.render(phase, True, TEXT_COLOR), (24, 50))
        self.screen.blit(self.font.render(event, True, MUTED_TEXT), (620, 50))

    def draw_charge_bar(self) -> None:
        if self.phase not in {"move_aim", "attack_aim"}:
            return
        x, y = 24, HEIGHT - 54
        w, h = 280, 18
        label = "Move Charge" if self.phase == "move_aim" else "Attack Charge"
        self.screen.blit(self.font.render(label, True, TEXT_COLOR), (x, y - 25))
        pygame.draw.rect(self.screen, (55, 58, 72), (x, y, w, h))
        fill_color = (110, 205, 255) if self.phase == "move_aim" else (255, 205, 105)
        pygame.draw.rect(self.screen, fill_color, (x, y, int(w * self.charge_ratio), h))
        pygame.draw.rect(self.screen, (230, 230, 230), (x, y, w, h), 1)

    def draw_help(self) -> None:
        help_lines = [
            "Mouse: aim direction",
            "Hold/release SPACE: charge and cast",
            "R: restart",
            "ESC: quit",
        ]
        x = WIDTH - 230
        y = HEIGHT - 118
        for idx, line in enumerate(help_lines):
            self.screen.blit(self.small_font.render(line, True, MUTED_TEXT), (x, y + idx * 22))

    def quit(self) -> None:
        pygame.quit()
        sys.exit(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Play the Jump-Tactics Duel prototype.")
    parser.add_argument(
        "--show-projectile-blockers",
        action="store_true",
        help="Show debug rectangles for projectile-only hidden blockers.",
    )
    args = parser.parse_args()
    JumpTacticsDuel(show_projectile_blockers=args.show_projectile_blockers).run()
