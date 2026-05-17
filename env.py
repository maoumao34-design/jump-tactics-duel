import math
import copy
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces


WIDTH = 1200
HEIGHT = 720
GROUND_Y = HEIGHT - 86
GRAVITY = 0.55

MOVE_MAX_SPEED = 18.0
ATTACK_MAX_SPEED = 22.0
PLAYER_RADIUS = 11
PROJECTILE_RADIUS = 8
AOE_RADIUS = 56
DIRECT_HIT_DAMAGE = 30
MIN_SPLASH_DAMAGE = 5
SELF_DAMAGE_SCALE = 0.4
NEAR_MISS_RADIUS = AOE_RADIUS * 3.0
MISS_MAX_DISTANCE = 800.0
NEAR_MISS_REWARD_SCALE = 2.0
BLUE_SELF_DAMAGE_ATTACK_WEIGHT = 1.0
BLUE_SELF_DAMAGE_MOVE_CREDIT_WEIGHT = 3.0
ATTACK_STEP_PENALTY = -0.05
DAMAGE_REWARD_SCALE = 1.0
BLUE_NO_DAMAGE_PENALTY = -4.0
BLUE_OUT_OF_BOUNDS_OR_EXPIRED_PENALTY = 0.0
BLUE_TERRAIN_MISS_PENALTY = -2.0
WIN_BASE_REWARD = 20.0
WIN_HP_REWARD_SCALE = 0.3
LOSS_BASE_PENALTY = -20.0
LOSS_OPPONENT_HP_PENALTY_SCALE = 0.3
MAX_HP = 100
MAX_TURNS = 30

MOVE_ANGLES = np.radians([20, 45, 60, 70, 80, 100, 110, 120, 135, 160])
MOVE_CHARGES = np.array([0.2, 0.35, 0.5, 0.65, 0.8, 0.95], dtype=np.float32)
ATTACK_ANGLES = np.radians([20, 45, 60, 70, 80, 100, 110, 120, 135, 160])
ATTACK_CHARGES = np.array([0.2, 0.35, 0.5, 0.65, 0.8, 0.95], dtype=np.float32)
NUM_MOVE_ACTIONS = len(MOVE_ANGLES) * len(MOVE_CHARGES)
NUM_ATTACK_ACTIONS = len(ATTACK_ANGLES) * len(ATTACK_CHARGES)
NUM_FULL_ACTIONS = NUM_MOVE_ACTIONS * NUM_ATTACK_ACTIONS
# 默认 scripted 对手每阶段随机子集搜索规模（可被环境构造参数覆盖）。
SCRIPTED_SEARCH_SIZE = 30
MOVE_PHASE = "move"
ATTACK_PHASE = "attack"
FULL_STAGE = "full"
SHOOTING_STAGE = "shooting"
SHOOTING_SCENARIO_MIXED = "mixed"
SHOOTING_SCENARIO_LONG_RANGE = "long_range"
LONG_RANGE_DIRECTION_RANDOM = "random"
LONG_RANGE_DIRECTION_BLUE_LEFT = "blue_left"
LONG_RANGE_DIRECTION_BLUE_RIGHT = "blue_right"


@dataclass(frozen=True)
class Platform:
    left: float
    top: float
    width: float
    height: float

    @property
    def right(self) -> float:
        return self.left + self.width

    @property
    def bottom(self) -> float:
        return self.top + self.height

    @property
    def centerx(self) -> float:
        return self.left + self.width / 2


@dataclass
class PlayerState:
    x: float
    y: float
    hp: int = MAX_HP
    precision_range: float = 120.0
    effective_range: float = 270.0
    stability: float = 0.18


PLATFORMS = [
    Platform(80, 600, 105, 32),
    Platform(205, 555, 105, 32),
    Platform(330, 510, 105, 32),
    Platform(455, 465, 105, 32),
    Platform(560, 420, 80, 32),
    Platform(640, 465, 105, 32),
    Platform(765, 510, 105, 32),
    Platform(890, 555, 105, 32),
    Platform(1015, 600, 105, 32),
    Platform(0, GROUND_Y, WIDTH, HEIGHT - GROUND_Y),
]

PROJECTILE_BLOCKERS = [
    blocker
    for platform in PLATFORMS[:-1]
    for blocker in (Platform(platform.left, platform.bottom, platform.width, 45),)
]


class JumpTacticsDuelEnv(gym.Env):
    """Gymnasium training environment for the Jump-Tactics Duel prototype."""

    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(
        self,
        opponent_policy: str = "random",
        opponent_randomness: float = 0.0,
        training_stage: str = FULL_STAGE,
        shooting_scenario: str = SHOOTING_SCENARIO_MIXED,
        long_range_ratio: float = 0.0,
        long_range_direction: str = LONG_RANGE_DIRECTION_RANDOM,
        render_mode: str | None = None,
        swap_sides: bool = False,
        opponent_moves_first: bool = False,
        scripted_move_search_size: int | None = None,
        scripted_attack_search_size: int | None = None,
        scripted_red_attack_pick: str = "search",
    ):
        super().__init__()
        if opponent_policy not in {"random", "scripted", "selfplay", "human"}:
            raise ValueError(f"Unsupported opponent_policy: {opponent_policy}")
        self.opponent_policy = opponent_policy
        self._opponent_model = None
        self._frozen_attack_model = None
        self.opponent_randomness = float(np.clip(opponent_randomness, 0.0, 1.0))
        if training_stage not in {FULL_STAGE, SHOOTING_STAGE}:
            raise ValueError(f"Unsupported training_stage: {training_stage}")
        self.training_stage = training_stage
        if shooting_scenario not in {SHOOTING_SCENARIO_MIXED, SHOOTING_SCENARIO_LONG_RANGE}:
            raise ValueError(f"Unsupported shooting_scenario: {shooting_scenario}")
        self.shooting_scenario = shooting_scenario
        self.long_range_ratio = float(np.clip(long_range_ratio, 0.0, 1.0))
        if long_range_direction not in {
            LONG_RANGE_DIRECTION_RANDOM,
            LONG_RANGE_DIRECTION_BLUE_LEFT,
            LONG_RANGE_DIRECTION_BLUE_RIGHT,
        }:
            raise ValueError(f"Unsupported long_range_direction: {long_range_direction}")
        self.long_range_direction = long_range_direction
        self.render_mode = render_mode
        self.swap_sides = bool(swap_sides)
        self.opponent_moves_first = bool(opponent_moves_first)

        sms = SCRIPTED_SEARCH_SIZE if scripted_move_search_size is None else int(scripted_move_search_size)
        sas = SCRIPTED_SEARCH_SIZE if scripted_attack_search_size is None else int(scripted_attack_search_size)
        self._scripted_move_search_size = int(np.clip(sms, 1, NUM_MOVE_ACTIONS))
        self._scripted_attack_search_size = int(np.clip(sas, 1, NUM_ATTACK_ACTIONS))
        if scripted_red_attack_pick not in {"search", "uniform"}:
            raise ValueError(f"Unsupported scripted_red_attack_pick: {scripted_red_attack_pick}")
        self._scripted_red_attack_pick = scripted_red_attack_pick

        self.num_actions = NUM_ATTACK_ACTIONS
        self.action_space = spaces.Discrete(self.num_actions)
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(13,), dtype=np.float32)

        self.players: list[PlayerState] = []
        self.turn_count = 1
        self.phase = MOVE_PHASE
        self.last_info: dict = {}
        self._human_red_cached_move: dict | None = None

    def _sample_scripted_candidate_actions(self, num_actions: int, cap: int) -> list[int]:
        """从 num_actions 个离散 id 中无放回均匀抽取 cap 个，供 scripted 搜索（显式 arange，避免 choice(int) 版本差异）。"""
        cap = int(np.clip(cap, 1, num_actions))
        if num_actions <= cap:
            return list(range(num_actions))
        picked = self.np_random.choice(np.arange(num_actions, dtype=np.int64), size=cap, replace=False)
        return [int(x) for x in picked]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.training_stage == SHOOTING_STAGE:
            return self._reset_shooting_stage()

        left_spawn = PLATFORMS[0]
        right_spawn = PLATFORMS[8]
        if self.swap_sides:
            self.players = [
                PlayerState(right_spawn.centerx, right_spawn.top - PLAYER_RADIUS),
                PlayerState(left_spawn.centerx, left_spawn.top - PLAYER_RADIUS),
            ]
        else:
            self.players = [
                PlayerState(left_spawn.centerx, left_spawn.top - PLAYER_RADIUS),
                PlayerState(right_spawn.centerx, right_spawn.top - PLAYER_RADIUS),
            ]
        self.turn_count = 1
        self.phase = MOVE_PHASE
        self.last_info = {}
        self._human_red_cached_move = None
        info: dict = {}
        if self.opponent_moves_first:
            if self.opponent_policy != "human":
                red_open = self._execute_opponent_turn(1)
                info["opening_red_result"] = red_open
        info["scripted_move_search_size"] = self._scripted_move_search_size
        info["scripted_attack_search_size"] = self._scripted_attack_search_size
        info["scripted_red_attack_pick"] = self._scripted_red_attack_pick
        info["red_attack_scripted_search"] = self._frozen_attack_model is None
        return self._get_obs(), info

    def _reset_shooting_stage(self):
        use_long_range = self._use_long_range_shooting_spawn()
        if use_long_range:
            blue, red = self._long_range_shooting_spawns()
        else:
            blue = self._random_platform_spawn()
            red = self._random_platform_spawn()

        for _ in range(20):
            if math.hypot(red.x - blue.x, red.y - blue.y) > PLAYER_RADIUS * 2:
                break
            if use_long_range:
                blue, red = self._long_range_shooting_spawns()
            else:
                red = self._random_platform_spawn()

        self.players = [blue, red]
        self.turn_count = 1
        self.phase = ATTACK_PHASE
        self.last_info = {}
        self._human_red_cached_move = None
        return self._get_obs(), {
            "scripted_move_search_size": self._scripted_move_search_size,
            "scripted_attack_search_size": self._scripted_attack_search_size,
            "scripted_red_attack_pick": self._scripted_red_attack_pick,
            "red_attack_scripted_search": self._frozen_attack_model is None,
        }

    def _use_long_range_shooting_spawn(self) -> bool:
        if self.shooting_scenario == SHOOTING_SCENARIO_LONG_RANGE:
            return True
        return bool(self.np_random.random() < self.long_range_ratio)

    def _random_platform_spawn(self) -> PlayerState:
        platform_idx = int(self.np_random.integers(len(PLATFORMS) - 1))
        return self._spawn_on_platform(platform_idx)

    def _long_range_shooting_spawns(self) -> tuple[PlayerState, PlayerState]:
        left_platforms = [0, 1, 2, 3]
        right_platforms = [5, 6, 7, 8]
        left_spawn = self._spawn_on_platform(int(self.np_random.choice(left_platforms)))
        right_spawn = self._spawn_on_platform(int(self.np_random.choice(right_platforms)))
        if self.long_range_direction == LONG_RANGE_DIRECTION_BLUE_LEFT:
            return left_spawn, right_spawn
        if self.long_range_direction == LONG_RANGE_DIRECTION_BLUE_RIGHT:
            return right_spawn, left_spawn
        if self.np_random.random() < 0.5:
            return left_spawn, right_spawn
        return right_spawn, left_spawn

    def _spawn_on_platform(self, platform_idx: int) -> PlayerState:
        platform = PLATFORMS[platform_idx]
        x = float(self.np_random.uniform(platform.left + PLAYER_RADIUS, platform.right - PLAYER_RADIUS))
        y = platform.top - PLAYER_RADIUS
        return PlayerState(x, y)

    def step(self, action):
        action = int(action)
        if self._frozen_attack_model is not None:
            return self._step_frozen_attack(action)
        if self.phase == MOVE_PHASE:
            return self._step_move_phase(action)
        return self._step_attack_phase(action)

    def _step_frozen_attack(self, action: int):
        """PPO 只控制移动，射击由冻结模型自动执行。"""
        move_result = self._execute_move_action(0, action)

        obs_attack = self._get_obs_for_player(0, ATTACK_PHASE)
        attack_action, _ = self._frozen_attack_model.predict(obs_attack, deterministic=True)
        attack_action = int(attack_action)

        return self._step_attack_phase_internal(move_result, attack_action)

    def _step_move_phase(self, action: int):
        move_result = self._execute_move_action(0, action)
        self.phase = ATTACK_PHASE
        self.last_info = self._build_info(
            completed_phase=MOVE_PHASE,
            blue_move_result=move_result,
            blue_result=None,
            red_result=None,
            reward_components={
                "move_phase_reward": 0.0,
                "attack_reward": 0.0,
                "move_credit_reward": 0.0,
                "terminal_reward": 0.0,
                "timeout_reward": 0.0,
            },
        )
        return self._get_obs(), 0.0, False, False, self.last_info

    def _step_attack_phase(self, action: int):
        return self._step_attack_phase_internal(None, action)

    def _step_attack_phase_internal(self, blue_move_result: dict | None, attack_action: int):
        blue_result = self._execute_attack_action(0, attack_action)
        terminal_reward = 0.0
        timeout_reward = 0.0
        terminated = self._is_terminal() or self.training_stage == SHOOTING_STAGE
        truncated = False

        red_result = None
        if not terminated:
            if self.opponent_policy == "human":
                red_result = None
            else:
                red_result = self._execute_opponent_turn(player_idx=1)
                terminated = self._is_terminal()

        if terminated and self.training_stage == FULL_STAGE:
            if self.players[1].hp <= 0:
                terminal_reward += WIN_BASE_REWARD + self.players[0].hp * WIN_HP_REWARD_SCALE
            if self.players[0].hp <= 0:
                terminal_reward += LOSS_BASE_PENALTY - self.players[1].hp * LOSS_OPPONENT_HP_PENALTY_SCALE

        if not terminated:
            if self.opponent_policy != "human":
                self.turn_count += 1
                truncated = self.turn_count > MAX_TURNS

        if truncated:
            hp_diff = self.players[0].hp - self.players[1].hp
            timeout_reward = float(np.clip(hp_diff / 10.0, -10.0, 10.0))

        self.phase = MOVE_PHASE

        if self._frozen_attack_model is not None:
            blue_damage = blue_result.get("damage", 0)
            red_damage = red_result.get("damage", 0) if red_result else 0
            net_damage_reward = float(blue_damage - red_damage)
            reward_components = {
                "move_phase_reward": 0.0,
                "net_damage_reward": net_damage_reward,
                "terminal_reward": terminal_reward,
                "timeout_reward": timeout_reward,
            }
        else:
            attack_reward = self._shape_attack_reward(blue_result)
            move_credit_reward = self._shape_blue_self_damage_move_credit(blue_result)
            if red_result is not None:
                move_credit_reward += self._shape_defense_reward(red_result)
            reward_components = {
                "move_phase_reward": 0.0,
                "attack_reward": attack_reward,
                "move_credit_reward": move_credit_reward,
                "terminal_reward": terminal_reward,
                "timeout_reward": timeout_reward,
            }
        reward = sum(reward_components.values())
        self.last_info = self._build_info(
            completed_phase=ATTACK_PHASE,
            blue_move_result=blue_move_result,
            blue_result=blue_result,
            red_result=red_result,
            reward_components=reward_components,
        )
        return self._get_obs(), float(reward), terminated, truncated, self.last_info

    def human_red_move_only(self, move_action: int) -> dict:
        """人类红方：仅执行移动（第一次蓄力松开后调用）。射击前必须调用。"""
        if self.opponent_policy != "human":
            raise RuntimeError("human_red_move_only 仅在 opponent_policy='human' 时可用")
        move_result = self._execute_move_action(1, int(move_action))
        self._human_red_cached_move = {
            "move_path": move_result.get("move_path") or [],
            "final_position": move_result.get("final_position"),
        }
        return move_result

    def human_red_cache_stationary_for_attack(self) -> None:
        """移动阶段过载放弃：不执行位移，仅缓存原地占位以便进入攻击蓄力。"""
        if self.opponent_policy != "human":
            raise RuntimeError("human_red_cache_stationary_for_attack 仅在 opponent_policy='human' 时可用")
        rx, ry = self.players[1].x, self.players[1].y
        self._human_red_cached_move = {"move_path": [(rx, ry)], "final_position": (rx, ry)}

    def human_red_attack_only(self, attack_action: int):
        """在红方已执行 human_red_move_only 后调用，完成射击与回合结算。"""
        if self.opponent_policy != "human":
            raise RuntimeError("human_red_attack_only 仅在 opponent_policy='human' 时可用")
        if self._human_red_cached_move is None:
            raise RuntimeError("必须先调用 human_red_move_only")
        attack_result = self._execute_attack_action(1, int(attack_action))
        mv = self._human_red_cached_move
        attack_result["move_path"] = mv.get("move_path") or []
        attack_result["final_position"] = mv.get("final_position") or (self.players[1].x, self.players[1].y)
        self._human_red_cached_move = None

        terminal_reward = 0.0
        timeout_reward = 0.0
        terminated = self._is_terminal()
        truncated = False

        if terminated and self.training_stage == FULL_STAGE:
            if self.players[1].hp <= 0:
                terminal_reward += WIN_BASE_REWARD + self.players[0].hp * WIN_HP_REWARD_SCALE
            if self.players[0].hp <= 0:
                terminal_reward += LOSS_BASE_PENALTY - self.players[1].hp * LOSS_OPPONENT_HP_PENALTY_SCALE

        if not terminated:
            self.turn_count += 1
            truncated = self.turn_count > MAX_TURNS

        if truncated:
            hp_diff = self.players[0].hp - self.players[1].hp
            timeout_reward = float(np.clip(hp_diff / 10.0, -10.0, 10.0))

        self.phase = MOVE_PHASE
        reward_components = {
            "move_phase_reward": 0.0,
            "net_damage_reward": 0.0,
            "terminal_reward": terminal_reward,
            "timeout_reward": timeout_reward,
        }
        self.last_info = self._build_info(
            completed_phase=ATTACK_PHASE,
            blue_move_result=None,
            blue_result=None,
            red_result=attack_result,
            reward_components=reward_components,
        )
        reward = float(terminal_reward + timeout_reward)
        return self._get_obs(), reward, terminated, truncated, self.last_info

    def human_red_skip_attack_after_move(self) -> tuple:
        """攻击阶段过载放弃发射：不执行弹道，仍结束本回合。"""
        if self.opponent_policy != "human":
            raise RuntimeError("human_red_skip_attack_after_move 仅在 opponent_policy='human' 时可用")
        if self._human_red_cached_move is None:
            raise RuntimeError("必须先调用 human_red_move_only")
        mv = self._human_red_cached_move
        self._human_red_cached_move = None
        rx, ry = self.players[1].x, self.players[1].y
        red_result = {
            "move_path": mv.get("move_path") or [],
            "projectile_path": [],
            "damage": 0,
            "self_damage": 0,
            "terrain_hit": False,
            "direct_hit": False,
            "final_position": (rx, ry),
        }

        terminal_reward = 0.0
        timeout_reward = 0.0
        terminated = self._is_terminal()
        truncated = False
        if terminated and self.training_stage == FULL_STAGE:
            if self.players[1].hp <= 0:
                terminal_reward += WIN_BASE_REWARD + self.players[0].hp * WIN_HP_REWARD_SCALE
            if self.players[0].hp <= 0:
                terminal_reward += LOSS_BASE_PENALTY - self.players[1].hp * LOSS_OPPONENT_HP_PENALTY_SCALE
        if not terminated:
            self.turn_count += 1
            truncated = self.turn_count > MAX_TURNS
        if truncated:
            hp_diff = self.players[0].hp - self.players[1].hp
            timeout_reward = float(np.clip(hp_diff / 10.0, -10.0, 10.0))
        self.phase = MOVE_PHASE
        reward_components = {
            "move_phase_reward": 0.0,
            "net_damage_reward": 0.0,
            "terminal_reward": terminal_reward,
            "timeout_reward": timeout_reward,
        }
        self.last_info = self._build_info(
            completed_phase=ATTACK_PHASE,
            blue_move_result=None,
            blue_result=None,
            red_result=red_result,
            reward_components=reward_components,
        )
        reward = float(terminal_reward + timeout_reward)
        return self._get_obs(), reward, terminated, truncated, self.last_info

    def human_opponent_round(self, move_action: int, attack_action: int):
        """兼容旧接口：连续完成移动+射击。新交互请用 human_red_move_only + human_red_attack_only。"""
        self.human_red_move_only(int(move_action))
        return self.human_red_attack_only(int(attack_action))

    def _shape_attack_reward(self, blue_result: dict) -> float:
        reward = ATTACK_STEP_PENALTY
        reward += blue_result["damage"] * DAMAGE_REWARD_SCALE
        reward -= blue_result.get("self_damage", 0) * BLUE_SELF_DAMAGE_ATTACK_WEIGHT
        if blue_result["damage"] == 0:
            reward += self._miss_distance_penalty(blue_result)
            reward += self._near_miss_reward(blue_result)
        if blue_result.get("miss_type") in {"out_of_bounds", "expired"}:
            reward += BLUE_OUT_OF_BOUNDS_OR_EXPIRED_PENALTY
        if blue_result["terrain_hit"] and blue_result["damage"] == 0:
            reward += BLUE_TERRAIN_MISS_PENALTY
        return reward

    def _shape_blue_self_damage_move_credit(self, blue_result: dict) -> float:
        return -blue_result.get("self_damage", 0) * BLUE_SELF_DAMAGE_MOVE_CREDIT_WEIGHT

    def _shape_defense_reward(self, red_result: dict | None) -> float:
        if red_result is None:
            return 0.0
        reward = 0.0
        reward -= red_result["damage"] * 1.0
        reward += red_result.get("self_damage", 0) * 1.0
        if red_result.get("miss_type") in {"out_of_bounds", "expired"}:
            reward += 1.0
        if red_result["terrain_hit"] and red_result["damage"] == 0:
            reward += 0.5
        return reward

    def _build_info(
        self,
        completed_phase: str,
        blue_move_result: dict | None,
        blue_result: dict | None,
        red_result: dict | None,
        reward_components: dict,
    ) -> dict:
        return {
            "completed_phase": completed_phase,
            "next_phase": self.phase,
            "blue_move_result": blue_move_result,
            "blue_result": blue_result,
            "red_result": red_result,
            "reward_components": reward_components,
            "blue_hp": self.players[0].hp,
            "red_hp": self.players[1].hp,
            "turn": self.turn_count,
            "winner": self._winner(),
        }

    def _near_miss_reward(self, result: dict) -> float:
        min_target_distance = result.get("min_target_distance")
        if min_target_distance is None or min_target_distance >= NEAR_MISS_RADIUS:
            return 0.0
        closeness = 1.0 - min_target_distance / NEAR_MISS_RADIUS
        return float(closeness * NEAR_MISS_REWARD_SCALE)

    def _miss_distance_penalty(self, result: dict) -> float:
        miss_distance = result.get("miss_distance", result.get("min_target_distance"))
        if miss_distance is None:
            return BLUE_NO_DAMAGE_PENALTY
        distance_ratio = min(float(miss_distance), MISS_MAX_DISTANCE) / MISS_MAX_DISTANCE
        return float(BLUE_NO_DAMAGE_PENALTY * distance_ratio)

    def _execute_action(self, player_idx: int, action: int) -> dict:
        move_angle, move_charge, attack_angle, attack_charge = self._decode_action(action)
        player = self.players[player_idx]
        opponent = self.players[1 - player_idx]

        move_path = self._simulate_move(player, move_angle, move_charge)
        attack_result = self._simulate_attack(player, opponent, attack_angle, attack_charge)
        attack_result["move_path"] = move_path
        attack_result["final_position"] = (player.x, player.y)
        return attack_result

    def _execute_move_action(self, player_idx: int, action: int) -> dict:
        move_angle, move_charge = self._decode_move_action(action)
        player = self.players[player_idx]
        move_path = self._simulate_move(player, move_angle, move_charge)
        return {
            "move_path": move_path,
            "final_position": (player.x, player.y),
        }

    def _execute_attack_action(self, player_idx: int, action: int) -> dict:
        attack_angle, attack_charge = self._decode_attack_action(action)
        player = self.players[player_idx]
        opponent = self.players[1 - player_idx]
        attack_result = self._simulate_attack(player, opponent, attack_angle, attack_charge)
        attack_result["move_path"] = []
        attack_result["final_position"] = (player.x, player.y)
        return attack_result

    def _decode_move_action(self, action: int) -> tuple[float, float]:
        action %= NUM_MOVE_ACTIONS
        move_charge_idx = action % len(MOVE_CHARGES)
        action //= len(MOVE_CHARGES)
        move_angle_idx = action % len(MOVE_ANGLES)
        return float(MOVE_ANGLES[move_angle_idx]), float(MOVE_CHARGES[move_charge_idx])

    def _decode_attack_action(self, action: int) -> tuple[float, float]:
        action %= NUM_ATTACK_ACTIONS
        attack_charge_idx = action % len(ATTACK_CHARGES)
        action //= len(ATTACK_CHARGES)
        attack_angle_idx = action % len(ATTACK_ANGLES)
        return float(ATTACK_ANGLES[attack_angle_idx]), float(ATTACK_CHARGES[attack_charge_idx])

    def _decode_action(self, action: int) -> tuple[float, float, float, float]:
        attack_charge_idx = action % len(ATTACK_CHARGES)
        action //= len(ATTACK_CHARGES)
        attack_angle_idx = action % len(ATTACK_ANGLES)
        action //= len(ATTACK_ANGLES)
        move_charge_idx = action % len(MOVE_CHARGES)
        action //= len(MOVE_CHARGES)
        move_angle_idx = action % len(MOVE_ANGLES)

        return (
            float(MOVE_ANGLES[move_angle_idx]),
            float(MOVE_CHARGES[move_charge_idx]),
            float(ATTACK_ANGLES[attack_angle_idx]),
            float(ATTACK_CHARGES[attack_charge_idx]),
        )

    def _sample_opponent_action(self, player_idx: int) -> int:
        if self.opponent_policy == "random":
            return int(self.np_random.integers(NUM_FULL_ACTIONS))
        if self.opponent_policy == "scripted":
            if self.np_random.random() < self.opponent_randomness:
                return int(self.np_random.integers(NUM_FULL_ACTIONS))
            return self._scripted_action(player_idx)
        return int(self.np_random.integers(NUM_FULL_ACTIONS))

    def _execute_opponent_turn(self, player_idx: int) -> dict:
        if self.opponent_policy == "selfplay":
            if self._opponent_model is not None:
                return self._execute_selfplay_turn(player_idx)
            use_random = True
        else:
            use_random = self.opponent_policy == "random"
        if self.opponent_policy == "scripted" and self.np_random.random() < self.opponent_randomness:
            use_random = True

        if use_random:
            move_action = int(self.np_random.integers(NUM_MOVE_ACTIONS))
            attack_action = int(self.np_random.integers(NUM_ATTACK_ACTIONS))
        else:
            move_action = self._scripted_move_action(player_idx)

        move_result = self._execute_move_action(player_idx, move_action)

        if use_random:
            attack_action = int(self.np_random.integers(NUM_ATTACK_ACTIONS))
        elif self._scripted_red_attack_pick == "uniform":
            attack_action = int(self.np_random.integers(NUM_ATTACK_ACTIONS))
        else:
            attack_action = self._scripted_attack_action(player_idx)

        attack_result = self._execute_attack_action(player_idx, attack_action)
        attack_result["attack_action"] = int(attack_action)
        attack_result["move_action"] = int(move_action)
        attack_result["move_path"] = move_result["move_path"]
        attack_result["final_position"] = move_result["final_position"]
        return attack_result

    def _execute_selfplay_turn(self, player_idx: int) -> dict:
        obs_move = self._get_obs_for_player(player_idx, MOVE_PHASE)
        move_action, _ = self._opponent_model.predict(obs_move, deterministic=False)
        move_action = int(move_action)
        move_result = self._execute_move_action(player_idx, move_action)

        obs_attack = self._get_obs_for_player(player_idx, ATTACK_PHASE)
        if self._frozen_attack_model is not None:
            attack_action, _ = self._frozen_attack_model.predict(obs_attack, deterministic=True)
        else:
            attack_action, _ = self._opponent_model.predict(obs_attack, deterministic=False)
        attack_action = int(attack_action)
        attack_result = self._execute_attack_action(player_idx, attack_action)

        attack_result["move_path"] = move_result["move_path"]
        attack_result["final_position"] = move_result["final_position"]
        return attack_result

    def _scripted_move_action(self, player_idx: int) -> int:
        cap = self._scripted_move_search_size
        candidates = self._sample_scripted_candidate_actions(NUM_MOVE_ACTIONS, cap)

        best_action = candidates[0]
        best_score = -float("inf")
        base_rng_state = copy.deepcopy(self.np_random.bit_generator.state)
        base_players = [PlayerState(**vars(player_state)) for player_state in self.players]

        for action in candidates:
            self.players = [PlayerState(**vars(player_state)) for player_state in base_players]
            self.np_random.bit_generator.state = copy.deepcopy(base_rng_state)
            self._execute_move_action(player_idx, action)
            score = self._score_scripted_move(player_idx)
            if score > best_score:
                best_score = score
                best_action = action

        self.players = base_players
        self.np_random.bit_generator.state = base_rng_state
        return best_action

    def _score_scripted_move(self, player_idx: int) -> float:
        player = self.players[player_idx]
        opponent = self.players[1 - player_idx]
        distance = math.hypot(opponent.x - player.x, opponent.y - player.y)

        score = 0.0
        if distance < 190:
            score -= (190 - distance) / 8.0
        elif distance > 430:
            score -= (distance - 430) / 18.0
        else:
            score += 4.0 - abs(distance - 310) / 120.0

        score += self._score_best_scripted_attack_opportunity(player_idx) * 0.6

        if player.x < 80 or player.x > WIDTH - 80:
            score -= 5.0
        if player.y > GROUND_Y - PLAYER_RADIUS - 5:
            score -= 1.0
        return score

    def _score_frozen_attack_opportunity(self, player_idx: int) -> float:
        """用冻结射击模型预测攻击并评分，替代 30 候选暴力搜索。"""
        base_players = [PlayerState(**vars(p)) for p in self.players]
        obs_attack = self._get_obs_for_player(player_idx, ATTACK_PHASE)
        attack_action, _ = self._frozen_attack_model.predict(obs_attack, deterministic=True)
        result = self._execute_attack_action(player_idx, int(attack_action))
        score = self._score_scripted_result(player_idx, result)
        self.players = base_players
        return score

    def _scripted_attack_action(self, player_idx: int) -> int:
        cap = self._scripted_attack_search_size
        candidates = self._sample_scripted_candidate_actions(NUM_ATTACK_ACTIONS, cap)

        best_action = candidates[0]
        best_score = -float("inf")
        base_rng_state = copy.deepcopy(self.np_random.bit_generator.state)
        base_players = [PlayerState(**vars(player_state)) for player_state in self.players]

        for action in candidates:
            self.players = [PlayerState(**vars(player_state)) for player_state in base_players]
            self.np_random.bit_generator.state = copy.deepcopy(base_rng_state)
            result = self._execute_attack_action(player_idx, action)
            score = self._score_scripted_result(player_idx, result)
            if score > best_score:
                best_score = score
                best_action = action

        self.players = base_players
        self.np_random.bit_generator.state = base_rng_state
        return best_action

    def _score_best_scripted_attack_opportunity(self, player_idx: int) -> float:
        best_score = -float("inf")
        cap = self._scripted_attack_search_size
        candidates = self._sample_scripted_candidate_actions(NUM_ATTACK_ACTIONS, cap)
        base_rng_state = copy.deepcopy(self.np_random.bit_generator.state)
        base_players = [PlayerState(**vars(player_state)) for player_state in self.players]

        for action in candidates:
            self.players = [PlayerState(**vars(player_state)) for player_state in base_players]
            self.np_random.bit_generator.state = copy.deepcopy(base_rng_state)
            result = self._execute_attack_action(player_idx, action)
            score = self._score_scripted_result(player_idx, result)
            if score > best_score:
                best_score = score

        self.players = base_players
        self.np_random.bit_generator.state = base_rng_state
        return best_score

    def _scripted_action(self, player_idx: int) -> int:
        player = self.players[player_idx]
        opponent = self.players[1 - player_idx]
        dx = opponent.x - player.x
        dy = player.y - opponent.y
        distance = math.hypot(dx, dy)

        raw_attack_angle = math.degrees(math.atan2(dy, dx))
        attack_angle_values = np.degrees(ATTACK_ANGLES)
        nearest_attack_idx = int(np.argmin(np.abs(attack_angle_values - np.clip(raw_attack_angle, 20.0, 160.0))))
        attack_indices = range(
            max(0, nearest_attack_idx - 2),
            min(len(ATTACK_ANGLES), nearest_attack_idx + 3),
        )

        if distance < 190:
            tactical_move_angles = [35.0 if dx < 0 else 145.0, 90.0]
        elif distance > 430:
            tactical_move_angles = [145.0 if dx < 0 else 35.0, 90.0]
        else:
            tactical_move_angles = [90.0, 35.0, 145.0]

        candidates = []
        for move_angle in tactical_move_angles:
            for move_charge in [0.35, 0.65]:
                for attack_idx in attack_indices:
                    for attack_charge in [0.35, 0.65, 0.95]:
                        candidates.append(
                            self._encode_nearest_action(
                                move_angle,
                                move_charge,
                                float(attack_angle_values[attack_idx]),
                                attack_charge,
                            )
                        )

        best_action = candidates[0]
        best_score = -float("inf")
        base_rng_state = copy.deepcopy(self.np_random.bit_generator.state)
        base_players = [PlayerState(**vars(player_state)) for player_state in self.players]

        for action in candidates:
            self.players = [PlayerState(**vars(player_state)) for player_state in base_players]
            self.np_random.bit_generator.state = copy.deepcopy(base_rng_state)
            result = self._execute_action(player_idx, action)
            score = self._score_scripted_result(player_idx, result)
            if score > best_score:
                best_score = score
                best_action = action

        self.players = base_players
        self.np_random.bit_generator.state = base_rng_state
        return best_action

    def _score_scripted_result(self, player_idx: int, result: dict) -> float:
        player = self.players[player_idx]
        opponent = self.players[1 - player_idx]
        distance = math.hypot(opponent.x - player.x, opponent.y - player.y)

        score = 0.0
        score += result.get("damage", 0) * 3.0
        score -= result.get("self_damage", 0) * 2.0

        if result.get("terrain_hit") and result.get("damage", 0) == 0:
            score -= 12.0
        if result.get("miss_type") in {"out_of_bounds", "expired"}:
            score -= 15.0
        if result.get("damage", 0) == 0 and result.get("self_damage", 0) == 0:
            score -= 8.0

        if distance < 170:
            score -= (170 - distance) / 10.0
        elif distance > 460:
            score -= (distance - 460) / 20.0
        else:
            score += 3.0

        if player.x < 80 or player.x > WIDTH - 80:
            score -= 5.0

        return score

    def _encode_nearest_action(
        self, move_angle_deg: float, move_charge: float, attack_angle_deg: float, attack_charge: float
    ) -> int:
        move_angle_idx = int(np.argmin(np.abs(np.degrees(MOVE_ANGLES) - move_angle_deg)))
        move_charge_idx = int(np.argmin(np.abs(MOVE_CHARGES - move_charge)))
        attack_angle_idx = int(np.argmin(np.abs(np.degrees(ATTACK_ANGLES) - attack_angle_deg)))
        attack_charge_idx = int(np.argmin(np.abs(ATTACK_CHARGES - attack_charge)))

        action = move_angle_idx
        action = action * len(MOVE_CHARGES) + move_charge_idx
        action = action * len(ATTACK_ANGLES) + attack_angle_idx
        action = action * len(ATTACK_CHARGES) + attack_charge_idx
        return int(action)

    def _encode_nearest_move_action(self, move_angle_deg: float, move_charge: float) -> int:
        move_angle_idx = int(np.argmin(np.abs(np.degrees(MOVE_ANGLES) - move_angle_deg)))
        move_charge_idx = int(np.argmin(np.abs(MOVE_CHARGES - move_charge)))
        return int(move_angle_idx * len(MOVE_CHARGES) + move_charge_idx)

    def _encode_nearest_attack_action(self, attack_angle_deg: float, attack_charge: float) -> int:
        attack_angle_idx = int(np.argmin(np.abs(np.degrees(ATTACK_ANGLES) - attack_angle_deg)))
        attack_charge_idx = int(np.argmin(np.abs(ATTACK_CHARGES - attack_charge)))
        return int(attack_angle_idx * len(ATTACK_CHARGES) + attack_charge_idx)

    def _simulate_move(self, player: PlayerState, angle: float, charge: float) -> list[tuple[float, float]]:
        speed = charge * MOVE_MAX_SPEED
        predicted_distance = speed * speed / GRAVITY * abs(math.sin(2 * angle))
        angle, speed = self._apply_move_noise(angle, speed, predicted_distance, player)
        vx = speed * math.cos(angle)
        vy = -speed * math.sin(angle)
        path = [(player.x, player.y)]

        for _ in range(240):
            previous_x = player.x
            previous_y = player.y
            player.x += vx
            player.y += vy
            path.append((player.x, player.y))

            if player.x < PLAYER_RADIUS:
                player.x = PLAYER_RADIUS
                vx *= -0.25
                path[-1] = (player.x, player.y)
            if player.x > WIDTH - PLAYER_RADIUS:
                player.x = WIDTH - PLAYER_RADIUS
                vx *= -0.25
                path[-1] = (player.x, player.y)

            landed, vx, vy = self._resolve_player_platform_collision(previous_x, previous_y, player, vx, vy)
            if landed:
                path[-1] = (player.x, player.y)
                return path

            vy += GRAVITY

        player.y = min(player.y, GROUND_Y - PLAYER_RADIUS)
        path[-1] = (player.x, player.y)
        return path

    def _apply_move_noise(
        self, angle: float, speed: float, predicted_distance: float, player: PlayerState
    ) -> tuple[float, float]:
        if predicted_distance <= player.precision_range:
            return angle, speed

        excess = min(predicted_distance - player.precision_range, player.effective_range)
        noise_scale = (excess / player.effective_range) * player.stability
        noisy_angle = angle + self.np_random.uniform(-noise_scale, noise_scale)
        noisy_speed = speed * self.np_random.uniform(1.0 - noise_scale, 1.0 + noise_scale)
        return float(noisy_angle), max(float(noisy_speed), 2.0)

    def _resolve_player_platform_collision(
        self, previous_x: float, previous_y: float, player: PlayerState, vx: float, vy: float
    ) -> tuple[bool, float, float]:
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

            if vy >= 0 and horizontal_overlap:
                lands_on_top = previous_bottom <= platform.top <= current_bottom
                if lands_on_top:
                    player.y = platform.top - PLAYER_RADIUS
                    return True, 0.0, 0.0

            if platform is not PLATFORMS[-1] and vy < 0 and horizontal_overlap:
                hits_bottom = previous_top >= platform.bottom >= current_top
                if hits_bottom:
                    player.y = platform.bottom + PLAYER_RADIUS
                    vy = 0.0

            if platform is not PLATFORMS[-1] and vertical_overlap:
                moving_right_into_wall = vx > 0 and previous_right <= platform.left <= current_right
                moving_left_into_wall = vx < 0 and previous_left >= platform.right >= current_left
                if moving_right_into_wall:
                    player.x = platform.left - PLAYER_RADIUS
                    vx *= -0.2
                elif moving_left_into_wall:
                    player.x = platform.right + PLAYER_RADIUS
                    vx *= -0.2

        return False, vx, vy

    def _simulate_attack(
        self, player: PlayerState, opponent: PlayerState, angle: float, charge: float
    ) -> dict:
        jitter = (charge**1.4) * player.stability * 0.35
        angle += self.np_random.uniform(-jitter, jitter)
        speed = charge * ATTACK_MAX_SPEED
        speed *= self.np_random.uniform(1.0 - jitter, 1.0 + jitter)
        x = player.x
        y = player.y - PLAYER_RADIUS * 0.5
        vx = speed * math.cos(angle)
        vy = -speed * math.sin(angle)
        projectile_path = [(x, y)]
        min_target_distance = math.hypot(x - opponent.x, y - opponent.y)

        for _ in range(240):
            x += vx
            y += vy
            vy += GRAVITY
            projectile_path.append((x, y))
            current_distance = math.hypot(x - opponent.x, y - opponent.y)
            min_target_distance = min(min_target_distance, current_distance)

            if current_distance <= PROJECTILE_RADIUS + PLAYER_RADIUS:
                return self._explode(
                    x,
                    y,
                    player,
                    opponent,
                    direct_hit=True,
                    terrain_hit=False,
                    projectile_path=projectile_path,
                    min_target_distance=min_target_distance,
                )

            if self._projectile_hits_platform(x, y):
                return self._explode(
                    x,
                    y,
                    player,
                    opponent,
                    direct_hit=False,
                    terrain_hit=True,
                    projectile_path=projectile_path,
                    min_target_distance=min_target_distance,
                )

            if y >= GROUND_Y - PROJECTILE_RADIUS:
                return self._explode(
                    x,
                    GROUND_Y - PROJECTILE_RADIUS,
                    player,
                    opponent,
                    direct_hit=False,
                    terrain_hit=True,
                    projectile_path=projectile_path,
                    min_target_distance=min_target_distance,
                )

        miss_distance = math.hypot(x - opponent.x, y - opponent.y)
        return {
            "damage": 0,
            "self_damage": 0,
            "direct_hit": False,
            "terrain_hit": False,
            "miss_type": "expired",
            "projectile_path": projectile_path,
            "explosion": None,
            "min_target_distance": min_target_distance,
            "miss_distance": miss_distance,
        }

    def _projectile_hits_platform(self, x: float, y: float) -> bool:
        for platform in [*PLATFORMS, *PROJECTILE_BLOCKERS]:
            closest_x = max(platform.left, min(x, platform.right))
            closest_y = max(platform.top, min(y, platform.bottom))
            if math.hypot(x - closest_x, y - closest_y) <= PROJECTILE_RADIUS:
                return True
        return False

    def _explode(
        self,
        x: float,
        y: float,
        caster: PlayerState,
        opponent: PlayerState,
        direct_hit: bool,
        terrain_hit: bool,
        projectile_path: list[tuple[float, float]],
        min_target_distance: float,
    ) -> dict:
        dist_to_target = math.hypot(x - opponent.x, y - opponent.y)
        dist_to_caster = math.hypot(x - caster.x, y - caster.y)
        damage = self._calculate_explosion_damage(dist_to_target, direct_hit)
        self_damage = self._calculate_self_damage(dist_to_caster)
        if damage > 0:
            opponent.hp = max(0, opponent.hp - damage)
        if self_damage > 0:
            caster.hp = max(0, caster.hp - self_damage)
        return {
            "damage": damage,
            "self_damage": self_damage,
            "direct_hit": direct_hit,
            "terrain_hit": terrain_hit,
            "miss_type": "hit" if damage > 0 else ("terrain" if terrain_hit else "none"),
            "projectile_path": projectile_path,
            "explosion": (x, y),
            "min_target_distance": min_target_distance,
            "miss_distance": dist_to_target,
        }

    def _calculate_explosion_damage(self, dist_to_target: float, direct_hit: bool) -> int:
        if direct_hit:
            return DIRECT_HIT_DAMAGE

        damage_radius = AOE_RADIUS + PLAYER_RADIUS
        if dist_to_target > damage_radius:
            return 0

        ratio = 1.0 - dist_to_target / damage_radius
        return max(MIN_SPLASH_DAMAGE, round(DIRECT_HIT_DAMAGE * ratio))

    def _calculate_self_damage(self, dist_to_caster: float) -> int:
        splash_damage = self._calculate_explosion_damage(dist_to_caster, direct_hit=False)
        if splash_damage <= 0:
            return 0
        return max(1, round(splash_damage * SELF_DAMAGE_SCALE))

    def set_opponent_model(self, model) -> None:
        self._opponent_model = model

    def set_frozen_attack_model(self, model) -> None:
        self._frozen_attack_model = model

    def _get_obs(self) -> np.ndarray:
        return self._get_obs_for_player(0, self.phase)

    def _get_obs_for_player(self, player_idx: int, phase: str) -> np.ndarray:
        me = self.players[player_idx]
        opp = self.players[1 - player_idx]
        dx = opp.x - me.x
        dy = opp.y - me.y
        distance = math.hypot(dx, dy)
        angle = math.atan2(dy, dx)
        phase_flag = -1.0 if phase == MOVE_PHASE else 1.0
        return np.array(
            [
                me.x / WIDTH,
                me.y / HEIGHT,
                opp.x / WIDTH,
                opp.y / HEIGHT,
                me.hp / MAX_HP,
                opp.hp / MAX_HP,
                dx / WIDTH,
                dy / HEIGHT,
                min(distance / WIDTH, 1.0),
                math.sin(angle),
                math.cos(angle),
                self.turn_count / MAX_TURNS,
                phase_flag,
            ],
            dtype=np.float32,
        )

    def _is_terminal(self) -> bool:
        return self.players[0].hp <= 0 or self.players[1].hp <= 0

    def _winner(self) -> str | None:
        if self.players[0].hp <= 0:
            return "red"
        if self.players[1].hp <= 0:
            return "blue"
        if self.turn_count > MAX_TURNS:
            if self.players[0].hp > self.players[1].hp:
                return "blue"
            if self.players[1].hp > self.players[0].hp:
                return "red"
            return "draw"
        return None

    def render(self):
        return None


if __name__ == "__main__":
    env = JumpTacticsDuelEnv()
    obs, _ = env.reset(seed=0)
    total_reward = 0.0
    for _ in range(10):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        total_reward += reward
        if terminated or truncated:
            break
    print("Smoke test total reward:", round(total_reward, 2))
    print("Last info:", info)
