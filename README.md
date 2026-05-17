# Jump-Tactics Duel

> **Language / 语言**：[English](#english) | [中文](#中文)

---

## English

### Overview

**Jump-Tactics Duel** is a turn-based 1v1 magic-combat reinforcement learning environment built with [Gymnasium](https://gymnasium.farama.org/) and [Pygame](https://www.pygame.org/).

Each character's turn consists of two phases:
1. **Move Cast** — aim with the mouse, hold Space to charge, release to leap to a new platform position.
2. **Attack Cast** — after landing, charge and release a ranged magic projectile.

The projectile follows a parabolic trajectory and explodes on impact. Direct hits deal maximum damage; splash damage falls off with distance. Self-damage is possible. The episode ends when one side's HP reaches 0 or the turn limit is exceeded.

The goal for the RL agent (Blue) is to learn both **positioning** (where to land) and **aiming** (how to fire) simultaneously.

### Environment

| File | Purpose |
|------|---------|
| `env.py` | Gymnasium-style RL environment (no Pygame loop, suitable for batch training) |
| `game.py` | Human-playable Pygame prototype |
| `train.py` | PPO training entry point (Stable-Baselines3) |
| `evaluate.py` | Evaluation script |
| `watch_agent.py` | Visualize a trained agent with Pygame |
| `human_vs_agent.py` | Human (Red) vs PPO agent (Blue) interactive match |
| `random_agent.py` | Random baseline |
| `plot_training.py` | Plot training reward curves |
| `analyze_actions.py` | Analyze action distribution of a trained agent |
| `record_eval_episodes.py` | Record match episodes to MP4 |

**Observation space**: 13-dim `Box` — positions, HPs, relative displacement, relative distance, sin/cos of relative angle, turn count, current phase.

**Action space**: `Discrete(60)` — 10 angles × 6 charge levels, shared by move and attack phases.

### Pretrained Models

Two pretrained models are included under `runs/`:

| Model | Path | Description |
|-------|------|-------------|
| Blue main model (move + attack) | `runs/ppo_from1m_vs_scripted_frozen_v2/models/ppo_jump_tactics_duel.zip` | Full-stage PPO, 1M steps vs scripted opponent with frozen attack head |
| Frozen attack head | `runs/ppo_4m_shooting_60actions_anneal_mixed50_long50_v1/models/ppo_jump_tactics_duel.zip` | Shooting-stage PPO, 4M steps, mixed + 50% long-range, entropy annealing |

### Installation

```bash
pip install pygame gymnasium stable-baselines3 numpy
```

### Quick Start

**Human play (no RL):**
```bash
python game.py
```

**Watch the trained agent:**
```bash
python watch_agent.py --run-dir runs/ppo_from1m_vs_scripted_frozen_v2
```

**Human vs Agent (you play Red):**
```powershell
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
python human_vs_agent.py `
  --run-dir ".\runs\ppo_from1m_vs_scripted_frozen_v2" `
  --freeze-attack-model ".\runs\ppo_4m_shooting_60actions_anneal_mixed50_long50_v1\models\ppo_jump_tactics_duel.zip"
```

**Train from scratch:**
```bash
python train.py --timesteps 1000000 --run-id my_run
```

### Controls (Human Play)

| Input | Action |
|-------|--------|
| Mouse | Set cast direction |
| Hold Space | Lock direction and charge |
| Release Space | Fire (move or attack) |
| R | Restart |
| ESC | Quit |

---

## 中文

本目录包含当前游戏原型和第一版 Gymnasium 训练环境。

`game.py` 用于人类试玩和后续视频展示参考：

- 1v1 回合制魔法对决。
- 双方拥有 HP。
- 场景包含固定多平台地形。
- 每回合当前角色先进行一次蓄力跳跃移动。
- 落地后再进行一次蓄力远程魔法攻击。
- 移动和攻击都通过“鼠标方向 + 空格蓄力”完成。
- 按下空格时会锁定当前方向，蓄力过程中不能再调整方向。
- 蓄力超过最大时间会过载，当前阶段视为放弃。
- 移动超过精确距离后会受到稳定性影响，产生轻微随机偏移。
- 魔法弹使用抛物线轨迹，弹体碰到敌人或地形后会爆炸。
- 魔法弹本体碰撞范围较小，爆炸范围较大；敌人在爆炸范围内会受到伤害。
- 直接命中伤害最高，爆炸波及伤害会随距离衰减。
- 爆炸也会波及施法者自己，自伤按距离衰减后再乘以 `0.4` 计算。
- 平台底部有隐藏的 projectile-only 向下延伸块：只阻挡魔法弹从平台下方缝隙钻过，不影响角色移动和落地。

`env.py` 用于 RL 训练：

- Gymnasium 风格接口。
- 无 Pygame 主循环，适合批量训练。
- 训练 Blue Mage，对手 Red Mage 第一版使用 random policy。
- Blue 使用 phase-based 决策：先在 `move` phase 决定移动，落地后重新观察，再在 `attack` phase 决定射击。
- Blue 完成射击后，Red 再按 random/scripted 策略执行一次完整移动+攻击。
- Red opponent 内部使用 phase-based v2：先从完整移动候选中选择移动，再从移动后的完整攻击候选中选择射击。
- 训练环境同步使用隐藏 projectile-only 平台下方延伸，防止 agent 学会从平台下方缝隙穿弹并依赖屏幕外/地面落点接近目标的投机策略。
- observation 现在包含双方位置、HP、相对位移、相对距离、相对角度的 `sin/cos`、回合数和当前 phase。
- reward 包含 miss distance shaping：未命中时，会按爆炸点或最终弹道点到 Red 的距离逐渐增加惩罚，到 `800px` 后才达到最大无伤害惩罚；near-miss 仍使用弹道最近距离给少量接近奖励，帮助模型学习按距离和角度调整射击。
- reward 记录分项：Blue 命中/空放质量主要归入 `attack_reward`；Blue 自伤和 Red 反击造成的防御结果归入 `move_credit_reward`。
- Blue 自伤总 reward 惩罚为 `-4.0 per self damage`，其中 `-1.0` 归 attack，`-3.0` 归 move credit。
- 终局 reward 按胜利质量计算：Blue 胜利为 `20 + blue_hp * 0.3`，失败为 `-20 - red_hp * 0.3`；attack step penalty 降为 `-0.05`。

## 人类试玩

在安装 `pygame` 的 Python 环境中运行：

```bash
python game.py
```

如需调试查看隐藏 projectile-only blocker：

```bash
python game.py --show-projectile-blockers
```

如果当前环境没有 `pygame`，需要先安装：

```bash
pip install pygame
```

## 操作方式

- 鼠标：控制当前施法方向。
- 按住空格：锁定当前方向并开始蓄力。
- 松开空格：释放当前阶段的魔法。
- 蓄力过久：当前移动或攻击阶段会被放弃。
- `R`：重新开始。
- `ESC`：退出。

每个角色的回合包含两个阶段：

1. `Move Cast`：蓄力跳跃移动。
2. `Attack Cast`：落地后蓄力发射远程魔法。

角色可以落在不同平台上。远程魔法会被平台和地面阻挡，撞击后在碰撞点爆炸。

双方轮流行动，直到一方 HP 降为 0，或达到最大回合数。

## 训练环境

第一版训练环境文件：

- `env.py`：Gymnasium 风格环境。
- `random_agent.py`：random baseline。
- `train.py`：PPO 训练入口。
- `plot_training.py`：训练曲线绘图。
- `evaluate.py`：trained agent 评估。
- `watch_agent.py`：Pygame 可视化观看 trained agent。

训练环境依赖：

```bash
pip install gymnasium stable-baselines3 numpy
```

运行 random baseline：

```bash
python random_agent.py --episodes 100
```

运行 PPO 训练：

```bash
python train.py --timesteps 100000
```

可以调节 PPO 探索强度，例如提高 entropy coefficient：

```bash
python train.py --timesteps 300000 --ent-coef 0.05
```

支持 entropy annealing（熵退火），在训练过程中线性衰减 ent_coef：

```bash
python train.py --timesteps 1000000 --ent-coef-start 1.0 --ent-coef-end 0.05 --ent-coef-anneal-steps 500000
```

上述命令会让 ent_coef 从 1.0 线性衰减到 0.05（前 50 万步），之后保持 0.05。
`--ent-coef-anneal-steps` 可省略，默认为 `--timesteps` 的一半。
当 `--ent-coef-start` 被指定时，`--ent-coef` 参数被忽略。

训练输出：

- `runs/<run_id>/config.json`
- `runs/<run_id>/models/ppo_jump_tactics_duel.zip`
- `runs/<run_id>/logs/ppo_episode_rewards.npy`

也可以手动指定 run id：

```bash
python train.py --timesteps 100000 --run-id ppo_100k_seed0_v1
```

训练时可以选择对手策略：

```bash
python train.py --timesteps 100000 --run-id ppo_100k_scripted_v1 --opponent-policy scripted
```

训练 mixed scripted opponent：

```bash
python train.py --timesteps 100000 --run-id ppo_100k_scripted70_random30_v1 --opponent-policy scripted --opponent-randomness 0.3 --load-model runs/ppo_100k_engagement_v1/models/ppo_jump_tactics_duel.zip
```

`--opponent-randomness 0.3` 表示 Red 每回合 70% 使用 scripted lookahead，30% 使用 random action。

注意：加入 phase-based 决策后，环境 observation 从 12 维变为 13 维。Blue action space 后续又从 21 个 phase action 扩展到 60 个 attack action，以增加射击角度和力度选择。旧的 21-action shooting 模型不能直接用 `--load-model` 加载到新 action space 继续训练，需要从零训练新的 shooting baseline。

当前 move / attack action space（两者完全一致）：

```text
angles:  20, 45, 60, 70, 80, 100, 110, 120, 135, 160  (10 个)
charges: 0.2, 0.35, 0.5, 0.65, 0.8, 0.95              (6 个)
move  actions: 10 * 6 = 60
attack actions: 10 * 6 = 60
Discrete(60) — move phase 和 attack phase 共用同一 action space 大小
```

建议训练新的 phase-based baseline：

```bash
python train.py --timesteps 200000 --run-id ppo_200k_phase_random_v1 --opponent-policy random
```

先训练射击能力：

```bash
python train.py --timesteps 300000 --run-id ppo_300k_shooting_60actions_mixed_v1 --training-stage shooting
```

`shooting` 阶段每个 episode 会随机放置 Blue 和 Red，直接进入 attack phase，Blue 只射击一次后结束。Red 不移动、不反击，用于先学习不同相对位置下的射击角度和力度。

远距离 shooting 特训：

```bash
python train.py --timesteps 1000000 --run-id ppo_1m_shooting_longrange_finetune_v1 --training-stage shooting --shooting-scenario long_range --load-model runs/ppo_3m_shooting_stage_finetune_v1/models/ppo_jump_tactics_duel.zip
```

`--shooting-scenario mixed` 保持原本全平台随机采样；`--shooting-scenario long_range` 会让 Blue 和 Red 分别出现在左右两侧平台，左右身份随机，用于强化远距离和跨平台弹道。

如果纯 `long_range` 训练开始影响 mixed 全场景效果，可以用混合采样继续训练：

```bash
python train.py --timesteps 1000000 --run-id ppo_1m_shooting_mixed70_long30_v1 --training-stage shooting --shooting-scenario mixed --long-range-ratio 0.3 --load-model runs/ppo_1m_shooting_longrange_finetune_v1/models/ppo_jump_tactics_duel.zip
```

`--long-range-ratio 0.3` 表示在 `mixed` shooting 中约 30% episode 使用左右远距离采样，70% episode 保持原本全平台随机采样。若 `--shooting-scenario long_range`，则仍为 100% 远距离采样。

当前建议的 50% mixed + 50% long-range，并启用距离型 miss shaping：

```bash
python train.py --timesteps 1000000 --run-id ppo_1m_shooting_mixed50_long50_distance_v1 --training-stage shooting --shooting-scenario mixed --long-range-ratio 0.5 --load-model runs/ppo_1m_shooting_longrange_finetune_v1/models/ppo_jump_tactics_duel.zip
```

如果模型右侧打左侧远目标弱于左侧打右侧，可以做右打左定向微调。当前 shooting reward 不再额外惩罚出界，飞出屏幕后会按延伸地面/最终弹道点到目标的偏差计算：

```bash
python train.py --timesteps 300000 --run-id ppo_300k_shooting_right_to_left_distance800_no_oob_v1 --training-stage shooting --shooting-scenario long_range --long-range-direction blue_right --load-model runs/ppo_1m_shooting_mixed50_long50_distance800_v1/models/ppo_jump_tactics_duel.zip
```

`--long-range-direction random` 保持左右随机；`blue_left` 固定 Blue 在左、Red 在右；`blue_right` 固定 Blue 在右、Red 在左。

从已有模型继续训练：

```bash
python train.py --timesteps 300000 --run-id ppo_300k_finetune_scripted_v1 --opponent-policy scripted --load-model runs/ppo_100k_engagement_v1/models/ppo_jump_tactics_duel.zip
```

可选对手：

- `random`：完全随机对手，用于 baseline。
- `scripted`：弱规则对手，会用 one-step lookahead 从候选动作中选择较安全的行动，尽量避免撞墙、无效打墙和自伤。
- 训练 reward 会惩罚 Blue 的无效攻击、飞出界和弹道过期，减少一直空放的策略。

如需 TensorBoard 日志，需要安装 `tensorboard` 后添加 `--tensorboard`：

```bash
python train.py --timesteps 100000 --tensorboard
```

绘制训练曲线：

```bash
python plot_training.py --run-dir runs/<run_id>
```

默认输出：

```text
runs/<run_id>/figures/training_curve.png
```

评估 trained agent：

```bash
python evaluate.py --run-dir runs/<run_id> --episodes 100
```

也可以指定评估对手：

```bash
python evaluate.py --run-dir runs/<run_id> --episodes 100 --opponent-policy scripted
```

```bash
python evaluate.py --run-dir runs/<run_id> --episodes 100 --opponent-policy scripted --opponent-randomness 0.3
```

评估 shooting stage：

```bash
python evaluate.py --run-dir runs/<run_id> --episodes 100 --training-stage shooting --shooting-scenario mixed --long-range-ratio 0.3
```

评估结果会保存到：

```text
runs/<run_id>/evaluation.json
```

分析 trained agent 的动作分布：

```bash
python analyze_actions.py --run-dir runs/<run_id> --episodes 100 --opponent-policy scripted --opponent-randomness 0.3
```

分析 shooting stage：

```bash
python analyze_actions.py --run-dir runs/<run_id> --episodes 100 --training-stage shooting --shooting-scenario mixed --long-range-ratio 0.3
```

默认输出并保存：

```text
runs/<run_id>/action_analysis.json
```

该脚本会统计 Blue 的移动角度、移动力度、攻击角度、攻击力度、命中/打墙/出界类型，以及平均伤害和平均自伤。

观看当前 trained agent 演示：

```bash
python watch_agent.py
```

如果使用 `runs/<run_id>` 中的模型：

```bash
python watch_agent.py --run-dir runs/<run_id>
```

如需在 viewer 中调试查看隐藏 projectile-only blocker：

```bash
python watch_agent.py --run-dir runs/<run_id> --show-projectile-blockers
```

**录制若干局为 MP4（需本机已安装 `ffmpeg` 并在 PATH 中）**：脚本 `record_eval_episodes.py` 复用与 `watch_agent` 相同的画面与动画，默认与「无 freeze、scripted 移动15 + 射击1候选（纯随机一枪）」一致，便于对照实验。

```bash
python record_eval_episodes.py --run-dir runs/ppo_from1m_vs_scripted_frozen_v2 --opponent-policy scripted --scripted-move-search-size 15 --scripted-attack-search-size 1 --seed 2000 --record-episodes 3 --output-dir recordings/zero_win_sample
```

若无 ffmpeg，仍会在 `output-dir/epXXX_seedYYYY/` 下保留 `f_00000.png` 序列，可自行用 ffmpeg 合成。

连续观看 shooting stage 的多次射击：

```bash
python watch_agent.py --run-dir runs/<run_id> --training-stage shooting --shooting-scenario mixed --long-range-ratio 0.3 --auto-episodes 10
```

`--auto-episodes` 只在 `shooting` 阶段生效，完整对战 `full` 阶段仍保持一局一局观看。

观看 scripted opponent：

```bash
python watch_agent.py --run-dir runs/<run_id> --opponent-policy scripted
```

对比视频可调弱 scripted：每阶段从 60 个离散动作中**均匀无放回随机抽 N 个**做 one-step 模拟后取最优（移动默认 N=30，**射击默认 N=1**，即红方射击等价于均匀随机一枪；可用参数覆盖）。例如移动仍用 15、射击仍为多候选对比：

```bash
python watch_agent.py --run-dir runs/<run_id> --opponent-policy scripted --scripted-move-search-size 15
```

（不传 `--scripted-attack-search-size` 时，viewer 顶栏会显示 **attack=1**（纯随机一枪）。若要恢复「多候选选优」，例如 8：）

```bash
python watch_agent.py --run-dir runs/<run_id> --opponent-policy scripted --scripted-move-search-size 15 --scripted-attack-search-size 8
```

若使用 `--freeze-attack-model`，红方射击由冻结模型执行，上述 `--scripted-attack-search-size` 对射击段无效。

```bash
python watch_agent.py --run-dir runs/<run_id> --opponent-policy scripted --opponent-randomness 0.3
```

观看 self-play（Blue 和 Red 都使用同一模型）：

```bash
python watch_agent.py --run-dir runs/<run_id> --opponent-policy selfplay
```

Self-play 训练（使用当前模型作为 Red 对手）：

```bash
python train.py --timesteps 1000000 --run-id <run_id> --training-stage full --opponent-policy selfplay --load-model runs/<shooting_model>/models/ppo_jump_tactics_duel.zip --ent-coef-start 1.0 --ent-coef-end 0.05
```

可选参数：

```bash
python watch_agent.py --step-delay 0.5
```

说明：viewer 会逐帧播放每个行动中的移动轨迹、射击弹道和爆炸效果，并显示站位、HP、伤害和胜负。

## 人机对战（Human vs Agent）实验定稿

脚本：`human_vs_agent.py`。Blue 由 **完整阶段** PPO 控制（移动与攻击均来自 `model.predict`）；人类扮演红方时，环境中红方 **射击段** 由独立的 **冻结射击 PPO** 给出（与「vs scripted + frozen red attack」类训练设定一致）。

**定稿组合（2026-05-15）**：人机对局效果经试玩确认良好，**演示与复现实验以此为准**。更完整的变更说明见仓库内 [`EXPERIMENT_RECORD.md`](EXPERIMENT_RECORD.md)。

| 组件 | Run 目录 | 默认权重 |
|------|-----------|----------|
| Blue 主模型（移动 + 射击） | `runs/ppo_from1m_vs_scripted_frozen_v2` | `models/ppo_jump_tactics_duel.zip`；或 `checkpoints/step_1000000.zip` |
| 冻结射击（红方 AI 射击头） | `runs/ppo_4m_shooting_60actions_anneal_mixed50_long50_v1` | `models/ppo_jump_tactics_duel.zip` |

**说明**：曾用 `ppo_100k_shooting_stage_v1` 仅作早期跑通占位；**最终冻结射击定为** `ppo_4m_shooting_60actions_anneal_mixed50_long50_v1`（4M、shooting、mixed + 50% long-range、熵退火），与长程混合射击 curriculum 一致。

**观测维度**：当前 `env.py` 为 **13 维** `Box`。根目录 `models/ppo_jump_tactics_duel.zip` 若为旧 **9 维** 权重，**不能**作为 `--model-path` / `--run-dir` 下的蓝方模型，否则会与 SB3 `predict` 维度不匹配。

**推荐启动（PowerShell）**：

```powershell
cd <本仓库 jump_tactics_duel 目录>
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
python human_vs_agent.py `
  --run-dir ".\runs\ppo_from1m_vs_scripted_frozen_v2" `
  --freeze-attack-model ".\runs\ppo_4m_shooting_60actions_anneal_mixed50_long50_v1\models\ppo_jump_tactics_duel.zip"
```

使用蓝方 **1M 步最终 checkpoint**：

```powershell
python human_vs_agent.py `
  --model-path ".\runs\ppo_from1m_vs_scripted_frozen_v2\checkpoints\step_1000000.zip" `
  --freeze-attack-model ".\runs\ppo_4m_shooting_60actions_anneal_mixed50_long50_v1\models\ppo_jump_tactics_duel.zip"
```

可选：人类在左侧且红方先手完整回合：`--swap-sides --opponent-moves-first`。

依赖：`pygame`、`gymnasium`、`stable-baselines3`（与训练环境相同）。

## 后续计划

后续还需要实现：

- random agent 和 trained agent 的视频录制（人机定稿组合见上节，可用于对比演示）。
- 视频导出脚本，用于生成提交材料中的 random agent 和 trained agent 对比视频。

